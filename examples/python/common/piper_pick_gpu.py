"""Resident motor trajectory, collision filter and render stages (CUDA or Warp).

Scene construction uploads constants once. Each control step sends only a time
scalar; kernels write the solver's constraint buffer on the world's stream.
The topology is fixed: six hinges then two sliders per environment.
"""
import numpy as np


def _warp_kernels():
    import warp as wp

    @wp.func
    def smooth(x: float):
        u = wp.clamp(x, 0.0, 1.0)
        return u*u*(3.0-2.0*u)

    @wp.kernel
    def motors(t: float, yaw: float, scale: float, q: wp.array(dtype=float), joints: wp.array(dtype=float), stride: int, lane: int):
        i = wp.tid()
        axis = i % 8
        target = float(0.0)
        if axis < 6:
            hover, pick = q[axis], q[6+axis]
            value = float(0.0)
            if t < 3.3:
                value = hover+(pick-hover)*smooth((t-0.7)/1.8)
            else:
                value = pick+(hover-pick)*smooth((t-3.3)/1.7)
            target = value-hover
            if axis == 0:
                target = target+yaw
        else:
            opening = 0.025*scale*(1.0-smooth((t-2.5)/0.65))
            target = opening
            if axis == 7:
                target = -opening
        joints[i*stride+lane] = target
        joints[i*stride+lane+1] = 0.0

    @wp.kernel
    def contact_filter(f: wp.array(dtype=float), integers: wp.array(dtype=int), masks: wp.array(dtype=int),
                       stride: int, normal: int, body_a: int, body_b: int):
        i = wp.tid()*stride
        a, b = wp.abs(integers[i+body_a]), wp.abs(integers[i+body_b])
        if (masks[2*a] & masks[2*b+1]) == 0 or (masks[2*b] & masks[2*a+1]) == 0:
            f[i+normal+3] = 0.0

    @wp.kernel
    def transforms(bodies: wp.array(dtype=float), indices: wp.array(dtype=int),
                   positions: wp.array(dtype=wp.vec4), orientations: wp.array(dtype=wp.vec4), stride: int, quat: int):
        i = wp.tid()
        base = indices[i]*stride
        positions[i] = wp.vec4(bodies[base], bodies[base+1], bodies[base+2], 1.0)
        orientations[i] = wp.vec4(bodies[base+quat], bodies[base+quat+1], bodies[base+quat+2], bodies[base+quat+3])

    return wp, motors, contact_filter, transforms


class PiperGPU:
    def __init__(self, scene):
        self.world, self.mmp = scene.world, scene.mmp
        self.scale = getattr(scene, "scale", 1.0)
        self.backend = getattr(scene.args, 'motor_backend', 'cuda')
        self.count = self.world.num_constraints
        if self.count != 8*len(scene.setups):
            raise ValueError('Piper GPU stages require six hinges and two sliders per environment')
        self.stream_ptr = self.world.stream_ptr
        self.constraints_ptr = self.world.constraints_ptr  # Flush host initialization once.
        self.bodies_ptr = self.world.bodies_ptr
        self.trajectory = self.upload(np.r_[scene.qhover, scene.qpick].astype(np.float32))
        self.masks = self.upload(np.asarray(scene.filters, dtype=np.int32))
        if self.backend == 'cuda':
            if not hasattr(self.mmp, 'piper'):
                raise RuntimeError('Rebuild Metamorphysics for the native Piper GPU stages.')
        else:
            self.wp, self.motor_kernel, self.filter_kernel, self.transform_kernel = _warp_kernels()
            self.device = self.wp.get_device(f'cuda:{self.world.device}')
            self.stream = self.wp.Stream(device=self.device, cuda_stream=self.stream_ptr)
            layout = self.mmp.struct_layout['MMP_GpuGenericConstraint']
            self.joint_stride, self.motor_lane = layout['size']//4, layout['motor']//4
            self.joints = self.view(self.constraints_ptr, self.count*self.joint_stride)
            self.q = self.view(self.trajectory.ptr, 12)
            self.filter_masks = self.view(self.masks.ptr, self.world.num_bodies*2, self.wp.int32)

    def refresh_constraints(self):
        """Re-read the constraint array after a constraint was added or removed (a mouse grab):
        that can reallocate it. Added constraints go after the robots' joints, so the motor
        kernel's per-joint indices are unchanged."""
        self.constraints_ptr = self.world.constraints_ptr
        if self.backend != 'cuda':
            self.joints = self.view(self.constraints_ptr, self.count*self.joint_stride)

    def upload(self, data):
        data = np.ascontiguousarray(data)
        buffer = self.mmp.DeviceBuffer(data.nbytes, device=self.world.device)
        buffer.upload(data)
        return buffer

    def view(self, ptr, count, dtype=None):
        return self.wp.array(ptr=ptr, shape=(count,), dtype=dtype or self.wp.float32, device=self.device)

    def motors(self, time, yaw=0.0):
        if self.backend == 'cuda':
            self.mmp.piper.motors(self.count, time, self.trajectory.ptr, self.constraints_ptr, self.stream_ptr, yaw, self.scale,
                                  device=getattr(self.world, 'device', -1))
        else:
            self.wp.launch(self.motor_kernel, dim=self.count,
                           inputs=[time, yaw, self.scale, self.q, self.joints, self.joint_stride, self.motor_lane], stream=self.stream)

    def filter(self, count):
        if not count:
            return
        ptr = self.world.contacts_ptr  # Contact storage can grow as the scene evolves.
        if self.backend == 'cuda':
            self.mmp.piper.filter(count, ptr, self.masks.ptr, self.stream_ptr, device=getattr(self.world, 'device', -1))
        else:
            layout = self.mmp.struct_layout['MMP_Contact4']
            stride = layout['size']//4
            self.wp.launch(self.filter_kernel, dim=count,
                           inputs=[self.view(ptr, count*stride), self.view(ptr, count*stride, self.wp.int32),
                                   self.filter_masks, stride, layout['worldNormalOnB']//4,
                                   layout['bodyAPtrAndSignBit']//4, layout['bodyBPtrAndSignBit']//4], stream=self.stream)

    def set_render_order(self, body_indices):
        self.render_count = len(body_indices)
        self.render_indices = self.upload(np.asarray(body_indices, dtype=np.int32))
        if self.backend == 'warp':
            self.render_map = self.view(self.render_indices.ptr, self.render_count, self.wp.int32)
            layout = self.mmp.struct_layout['MMP_RigidBodyData']
            self.body_stride, self.quat_lane = layout['size']//4, layout['quat']//4
            self.bodies = self.view(self.bodies_ptr, self.world.num_bodies*self.body_stride)
            # The renderer maps/unmaps on CUDA's legacy default stream. Bullet
            # uses a blocking stream, so the default stream orders both sides.
            self.render_stream = self.wp.Stream(device=self.device, cuda_stream=0)

    def transforms(self, positions, orientations):
        if self.backend == 'cuda':
            self.mmp.piper.transforms(self.render_count, self.bodies_ptr, self.render_indices.ptr,
                                     positions, orientations, 0, device=getattr(self.world, 'device', -1))
        else:
            self.wp.launch(self.transform_kernel, dim=self.render_count,
                           inputs=[self.bodies, self.render_map, self.view(positions, self.render_count, self.wp.vec4),
                                   self.view(orientations, self.render_count, self.wp.vec4),
                                   self.body_stride, self.quat_lane], stream=self.render_stream)
