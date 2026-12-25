//	metamorphysics.neural_clock: mechanical_clock_train.py's network stepping mechanical_clock.py's clock in CUDA
//	(b4_NeuralClockCUDA.h), so mechanical_clock_neural.py needs no PyTorch.
//
//	A Network holds the network's weights and every clock's state on the GPU. step() moves all clocks on by whole
//	1/60 s frames, each frame one CUDA graph (inputs, dense layers, update) replayed on the Network's own stream;
//	write_poses() leaves the clocks' bodies' rows, laid out as World.get_body_states() returns them, at poses_ptr
//	for World.set_body_states_device.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "neural_clock_cuda.h"

namespace py = pybind11;
using namespace b4_cuda::neural_clock;

namespace
{
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ints = py::array_t<int, py::array::c_style | py::array::forcecast>;

void check(cudaError_t e, const char* what)
{
	if (e != cudaSuccess)
		throw std::runtime_error(std::string("neural_clock: ") + what + ": " + cudaGetErrorString(e));
}

//	The device current for a scope.
class OnDevice
{
public:
	explicit OnDevice(int device)
	{
		check(cudaGetDevice(&previous_), "cudaGetDevice");
		if (device != previous_)
			check(cudaSetDevice(device), "cudaSetDevice");
		device_ = device;
	}
	~OnDevice()
	{
		if (device_ != previous_)
			cudaSetDevice(previous_);
	}

private:
	int previous_ = 0, device_ = 0;
};

class Buffer
{
public:
	Buffer() = default;
	Buffer(const Buffer&) = delete;
	Buffer& operator=(const Buffer&) = delete;
	Buffer(Buffer&& other) noexcept : p_(other.p_), bytes_(other.bytes_) { other.p_ = nullptr, other.bytes_ = 0; }
	~Buffer() { release(); }
	void resize(size_t bytes)
	{
		release();
		if (bytes)
			check(cudaMalloc(&p_, bytes), "cudaMalloc");
		bytes_ = bytes;
	}
	void release()
	{
		if (p_)
			cudaFree(p_);
		p_ = nullptr, bytes_ = 0;
	}
	template <class T>
	T* as() const
	{
		return static_cast<T*>(p_);
	}
	size_t bytes() const { return bytes_; }

private:
	void* p_ = nullptr;
	size_t bytes_ = 0;
};

template <class Array>
void expect(const Array& a, size_t count, const std::string& name)
{
	if (static_cast<size_t>(a.size()) != count)
		throw std::invalid_argument(name + " has " + std::to_string(a.size()) + " values, expected " +
									std::to_string(count));
}

template <class T, class Array>
void upload(Buffer& buffer, const Array& a, size_t count, const std::string& name)
{
	expect(a, count, name);
	buffer.resize(count * sizeof(T));
	check(cudaMemcpy(buffer.as<void>(), a.data(), count * sizeof(T), cudaMemcpyHostToDevice), name.c_str());
}

template <class T, class Array>
void fill(T* out, const Array& a, size_t count, const std::string& name)
{
	expect(a, count, name);
	for (size_t i = 0; i < count; ++i)
		out[i] = static_cast<T>(a.data()[i]);
}

struct Layer
{
	int inputs, outputs;
	Buffer weight, bias, output;
	Buffer stored;  // the weight in the tensor cores' Fp16 or Bf16
};

Precision precisionNamed(const std::string& name)
{
	if (name == "fp32")
		return Precision::Fp32;
	if (name == "tf32")
		return Precision::Tf32;
	if (name == "fp16")
		return Precision::Fp16;
	if (name == "bf16")
		return Precision::Bf16;
	throw std::invalid_argument("precision must be fp32, tf32, fp16 or bf16, not " + name);
}

class Network
{
public:
	Network(int device, int clocks, const std::vector<Floats>& weights, const std::vector<Floats>& biases,
			const Floats& inMean, const Floats& inStd, const Floats& outMean, const Floats& outStd,
			const py::dict& layout, const std::string& precision)
		: device_(device), n_(clocks), precision_(precisionNamed(precision)), precisionName_(precision)
	{
		if (clocks < 1)
			throw std::invalid_argument("a Network needs at least one clock");
		if (weights.empty() || weights.size() != biases.size())
			throw std::invalid_argument("expected a weight and a bias for each layer");
		OnDevice on(device_);
		int inputs = INPUTS;
		for (size_t l = 0; l < weights.size(); ++l)
		{
			const Floats& w = weights[l];
			if (w.ndim() != 2 || w.shape(1) != inputs)
				throw std::invalid_argument("layer " + std::to_string(l) + " takes " + std::to_string(inputs) +
											" inputs: its weight must be [outputs, " + std::to_string(inputs) + "]");
			Layer layer{inputs, static_cast<int>(w.shape(0)), {}, {}, {}, {}};
			const size_t count = static_cast<size_t>(layer.outputs) * inputs;
			upload<float>(layer.weight, w, count, "weight");
			upload<float>(layer.bias, biases[l], layer.outputs, "bias");
			if (precision_ == Precision::Fp16 || precision_ == Precision::Bf16)
			{
				layer.stored.resize(count * StorageBytes(precision_));
				ToStorage(precision_, layer.weight.as<float>(), layer.stored.as<void>(), count, nullptr);
				check(cudaDeviceSynchronize(), "ToStorage");
			}
			//	Between layers the activations are in the layers' precision; the last layer's are float32.
			const bool last = l + 1 == weights.size();
			const int bytes = precision_ == Precision::Fp32 || last ? 4 : StorageBytes(precision_);
			layer.output.resize(static_cast<size_t>(n_) * layer.outputs * bytes);
			inputs = layer.outputs;
			layers_.push_back(std::move(layer));
		}
		if (inputs != OUTPUTS)
			throw std::invalid_argument("the last layer must give " + std::to_string(OUTPUTS) + " outputs");
		upload<float>(inMean_, inMean, INPUTS, "in_mean");
		upload<float>(inStd_, inStd, INPUTS, "in_std");
		upload<float>(outMean_, outMean, OUTPUTS, "out_mean");
		upload<float>(outStd_, outStd, OUTPUTS, "out_std");
		readLayout(layout);
		theta_.resize(static_cast<size_t>(n_) * HINGES * sizeof(double));
		omega_.resize(static_cast<size_t>(n_) * HINGES * sizeof(float));
		quat_.resize(static_cast<size_t>(n_) * CHAIN * 4 * sizeof(float));
		wvel_.resize(static_cast<size_t>(n_) * CHAIN * 3 * sizeof(float));
		grab_.resize(static_cast<size_t>(n_) * sizeof(int));
		target_.resize(static_cast<size_t>(n_) * 3 * sizeof(float));
		x_.resize(static_cast<size_t>(n_) * INPUTS * sizeof(float));
		check(cudaMemset(theta_.as<void>(), 0, theta_.bytes()), "cudaMemset");
		check(cudaMemset(omega_.as<void>(), 0, omega_.bytes()), "cudaMemset");
		check(cudaMemset(wvel_.as<void>(), 0, wvel_.bytes()), "cudaMemset");
		check(cudaMemset(grab_.as<void>(), 0xff, grab_.bytes()), "cudaMemset");  // -1: nothing held
		check(cudaMemset(target_.as<void>(), 0, target_.bytes()), "cudaMemset");
		std::vector<float> identity(static_cast<size_t>(n_) * CHAIN * 4, 0.f);
		for (size_t i = 3; i < identity.size(); i += 4)
			identity[i] = 1.f;
		check(cudaMemcpy(quat_.as<void>(), identity.data(), quat_.bytes(), cudaMemcpyHostToDevice), "cudaMemcpy");
		check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
	}

	~Network()
	{
		OnDevice on(device_);
		if (exec_)
			cudaGraphExecDestroy(exec_);
		if (stream_)
			cudaStreamDestroy(stream_);
		for (Layer& layer : layers_)
			layer.weight.release(), layer.bias.release(), layer.output.release(), layer.stored.release();
		for (Buffer* b : {&inMean_, &inStd_, &outMean_, &outStd_, &theta_, &omega_, &quat_, &wvel_, &grab_, &target_,
						  &x_, &offsets_, &poses_})
			b->release();
	}

	Network(const Network&) = delete;
	Network& operator=(const Network&) = delete;

	int clocks() const { return n_; }
	bool correct() const { return layout_.correct != 0; }
	const std::string& precision() const { return precisionName_; }

	void setState(const Doubles& theta, const Floats& omega, const Floats& quat, const Floats& wvel)
	{
		OnDevice on(device_);
		synchronize();
		copyIn(theta_, theta, static_cast<size_t>(n_) * HINGES, 0, "theta");
		copyIn(omega_, omega, static_cast<size_t>(n_) * HINGES, 0, "omega");
		copyIn(quat_, quat, static_cast<size_t>(n_) * CHAIN * 4, 0, "quat");
		copyIn(wvel_, wvel, static_cast<size_t>(n_) * CHAIN * 3, 0, "wvel");
	}

	//	One clock's state, as a grabbed clock comes back from the solver.
	void setClock(int clock, const Doubles& theta, const Floats& omega, const Floats& quat, const Floats& wvel)
	{
		if (clock < 0 || clock >= n_)
			throw std::invalid_argument("no such clock");
		OnDevice on(device_);
		synchronize();
		copyIn(theta_, theta, HINGES, static_cast<size_t>(clock) * HINGES, "theta");
		copyIn(omega_, omega, HINGES, static_cast<size_t>(clock) * HINGES, "omega");
		copyIn(quat_, quat, CHAIN * 4, static_cast<size_t>(clock) * CHAIN * 4, "quat");
		copyIn(wvel_, wvel, CHAIN * 3, static_cast<size_t>(clock) * CHAIN * 3, "wvel");
	}

	py::dict state()
	{
		OnDevice on(device_);
		synchronize();
		py::array_t<double> theta({n_, HINGES});
		py::array_t<float> omega({n_, HINGES}), quat({n_, CHAIN, 4}), wvel({n_, CHAIN, 3});
		check(cudaMemcpy(theta.mutable_data(), theta_.as<void>(), theta_.bytes(), cudaMemcpyDeviceToHost), "theta");
		check(cudaMemcpy(omega.mutable_data(), omega_.as<void>(), omega_.bytes(), cudaMemcpyDeviceToHost), "omega");
		check(cudaMemcpy(quat.mutable_data(), quat_.as<void>(), quat_.bytes(), cudaMemcpyDeviceToHost), "quat");
		check(cudaMemcpy(wvel.mutable_data(), wvel_.as<void>(), wvel_.bytes(), cudaMemcpyDeviceToHost), "wvel");
		py::dict out;
		out["theta"] = theta, out["omega"] = omega, out["quat"] = quat, out["wvel"] = wvel;
		return out;
	}

	//	The hinge angles of `count` clocks from clock `first`, [count, HINGES].
	py::array_t<double> angles(int count, int first)
	{
		if (count < 0 || first < 0 || first + count > n_)
			throw std::invalid_argument("count and first must be within the clocks");
		OnDevice on(device_);
		synchronize();
		py::array_t<double> out({count, HINGES});
		check(cudaMemcpy(out.mutable_data(), theta_.as<double>() + static_cast<size_t>(first) * HINGES,
						 static_cast<size_t>(count) * HINGES * sizeof(double), cudaMemcpyDeviceToHost),
			  "angles");
		return out;
	}

	void setGrabs(const Ints& grab, const Floats& target)
	{
		OnDevice on(device_);
		synchronize();
		copyIn(grab_, grab, n_, 0, "grab");
		copyIn(target_, target, static_cast<size_t>(n_) * 3, 0, "target");
	}

	//	Moves every clock on by `frames` frames. With `record`, returns the hinge angles of the first `record`
	//	clocks before and after each frame, [frames + 1, record, HINGES].
	py::object step(int frames, int record)
	{
		if (frames < 0 || record < 0 || record > n_)
			throw std::invalid_argument("frames must be nonnegative and record within the clocks");
		OnDevice on(device_);
		Buffer history;
		const size_t row = static_cast<size_t>(record) * HINGES * sizeof(double);
		{
			py::gil_scoped_release release;
			if (record)
			{
				history.resize((static_cast<size_t>(frames) + 1) * row);
				check(cudaMemcpyAsync(history.as<char>(), theta_.as<void>(), row, cudaMemcpyDeviceToDevice, stream_),
					  "record");
			}
			if (frames && !exec_)
				capture();
			for (int f = 0; f < frames; ++f)
			{
				check(cudaGraphLaunch(exec_, stream_), "cudaGraphLaunch");
				if (record)
					check(cudaMemcpyAsync(history.as<char>() + (f + 1) * row, theta_.as<void>(), row,
										  cudaMemcpyDeviceToDevice, stream_),
						  "record");
			}
			check(cudaStreamSynchronize(stream_), "step");
		}
		if (!record)
			return py::none();
		py::array_t<double> out({frames + 1, record, HINGES});
		check(cudaMemcpy(out.mutable_data(), history.as<void>(), history.bytes(), cudaMemcpyDeviceToHost), "record");
		return out;
	}

	//	Where the clocks' bodies go in a world: `per_clock` rows a clock, the moving bodies' rows, the hour axle,
	//	each clock's offset [n, 3], and the rows to start from [n * per_clock, 13] (the rows nothing moves keep them).
	void setPoseLayout(int perClock, const Ints& hingeRows, const Ints& chainRows, const Floats& axle,
					   const Floats& offsets, const Floats& initial)
	{
		if (perClock < HINGES + CHAIN)
			throw std::invalid_argument("per_clock must hold the clock's moving bodies");
		fill(layout_.hingeRows, hingeRows, HINGES, "hinge_rows");
		fill(layout_.chainRows, chainRows, CHAIN, "chain_rows");
		for (int i = 0; i < HINGES; ++i)
			if (layout_.hingeRows[i] < 0 || layout_.hingeRows[i] >= perClock)
				throw std::invalid_argument("hinge_rows must be within per_clock");
		for (int i = 0; i < CHAIN; ++i)
			if (layout_.chainRows[i] < 0 || layout_.chainRows[i] >= perClock)
				throw std::invalid_argument("chain_rows must be within per_clock");
		fill(layout_.axle, axle, 3, "axle");
		layout_.perClock = perClock;
		OnDevice on(device_);
		synchronize();
		upload<float>(offsets_, offsets, static_cast<size_t>(n_) * 3, "offsets");
		upload<float>(poses_, initial, static_cast<size_t>(n_) * perClock * STATE, "initial");
	}

	void writePoses()
	{
		if (!poses_.bytes())
			throw std::runtime_error("set_pose_layout first");
		OnDevice on(device_);
		Poses(layout_, theta_.as<double>(), omega_.as<float>(), quat_.as<float>(), wvel_.as<float>(),
			  offsets_.as<float>(), poses_.as<float>(), n_, stream_);
		check(cudaGetLastError(), "Poses");
		synchronize();
	}

	std::uintptr_t posesPtr() const { return reinterpret_cast<std::uintptr_t>(poses_.as<void>()); }

	void synchronize()
	{
		if (stream_)
			check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
	}

private:
	template <class T, class Array>
	void copyIn(Buffer& buffer, const Array& a, size_t count, size_t at, const char* name)
	{
		expect(a, count, name);
		check(cudaMemcpy(buffer.as<T>() + at, a.data(), count * sizeof(T), cudaMemcpyHostToDevice), name);
	}
	void copyIn(Buffer& b, const Doubles& a, size_t count, size_t at, const char* name) { copyIn<double>(b, a, count, at, name); }
	void copyIn(Buffer& b, const Floats& a, size_t count, size_t at, const char* name) { copyIn<float>(b, a, count, at, name); }
	void copyIn(Buffer& b, const Ints& a, size_t count, size_t at, const char* name) { copyIn<int>(b, a, count, at, name); }

	void readLayout(const py::dict& d)
	{
		auto item = [&](const char* key) -> py::object {
			if (!d.contains(key))
				throw std::invalid_argument(std::string("the layout lacks ") + key);
			return d[key];
		};
		fill(layout_.teeth, py::cast<Doubles>(item("teeth")), 6, "teeth");
		fill(layout_.pinions, py::cast<Doubles>(item("pinions")), 6, "pinions");
		fill(layout_.anchor, py::cast<Floats>(item("anchor")), 3, "anchor");
		fill(&layout_.pa[0][0], py::cast<Floats>(item("pa")), (CHAIN - 1) * 3, "pa");
		fill(&layout_.pb[0][0], py::cast<Floats>(item("pb")), CHAIN * 3, "pb");
		fill(&layout_.axles[0][0], py::cast<Floats>(item("axles")), HINGES * 3, "axles");
		fill(&layout_.hingePivots[0][0], py::cast<Floats>(item("hinge_pivots")), HINGES * 3, "hinge_pivots");
		fill(layout_.grabBodies, py::cast<Ints>(item("grab_bodies")), CANDIDATES, "grab_bodies");
		fill(&layout_.grabPoints[0][0], py::cast<Floats>(item("grab_points")), CANDIDATES * 3, "grab_points");
		layout_.correct = 0;
		if (d.contains("mesh_low") && d.contains("mesh_high"))
		{
			fill(layout_.meshLow, py::cast<Doubles>(d["mesh_low"]), MESHES, "mesh_low");
			fill(layout_.meshHigh, py::cast<Doubles>(d["mesh_high"]), MESHES, "mesh_high");
			layout_.correct = 1;
			for (int i = 0; i < MESHES; ++i)
				if (!std::isfinite(layout_.meshLow[i]) || !std::isfinite(layout_.meshHigh[i]))
					layout_.correct = 0;
		}
	}

	//	One frame, as launched every frame: the inputs, the layers, the update.
	void frame()
	{
		Features(layout_, theta_.as<double>(), omega_.as<float>(), quat_.as<float>(), wvel_.as<float>(),
				 grab_.as<int>(), target_.as<float>(), inMean_.as<float>(), inStd_.as<float>(), x_.as<float>(), n_,
				 stream_);
		const void* in = x_.as<void>();
		for (size_t l = 0; l < layers_.size(); ++l)
		{
			Layer& layer = layers_[l];
			const bool last = l + 1 == layers_.size();
			if (precision_ == Precision::Fp32)
				Dense(static_cast<const float*>(in), layer.weight.as<float>(), layer.bias.as<float>(),
					  layer.output.as<float>(), n_, layer.inputs, layer.outputs, !last, stream_);
			else
				DenseTensorCores(precision_, in, l == 0, layer.stored.bytes() ? layer.stored.as<void>() : layer.weight.as<void>(),
								 layer.bias.as<float>(), layer.output.as<void>(), last, n_, layer.inputs, layer.outputs,
								 !last, stream_);
			in = layer.output.as<void>();
		}
		Advance(layout_, static_cast<const float*>(in), outMean_.as<float>(), outStd_.as<float>(), theta_.as<double>(),
				omega_.as<float>(), quat_.as<float>(), wvel_.as<float>(), n_, stream_);
	}

	//	The frame as a CUDA graph: its buffers never move, so one capture serves every frame.
	void capture()
	{
		cudaGraph_t graph = nullptr;
		check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
		frame();
		const cudaError_t launched = cudaGetLastError();
		check(cudaStreamEndCapture(stream_, &graph), "cudaStreamEndCapture");
		check(launched, "frame");
		check(cudaGraphInstantiate(&exec_, graph, 0), "cudaGraphInstantiate");
		cudaGraphDestroy(graph);
	}

	int device_, n_;
	Precision precision_;
	std::string precisionName_;
	Layout layout_{};
	std::vector<Layer> layers_;
	Buffer inMean_, inStd_, outMean_, outStd_;
	Buffer theta_, omega_, quat_, wvel_, grab_, target_, x_;
	Buffer offsets_, poses_;
	cudaStream_t stream_ = nullptr;
	cudaGraphExec_t exec_ = nullptr;
};
}  // namespace

void bindNeuralClock(py::module_& parent)
{
	py::module_ m = parent.def_submodule(
		"neural_clock", "mechanical_clock_train.py's network stepping mechanical_clock.py's clock in CUDA.");
	m.attr("INPUTS") = INPUTS;
	m.attr("OUTPUTS") = OUTPUTS;
	m.attr("HINGES") = HINGES;
	m.attr("CHAIN") = CHAIN;
	m.attr("STATE") = STATE;
	py::class_<Network>(m, "Network", py::module_local(),
						"The network and every clock's state on one GPU. The layers are dense, SiLU between them;\n"
						"weights[i] is [outputs, inputs] as torch.nn.Linear keeps it.")
		.def(py::init<int, int, const std::vector<Floats>&, const std::vector<Floats>&, const Floats&, const Floats&,
					  const Floats&, const Floats&, const py::dict&, const std::string&>(),
			 py::arg("device"), py::arg("clocks"), py::arg("weights"), py::arg("biases"), py::arg("in_mean"),
			 py::arg("in_std"), py::arg("out_mean"), py::arg("out_std"), py::arg("layout"),
			 py::arg("precision") = "fp32",
			 "layout: teeth, pinions (6 each), anchor (3), pa [20, 3], pb [21, 3], axles and hinge_pivots [7, 3],\n"
			 "grab_bodies (4), grab_points [4, 3], and optionally mesh_low and mesh_high (5 each), the backlash the\n"
			 "mesh correction keeps. precision: the dense layers' products, fp32 on the CUDA cores, or tf32, fp16\n"
			 "or bf16 on the tensor cores (sums, biases and SiLU in float32 either way).")
		.def_property_readonly("clocks", &Network::clocks)
		.def_property_readonly("precision", &Network::precision)
		.def_property_readonly("correct", &Network::correct, "Whether the meshes are kept within their backlash.")
		.def("set_state", &Network::setState, py::arg("theta"), py::arg("omega"), py::arg("quat"), py::arg("wvel"),
			 "Every clock's state: theta [n, 7] float64, omega [n, 7], quat [n, 21, 4], wvel [n, 21, 3].")
		.def("set_clock", &Network::setClock, py::arg("clock"), py::arg("theta"), py::arg("omega"), py::arg("quat"),
			 py::arg("wvel"), "One clock's state, as set_state lays out a clock's.")
		.def("state", &Network::state, "Every clock's state, as set_state takes it.")
		.def("angles", &Network::angles, py::arg("count"), py::arg("first") = 0,
			 "The hinge angles of `count` clocks from clock `first`, [count, 7].")
		.def("set_grabs", &Network::setGrabs, py::arg("grab"), py::arg("target"),
			 "Each clock's grab candidate (-1: none) and its target from the hour axle [n, 3].")
		.def("step", &Network::step, py::arg("frames") = 1, py::arg("record") = 0,
			 "Move every clock on by `frames` 1/60 s frames; with `record`, the first `record` clocks' hinge\n"
			 "angles before and after each frame, [frames + 1, record, 7].")
		.def("set_pose_layout", &Network::setPoseLayout, py::arg("per_clock"), py::arg("hinge_rows"),
			 py::arg("chain_rows"), py::arg("axle"), py::arg("offsets"), py::arg("initial"))
		.def("write_poses", &Network::writePoses, "Every clock's bodies' rows at poses_ptr, from its state.")
		.def_property_readonly("poses_ptr", &Network::posesPtr, "The rows, [n, per_clock, 13] float32, on the GPU.")
		.def("synchronize", &Network::synchronize);
}
