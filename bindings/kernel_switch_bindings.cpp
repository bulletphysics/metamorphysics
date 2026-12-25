// The per-kernel CPU/GPU switch (Bullet 4 src/bullet4/cpu/kernel_switch.md): in the CUDA module, choosing which kernels
// run on the CPU and reporting what each launch site did; in the CPU engine, the table of its kernels' CPU variants
// that the CUDA module runs them through.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdlib>
#include <string>

#ifndef B4_CPU
#include "bullet4/parallel/kernel_switch_cuda.h"
#else
#include "bullet4/shared/kernel_switch.h"
#endif

namespace py = pybind11;

#ifndef B4_CPU
// The module is linked with --wrap=cudaMalloc,--wrap=cudaMallocAsync,--wrap=cudaFreeAsync (CMakeLists.txt): every
// allocation of the engine, the bindings and the module's kernels comes here. While the switch is on the memory is
// managed, so a kernel run on the CPU reaches it; otherwise the calls are what they were.
namespace
{
bool s_handedOutManaged = false;  //	(once true, cudaFreeAsync checks what it frees)
}
extern "C"
{
	cudaError_t __real_cudaMalloc(void** p, size_t bytes);
	cudaError_t __real_cudaMallocAsync(void** p, size_t bytes, cudaStream_t stream);
	cudaError_t __real_cudaFreeAsync(void* p, cudaStream_t stream);

	cudaError_t __wrap_cudaMalloc(void** p, size_t bytes)
	{
		if (!mmp_switch::g_on)
			return __real_cudaMalloc(p, bytes);
		s_handedOutManaged = true;
		return cudaMallocManaged(p, bytes, cudaMemAttachGlobal);
	}
	cudaError_t __wrap_cudaMallocAsync(void** p, size_t bytes, cudaStream_t stream)
	{
		if (!mmp_switch::g_on)
			return __real_cudaMallocAsync(p, bytes, stream);
		s_handedOutManaged = true;
		return cudaMallocManaged(p, bytes, cudaMemAttachGlobal);
	}
	cudaError_t __wrap_cudaFreeAsync(void* p, cudaStream_t stream)
	{
		if (s_handedOutManaged && p)
		{
			cudaPointerAttributes a;
			if (cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeManaged)
			{
				//	(managed memory is not the stream-ordered allocator's: freed once the stream is done with it)
				cudaError_t e = cudaStreamSynchronize(stream);
				return e != cudaSuccess ? e : cudaFree(p);
			}
			cudaGetLastError();
		}
		return __real_cudaFreeAsync(p, stream);
	}
}

namespace
{
//	The CPU engine's kernel table, from the CPU engine module (imported through World's _engine, which also hands it
//	the module's settings).
const mmp_switch::CpuKernels* cpuKernels(py::handle m)
{
	py::object engine = m.attr("_engine")("cpu");
	py::capsule table = engine.attr("_kernel_switch_cpu");
	return static_cast<const mmp_switch::CpuKernels*>(table.get_pointer());
}

void enable(py::handle m, bool on)
{
	b4_String why;
	if (!mmp_switch::enable(on, on ? cpuKernels(m) : nullptr, &why))
		throw std::runtime_error(std::string("enable_kernel_switch: ") + why.c_str());
}

//	"a,b" -> each pattern; device "cpu", or "cuda"/"gpu"
void setDevice(const std::string& patterns, const std::string& device)
{
	const bool cpu = device == "cpu";
	if (!cpu && device != "cuda" && device != "gpu")
		throw std::invalid_argument("set_kernel_device: device must be 'cpu' or 'cuda', not '" + device + "'");
	if (!mmp_switch::enabled())
		throw std::runtime_error(
			"set_kernel_device: enable_kernel_switch() first, before the worlds are made (their memory must be managed "
			"for the CPU to reach it)");
	size_t start = 0;
	while (start <= patterns.size())
	{
		size_t end = patterns.find(',', start);
		if (end == std::string::npos)
			end = patterns.size();
		std::string p = patterns.substr(start, end - start);
		while (!p.empty() && p.front() == ' ')
			p.erase(p.begin());
		while (!p.empty() && p.back() == ' ')
			p.pop_back();
		if (!p.empty())
			mmp_switch::setKernelDevice(b4_String(p.c_str()), cpu);
		start = end + 1;
	}
}
}  // namespace

//	After the module's World front end is defined (it imports the CPU engine): B4_CPU_KERNELS="pattern,..." turns
//	the switch on with those kernels on the CPU, B4_KERNEL_SWITCH=1 with every kernel on the GPU.
void initKernelSwitchFromEnvironment(py::module_& m)
{
	const char* kernels = std::getenv("B4_CPU_KERNELS");
	if (!kernels || !*kernels)
		kernels = std::getenv("MMP_CPU_KERNELS");
	const char* on = std::getenv("B4_KERNEL_SWITCH");
	if (!on || !*on)
		on = std::getenv("MMP_KERNEL_SWITCH");
	if ((kernels && *kernels) || (on && std::atoi(on) != 0))
	{
		enable(m, true);
		if (kernels && *kernels)
			setDevice(kernels, "cpu");
	}
}
#endif

void bindKernelSwitch(py::module_& m)
{
#ifdef B4_CPU
	m.attr("_kernel_switch_cpu") = py::capsule(static_cast<const void*>(mmp_switch::cpuKernels()), "mmp_switch.CpuKernels");
	m.def("kernel_switch_sites", []() {
			  const mmp_switch::CpuKernels* t = mmp_switch::cpuKernels();
			  py::list out;
			  for (int i = 0, n = t->count(); i < n; i++)
			  {
				  const mmp_switch::CpuSite* s = t->site(i);
				  py::dict d;
				  d["name"] = s->name;
				  d["file"] = s->file;
				  d["line"] = s->line;
				  d["cooperative"] = s->cooperative != 0;
				  out.append(d);
			  }
			  return out;
		  },
		  "The launch sites whose kernels the CUDA engine can run on the CPU through this engine (kernel_switch.md):\n"
		  "a dict per registered site instantiation.");
#else
	//	(the module by a borrowed handle: it outlives its functions, which would otherwise keep it in a cycle)
	const py::handle module = m;
	m.def("enable_kernel_switch", [module](bool on) { enable(module, on); }, py::arg("on") = true,
		  "Turn on the per-kernel CPU/GPU switch (src/Metamorphysics/cpu/KERNEL_SWITCH.md), loading the CPU engine,\n"
		  "whose build of each kernel runs it on the CPU. Before making the worlds: while it is on, memory is\n"
		  "allocated managed, so the CPU reaches it, and nothing is captured into CUDA graphs. Every kernel stays\n"
		  "on the GPU until set_kernel_device sends it to the CPU. on=False turns it off (launches straight to\n"
		  "the GPU again). The environment does it at import: B4_CPU_KERNELS='pattern,...' or B4_KERNEL_SWITCH=1.");
	m.def("kernel_switch_enabled", &mmp_switch::enabled);
	m.def("set_kernel_device", &setDevice,
		  py::arg("pattern"), py::arg("device"),
		  "Run the kernels matching the glob pattern (or each of several, comma-separated) on device 'cpu' or\n"
		  "'cuda', from their next launch on. A pattern matches a kernel's name as its launch writes it\n"
		  "('integrateTransformsKernelImpl', 'solvePickKernel<pgsmanifold::PASS_RELAX>') or 'file:name'\n"
		  "('sap_kernels_cuda.cu:*'); the last matching call decides, and a kernel no call matches runs on the\n"
		  "GPU. A kernel that cannot run on the CPU stays on the GPU: kernel_switch_report() says why.");
	m.def("clear_kernel_devices", &mmp_switch::clearKernelDevices, "Every kernel back on the GPU (forgets the rules).");
	m.def("kernel_devices", []() {
			  py::list out;
			  for (const mmp_switch::Rule& r : mmp_switch::kernelDevices())
				  out.append(py::make_tuple(r.pattern.c_str(), r.cpu ? "cpu" : "cuda"));
			  return out;
		  },
		  "The set_kernel_device calls in effect, in order: (pattern, device) tuples.");
	m.def("kernel_switch_report", []() {
			  py::list out;
			  for (const mmp_switch::SiteReport& r : mmp_switch::report())
			  {
				  py::dict d;
				  d["name"] = r.name.c_str();
				  d["file"] = r.file.c_str();
				  d["line"] = r.line;
				  d["cooperative"] = r.cooperative;
				  d["wants_cpu"] = r.wantsCpu;
				  d["status"] = r.status.c_str();
				  d["gpu_launches"] = r.gpuLaunches;
				  d["cpu_launches"] = r.cpuLaunches;
				  d["cpu_seconds"] = r.cpuSeconds;
				  out.append(d);
			  }
			  return out;
		  },
		  "Every launch site launched while the switch was on: name, file, line, cooperative, wants_cpu (a rule\n"
		  "sends it to the CPU), status ('cpu' where it can run there, else why not), gpu_launches, cpu_launches\n"
		  "and cpu_seconds (in the CPU kernels) since the last kernel_switch_reset.");
	m.def("kernel_switch_reset", &mmp_switch::resetReport, "Zero the report's launch counts and times.");
#endif
}
