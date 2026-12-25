/*
The step of a scene split across GPUs (world_split.py's SplitWorld) in C++: SplitStep. Included by
metamorphysics_module.cpp inside its anonymous namespace, after World (NativeWorld), whose worlds it steps.

SplitWorld cuts a scene into slabs along x, a world per GPU, with copies of the bodies near each cut in both
neighbouring worlds (a seam band: the same bodies, in the same order, a contiguous range of records in each). A
step enqueues every world's step and then the seam exchange, all on the worlds' own streams, ordered between the
GPUs by events - the host waits for no GPU, so it runs ahead (as far as the pipeline lets a world: two steps) and
the GPUs run their steps and exchanges back to back:

  world i:  step  -> record stepped[i]          (a host thread per world enqueues it: see below)
  seam s, on each side:  wait for the other side's stepped  -> copy its band into a scratch buffer (over
            NVLink / PCIe with peer access, staged by the driver otherwise)  -> record pulled
  seam s, on each side:  wait for the other side's pulled (it has read this band)  -> merge: keep each record
            from its owner (SeamMerge), and work out the owners for the next step

Both sides merge alike, from the same two bands, so they end with the same records - byte for byte those of the
owners, as when one side merged and copied its band back - and agree on the owners. A world's next step follows
its merges on its stream.

Enqueueing a step costs the host about as much for a slab as for the whole scene (the step's launches are captured
into a CUDA graph), so every world's step is enqueued by a thread of its own, all at once; the calling thread waits
for them to have enqueued (not for the GPUs), then enqueues the exchanges. (The threads also keep --profile's zone
hierarchy: a GPU's zones under the thread that drives it.)

Robots (articulations, World.add_robot_group) are not in the bands: a robot stays with the world that owns it, and
its neighbours near a cut simulate copies of it, whose state the owner's replaces after every step (addRobots,
per robot group: the rows of q and qd, as World's arrays hold them):

  owner:     wait for its receivers' last pull  -> gather the rows they copy into a send buffer  -> record sent
  receiver:  wait for the owner's sent  -> scatter the rows into its copies (straight from the owner's buffer
             where it can read it - the same GPU, or peer access - else after a copy the driver stages)
             -> record pulled  -> move the copies' links to their new state (sync_articulations)
*/

///	See above. seams[s] = (left world, right world, first record of the band in the left world, in the right
///	world, records), cuts[s] its x, owners[s] the left world's owner flags of the band (SeamMerge's ownsA: bit 0
///	owned by the left world, bit 1 pinned); the right world's are their complement.
class SplitStep
{
public:
	SplitStep(const std::vector<World*>& worlds, const std::vector<std::array<int, 5>>& seams,
			  const std::vector<double>& cuts,
			  const std::vector<py::array_t<unsigned char, py::array::c_style | py::array::forcecast>>& owners,
			  int recordSize, int posOffset)
		: m_recordSize(recordSize), m_posOffset(posOffset)
	{
		if (worlds.size() < 2)
			throw std::invalid_argument("SplitStep: at least two worlds");
		if (cuts.size() != seams.size() || owners.size() != seams.size())
			throw std::invalid_argument("SplitStep: a cut and owner flags per seam");
		if (recordSize <= 0 || recordSize % 4 || posOffset < 0 || posOffset + 4 > recordSize)
			throw std::invalid_argument("SplitStep: bad record layout");
		for (World* w : worlds)
		{
			if (!w)
				throw std::invalid_argument("SplitStep: a world is None");
			Member m;
			m.world = w;
			m.device = w->device();
			m.stream = reinterpret_cast<cudaStream_t>(w->streamPtr());
			DeviceScope scope(m.device);
			check(cudaEventCreateWithFlags(&m.stepped, cudaEventDisableTiming), "cudaEventCreate");
			m_members.push_back(m);
		}
		for (size_t s = 0; s < seams.size(); ++s)
		{
			const auto& d = seams[s];
			Seam seam;
			seam.count = d[4];
			seam.cut = cuts[s];
			if (d[0] < 0 || d[1] < 0 || d[0] >= (int)worlds.size() || d[1] >= (int)worlds.size() || d[0] == d[1] ||
				d[2] < 0 || d[3] < 0 || d[4] < 0)
				throw std::invalid_argument("SplitStep: a seam's worlds or band out of range");
			const auto flags = owners[s].unchecked<1>();
			if (flags.shape(0) != seam.count)
				throw std::invalid_argument("SplitStep: owner flags of a seam: one byte per record of its band");
			std::vector<unsigned char> left(seam.count), right(seam.count);
			for (int i = 0; i < seam.count; ++i)
			{
				left[i] = flags(i);
				right[i] = (unsigned char)(left[i] ^ 1);  // (the pin, bit 1, as it is)
			}
			for (int k = 0; k < 2; ++k)
			{
				Side& side = seam.side[k];
				side.world = d[k];
				side.first = d[2 + k];
				const Member& m = m_members[side.world];
				DeviceScope scope(m.device);
				check(cudaEventCreateWithFlags(&side.pulled, cudaEventDisableTiming), "cudaEventCreate");
				if (seam.count)
				{
					check(cudaMalloc(&side.scratch, (size_t)seam.count * recordSize), "cudaMalloc");
					check(cudaMalloc(&side.owners, seam.count), "cudaMalloc");
					check(cudaMemcpy(side.owners, k ? right.data() : left.data(), seam.count, cudaMemcpyHostToDevice),
						  "cudaMemcpy");
				}
			}
			m_seams.push_back(seam);
		}
	}

	~SplitStep()
	{
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			m_quit = true;
		}
		m_wake.notify_all();
		for (std::thread& t : m_threads)
			t.join();
		for (Seam& seam : m_seams)
			for (Side& side : seam.side)
			{
				DeviceScope scope(m_members[side.world].device);
				if (side.scratch)
					cudaFree(side.scratch);
				if (side.owners)
					cudaFree(side.owners);
				if (side.pulled)
					cudaEventDestroy(side.pulled);
			}
		for (RobotExchange& e : m_robots)
			for (size_t i = 0; i < e.parts.size(); ++i)
			{
				RobotPart& p = e.parts[i];
				DeviceScope scope(m_members[i].device);
				for (void* ptr : {(void*)p.sendRows, (void*)p.receiveRows, (void*)p.send, (void*)p.receive})
					if (ptr)
						cudaFree(ptr);
				for (cudaEvent_t event : {p.sent, p.pulled})
					if (event)
						cudaEventDestroy(event);
			}
		for (Member& m : m_members)
		{
			DeviceScope scope(m.device);
			if (m.stepped)
				cudaEventDestroy(m.stepped);
		}
	}

	///	A robot group that several worlds simulate: world i holds it as its group groups[i] (-1: none of its
	///	robots), sends its rows sendRows[i] (its own robots that other worlds copy, a block per receiver) and
	///	receives segments[i] (source world, offset in the source's send rows, rows) into its rows receiveRows[i]
	///	(its copies), of the arrays (World.get_robot_array's names; q and qd).
	void addRobots(const std::vector<int>& groups, const std::vector<std::vector<int>>& sendRows,
				   const std::vector<std::vector<std::array<int, 3>>>& segments,
				   const std::vector<std::vector<int>>& receiveRows, const std::vector<std::string>& arrays)
	{
		const size_t n = m_members.size();
		if (groups.size() != n || sendRows.size() != n || segments.size() != n || receiveRows.size() != n)
			throw std::invalid_argument("SplitStep.add_robots: a group, send rows, segments and receive rows per world");
		if (arrays.empty() || arrays.size() > (size_t)b4_cuda::RobotRowArrays::kMax)
			throw std::invalid_argument("SplitStep.add_robots: one to four arrays");
		m_robots.emplace_back();
		RobotExchange& e = m_robots.back();
		e.parts.resize(n);
		int width = -1;
		for (size_t i = 0; i < n; ++i)
		{
			RobotPart& p = e.parts[i];
			p.group = groups[i];
			p.numSend = (int)sendRows[i].size();
			p.numReceive = (int)receiveRows[i].size();
			p.segments = segments[i];
			if (p.group < 0)
			{
				if (p.numSend || p.numReceive)
					throw std::invalid_argument("SplitStep.add_robots: rows of a world without the group");
				continue;
			}
			World* w = m_members[i].world;
			DeviceScope scope(m_members[i].device);
			p.rows.numArrays = (int)arrays.size();
			p.rows.width = 0;
			for (size_t a = 0; a < arrays.size(); ++a)
			{
				int per = 0;
				p.rows.arrays[a] = w->robotArrayDevice(p.group, arrays[a], &per);
				p.rows.per[a] = per;
				p.rows.width += per;
			}
			if (width >= 0 && p.rows.width != width)
				throw std::invalid_argument("SplitStep.add_robots: the worlds' robots differ (floats per row)");
			width = p.rows.width;
			p.sendRows = upload(sendRows[i]);
			p.receiveRows = upload(receiveRows[i]);
			p.send = allocate((size_t)p.numSend * p.rows.width);
			p.receive = allocate((size_t)p.numReceive * p.rows.width);
			check(cudaEventCreateWithFlags(&p.sent, cudaEventDisableTiming), "cudaEventCreate");
			check(cudaEventCreateWithFlags(&p.pulled, cudaEventDisableTiming), "cudaEventCreate");
		}
		for (size_t i = 0; i < n; ++i)
		{
			long long total = 0;
			for (const auto& s : e.parts[i].segments)
			{
				if (s[0] < 0 || s[0] >= (int)n || s[0] == (int)i || s[1] < 0 || s[2] < 0 ||
					s[1] + s[2] > e.parts[s[0]].numSend)
					throw std::invalid_argument("SplitStep.add_robots: a segment outside its source's send rows");
				total += s[2];
				auto& r = e.parts[s[0]].receivers;
				if (std::find(r.begin(), r.end(), (int)i) == r.end())
					r.push_back((int)i);
			}
			if (total != e.parts[i].numReceive)
				throw std::invalid_argument("SplitStep.add_robots: the segments do not fill the receive rows");
		}
	}

	SplitStep(const SplitStep&) = delete;
	SplitStep& operator=(const SplitStep&) = delete;

	///	Every world's step, then the seam exchange: enqueued, the host waits for no GPU (see above).
	void step(float dt)
	{
		const size_t n = m_members.size();
		if (m_threads.empty())
		{
			m_errors.resize(n);
			for (size_t i = 0; i < n; ++i)
				m_threads.emplace_back([this, i] { work((int)i); });
		}
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			m_dt = dt;
			m_pending = (int)n;
			++m_generation;
		}
		m_wake.notify_all();
		{
			std::unique_lock<std::mutex> lock(m_mutex);
			m_enqueued.wait(lock, [this] { return m_pending == 0; });
		}
		for (std::exception_ptr& error : m_errors)
			if (error)
			{
				std::exception_ptr e = error;
				for (std::exception_ptr& other : m_errors)
					other = nullptr;
				std::rethrow_exception(e);
			}
		exchange();
	}

	///	The seam and robot exchanges alone (after the worlds' steps, which step() makes).
	void exchange()
	{
		sendRobots();
		const size_t record = (size_t)m_recordSize;
		for (Seam& seam : m_seams)
		{
			if (!seam.count)
				continue;
			for (int k = 0; k < 2; ++k)
			{
				Side& me = seam.side[k];
				const Side& other = seam.side[1 - k];
				const Member& mine = m_members[me.world];
				const Member& theirs = m_members[other.world];
				DeviceScope scope(mine.device);
				check(cudaStreamWaitEvent(mine.stream, theirs.stepped, 0), "cudaStreamWaitEvent");
				check(cudaMemcpyPeerAsync(me.scratch, mine.device, bodies(theirs) + other.first * record,
										  theirs.device, seam.count * record, mine.stream),
					  "cudaMemcpyPeerAsync");
				check(cudaEventRecord(me.pulled, mine.stream), "cudaEventRecord");
			}
		}
		receiveRobots();
		for (Seam& seam : m_seams)
		{
			if (!seam.count)
				continue;
			for (int k = 0; k < 2; ++k)
			{
				Side& me = seam.side[k];
				const Member& mine = m_members[me.world];
				DeviceScope scope(mine.device);
				//	(the other side has read this band: it may change now)
				check(cudaStreamWaitEvent(mine.stream, seam.side[1 - k].pulled, 0), "cudaStreamWaitEvent");
				b4_cuda::SeamMerge(bodies(mine) + me.first * record, me.scratch, me.owners, seam.count, m_recordSize,
									m_posOffset, seam.cut, mine.stream, k == 0);
			}
			m_exchangedBytes += 2ull * seam.count * record;
		}
		check(cudaGetLastError(), "seam merge");
	}

	///	Per robot group: per world, its group (-1: none), rows sent and received, and segments read straight from
	///	the source's buffer (the same GPU, or peer access).
	py::list robotCounts() const
	{
		py::list out;
		for (const RobotExchange& e : m_robots)
		{
			py::list worlds;
			for (size_t i = 0; i < e.parts.size(); ++i)
			{
				const RobotPart& p = e.parts[i];
				int direct = 0;
				for (const auto& s : p.segments)
					direct += readsDirectly((int)i, s[0]) ? 1 : 0;
				worlds.append(py::dict("group"_a = p.group, "send"_a = p.numSend, "receive"_a = p.numReceive,
									   "segments"_a = p.segments.size(), "direct"_a = direct));
			}
			out.append(worlds);
		}
		return out;
	}

	///	Waits for every world's stream.
	void synchronize()
	{
		for (Member& m : m_members)
		{
			DeviceScope scope(m.device);
			check(cudaStreamSynchronize(m.stream), "cudaStreamSynchronize");
		}
	}

	///	Bytes the seam exchanges copied between the GPUs so far.
	unsigned long long exchangedBytes() const { return m_exchangedBytes; }
	void resetExchangedBytes() { m_exchangedBytes = 0; }

	///	A seam's owner flags on each side, as the next step will use them (a check that the sides agree).
	py::tuple owners(int s) const
	{
		if (s < 0 || s >= (int)m_seams.size())
			throw std::out_of_range("SplitStep: no such seam");
		const Seam& seam = m_seams[s];
		py::tuple out(2);
		for (int k = 0; k < 2; ++k)
		{
			py::array_t<unsigned char> flags(seam.count);
			if (seam.count)
			{
				const Member& m = m_members[seam.side[k].world];
				py::gil_scoped_release release;
				DeviceScope scope(m.device);
				check(cudaStreamSynchronize(m.stream), "cudaStreamSynchronize");
				check(cudaMemcpy(flags.mutable_data(), seam.side[k].owners, seam.count, cudaMemcpyDeviceToHost),
					  "cudaMemcpy");
			}
			out[k] = flags;
		}
		return out;
	}

private:
	struct Member
	{
		World* world = nullptr;
		int device = 0;
		cudaStream_t stream = 0;
		cudaEvent_t stepped = nullptr;
	};
	struct Side
	{
		int world = 0;
		int first = 0;  // the band's first record in the world
		unsigned char* scratch = nullptr;  // the other side's band, copied over
		unsigned char* owners = nullptr;   // whether this side owns each body of the band (SeamMerge's ownsA)
		cudaEvent_t pulled = nullptr;      // this side has copied the other's band
	};
	struct Seam
	{
		Side side[2];
		int count = 0;
		double cut = 0.;
	};
	///	A world's part of a robot group's exchange (addRobots).
	struct RobotPart
	{
		int group = -1;
		b4_cuda::RobotRowArrays rows = {};
		int numSend = 0, numReceive = 0;
		int* sendRows = nullptr;
		int* receiveRows = nullptr;
		float* send = nullptr;     // this world's rows that others copy, gathered after its step
		float* receive = nullptr;  // the rows of its copies, when they come through the host
		cudaEvent_t sent = nullptr;
		cudaEvent_t pulled = nullptr;
		std::vector<std::array<int, 3>> segments;
		std::vector<int> receivers;
		bool pulledOnce = false;
	};
	struct RobotExchange
	{
		std::vector<RobotPart> parts;  // per world
	};

	///	After the worlds' steps: each owner gathers the rows its receivers copy (once they have pulled the last).
	void sendRobots()
	{
		for (RobotExchange& e : m_robots)
			for (size_t i = 0; i < e.parts.size(); ++i)
			{
				RobotPart& p = e.parts[i];
				if (!p.numSend)
					continue;
				const Member& m = m_members[i];
				DeviceScope scope(m.device);
				for (int j : p.receivers)
					if (e.parts[j].pulledOnce)
						check(cudaStreamWaitEvent(m.stream, e.parts[j].pulled, 0), "cudaStreamWaitEvent");
				b4_cuda::GatherRobotRows(p.rows, p.sendRows, p.numSend, p.send, m.stream);
				check(cudaEventRecord(p.sent, m.stream), "cudaEventRecord");
			}
	}

	///	Each world's copies from their owners' send buffers, then their links to the new state.
	void receiveRobots()
	{
		std::vector<char> moved(m_members.size(), 0);
		for (RobotExchange& e : m_robots)
			for (size_t i = 0; i < e.parts.size(); ++i)
			{
				RobotPart& p = e.parts[i];
				if (!p.numReceive)
					continue;
				const Member& m = m_members[i];
				DeviceScope scope(m.device);
				const size_t width = (size_t)p.rows.width;
				size_t at = 0;
				for (const auto& s : p.segments)
				{
					const RobotPart& source = e.parts[s[0]];
					check(cudaStreamWaitEvent(m.stream, source.sent, 0), "cudaStreamWaitEvent");
					if (s[2] > 0)
					{
						const float* from = source.send + (size_t)s[1] * width;
						if (!readsDirectly((int)i, s[0]))
						{
							//	(no peer access: the driver stages the copy through the host)
							check(cudaMemcpyPeerAsync(p.receive + at * width, m.device, from, m_members[s[0]].device,
													  (size_t)s[2] * width * sizeof(float), m.stream),
								  "cudaMemcpyPeerAsync");
							from = p.receive + at * width;
						}
						b4_cuda::ScatterRobotRows(p.rows, p.receiveRows + at, s[2], from, m.stream);
					}
					at += s[2];
				}
				check(cudaEventRecord(p.pulled, m.stream), "cudaEventRecord");
				p.pulledOnce = true;
				moved[i] = 1;
			}
		for (size_t i = 0; i < m_members.size(); ++i)
			if (moved[i])
			{
				DeviceScope scope(m_members[i].device);
				m_members[i].world->syncArticulations();
			}
	}

	///	Whether world i's kernels can read world j's memory: the same device, or peer access enabled
	///	(enable_peer_access: NVLink or P2P over PCIe).
	bool readsDirectly(int i, int j) const
	{
		const int a = m_members[i].device, b = m_members[j].device;
		return a == b || enabledPeers().count({a, b});
	}

	static int* upload(const std::vector<int>& values)
	{
		if (values.empty())
			return nullptr;
		int* d = nullptr;
		check(cudaMalloc(&d, values.size() * sizeof(int)), "cudaMalloc");
		check(cudaMemcpy(d, values.data(), values.size() * sizeof(int), cudaMemcpyHostToDevice), "cudaMemcpy");
		return d;
	}

	static float* allocate(size_t floats)
	{
		if (!floats)
			return nullptr;
		float* d = nullptr;
		check(cudaMalloc(&d, floats * sizeof(float)), "cudaMalloc");
		return d;
	}

	static unsigned char* bodies(const Member& m) { return reinterpret_cast<unsigned char*>(m.world->bodiesPtr()); }

	///	World i's thread: its step, each time step() asks, on its device.
	void work(int i)
	{
		Member& m = m_members[i];
		cudaSetDevice(m.device);
		unsigned long long seen = 0;
		for (;;)
		{
			float dt;
			{
				std::unique_lock<std::mutex> lock(m_mutex);
				m_wake.wait(lock, [&] { return m_quit || m_generation != seen; });
				if (m_quit)
					return;
				seen = m_generation;
				dt = m_dt;
			}
			std::exception_ptr error;
			try
			{
				DeviceScope scope(m.device);
				m.world->step(dt);
				check(cudaEventRecord(m.stepped, m.stream), "cudaEventRecord");
			}
			catch (...)
			{
				error = std::current_exception();
			}
			{
				std::lock_guard<std::mutex> lock(m_mutex);
				m_errors[i] = error;
				if (--m_pending == 0)
					m_enqueued.notify_one();
			}
		}
	}

	static void check(cudaError_t err, const char* what)
	{
		if (err != cudaSuccess)
			throw std::runtime_error(std::string("SplitStep: ") + what + ": " + cudaGetErrorString(err));
	}

	std::vector<Member> m_members;
	std::vector<Seam> m_seams;
	std::vector<RobotExchange> m_robots;
	int m_recordSize = 0;
	int m_posOffset = 0;
	unsigned long long m_exchangedBytes = 0;
	//	the worlds' threads (work)
	std::vector<std::thread> m_threads;
	std::mutex m_mutex;
	std::condition_variable m_wake, m_enqueued;
	unsigned long long m_generation = 0;
	int m_pending = 0;
	float m_dt = 0.f;
	bool m_quit = false;
	std::vector<std::exception_ptr> m_errors;
};

void bindSplitStep(py::module_& m)
{
	py::class_<SplitStep>(m, "SplitStep", py::module_local(),
						  "The step of a scene split across GPUs (world_split.py's SplitWorld): every world's step and\n"
						  "the seam exchange, enqueued on the worlds' streams and ordered between the GPUs by events;\n"
						  "the host waits for no GPU. See split_step.inc.")
		.def(py::init<const std::vector<World*>&, const std::vector<std::array<int, 5>>&, const std::vector<double>&,
					  const std::vector<py::array_t<unsigned char, py::array::c_style | py::array::forcecast>>&, int,
					  int>(),
			 py::arg("worlds"), py::arg("seams"), py::arg("cuts"), py::arg("owners"), py::arg("record_size"),
			 py::arg("pos_offset"), py::keep_alive<1, 2>(),
			 "worlds: a NativeWorld per GPU. seams[s]: (left world, right world, first record of the band in the left\n"
			 "world, in the right world, records), cuts[s] its x, owners[s] the left world's owner flags of the band\n"
			 "(uint8 per record: bit 0 owned by the left world, bit 1 pinned). record_size, pos_offset: of\n"
			 "b4_RigidBodyData (struct_layout).")
		.def("step", &SplitStep::step, py::arg("dt") = 1.f / 60.f, py::call_guard<py::gil_scoped_release>(),
			 "Every world's step, then the seam exchange: enqueued without waiting for a GPU.")
		.def("add_robots", &SplitStep::addRobots, py::arg("groups"), py::arg("send_rows"), py::arg("segments"),
			 py::arg("receive_rows"), py::arg("arrays") = std::vector<std::string>{"q", "qd"},
			 "A robot group that several worlds simulate: world i holds it as its group groups[i] (-1: none of its\n"
			 "robots), sends its rows send_rows[i] (its own robots that other worlds copy, a block per receiver)\n"
			 "and receives segments[i] (source world, offset in the source's send rows, rows) into its rows\n"
			 "receive_rows[i] (its copies), of the arrays (default q and qd). After every step the copies get\n"
			 "their owners' rows and their links follow (sync_articulations).")
		.def("robot_counts", &SplitStep::robotCounts,
			 "Per robot group, per world: {group, send, receive, segments, direct}.")
		.def("exchange", &SplitStep::exchange, py::call_guard<py::gil_scoped_release>(),
			 "The seam and robot exchanges alone, after the worlds' steps.")
		.def("synchronize", &SplitStep::synchronize, py::call_guard<py::gil_scoped_release>(),
			 "Wait for every world's stream.")
		.def_property_readonly("exchanged_bytes", &SplitStep::exchangedBytes,
							   "Bytes the seam exchanges copied between the GPUs so far.")
		.def("reset_exchanged_bytes", &SplitStep::resetExchangedBytes)
		.def("owners", &SplitStep::owners, py::arg("seam"),
			 "A seam's owner flags (uint8 per body of its band) on its left and right world, as the next step\n"
			 "uses them.");
}
