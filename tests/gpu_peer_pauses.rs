//! A GPU peer's waits leave pauses of the whole context out of their
//! deadlines.
//!
//! Two tests. The wait clock, fed readings it did not take: a step
//! shorter than the pause cutoff counts, a step at or past it is counted
//! as a pause and left out, and a cutoff of zero counts every step. And
//! the waits themselves beside a neighbor the test starts: its own binary
//! run again as a child that holds every multiprocessor in 20 ms kernels
//! from its own context, while the parent runs team ops and waves at a
//! 1 ms deadline.
//!
//! Requires a CUDA device and NVRTC.
#![cfg(feature = "gpu-peer")]

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use flynnel::gpu_peer::wave::{Frontier, Resume, SliceBudget, WaveSpec};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, STATUS_DONE, STATUS_TEAM_INCOMPLETE, layout};

mod common;

/// op 400 runs a wait clock over the readings in its payload: the pause
/// cutoff, a count n of at most 64, then n clock readings, the first
/// starting the clock, each a u64; it writes the time spent and the pauses
/// counted, as two u64, after the readings. op 401 does nothing. op 402 is a chain
/// wave: each segment pushes one child until `args[1]` generations of
/// `args[0]` ids have run.
const OPS: &str = r#"
__device__ unsigned pause_chain(unsigned char* block, unsigned count, volatile unsigned* args,
                                unsigned team_rank, unsigned team_size)
{
    flw_slice s;
    u32 bad = flw_slice_begin(&s, block, count, team_rank, team_size);
    if (bad != 0u) return bad;
    unsigned segments = args[0];
    unsigned generations = args[1];
    while (s.running) {
        for (u32 q = flw_first(&s); q < s.end; q += flw_stride(&s)) {
            u32 id = flw_id(&s, q);
            if (id / segments + 1u < generations) flw_push(&s, id + segments);
        }
        flw_generation_end(&s);
    }
    return flw_slice_end(&s);
}

extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    if (op == 400u) {
        if (team_rank == 0u && threadIdx.x == 0) {
            volatile unsigned long long* w = (volatile unsigned long long*)payload;
            unsigned long long pause = w[0];
            unsigned n = (unsigned)w[1];
            if (n > 64u) return 1u;
            wait_clock c;
            wait_start(&c, w[2]);
            unsigned long long spent = 0ull;
            for (unsigned i = 1u; i < n; i++) spent = wait_step(&c, w[2 + i], pause);
            w[2 + n] = spent;
            w[3 + n] = (unsigned long long)c.pauses;
        }
        return 0u;
    }
    if (op == 401u) return 0u;
    if (op == 402u) return pause_chain(block, count, (volatile unsigned*)payload, team_rank, team_size);
    return 1u;
}
"#;

const OP_CLOCK: u32 = layout::OP_USER_BASE + 300;
const OP_NOTHING: u32 = layout::OP_USER_BASE + 301;
const OP_CHAIN: u32 = layout::OP_USER_BASE + 302;

/// Bytes of resident-parameter block a slot carries before the payload a
/// user op is handed: `submit_user` writes the arguments after it, and
/// `read_result` returns the slot from its start.
const RESIDENT_PREFIX: usize = 8;

/// The wait clock's time spent and pauses over `readings` at `pause_ns`.
fn clock_run(peer: &mut GpuPeer, pause_ns: u64, readings: &[u64]) -> (u64, u64) {
    let n = readings.len();
    let mut words = vec![pause_ns, n as u64];
    words.extend_from_slice(readings);
    words.extend([0u64, 0]);
    let args: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let t = peer.submit_user(OP_CLOCK, None, &args).expect("submit the clock op");
    let status = peer.wait_status(t, Duration::from_secs(10)).expect("the clock op retires");
    assert_eq!(status, STATUS_DONE, "the clock op retires done");
    let mut payload = vec![0u8; RESIDENT_PREFIX + args.len()];
    peer.read_result(t, &mut payload).expect("the result fits the slot");
    peer.reap(t).expect("reap");
    let word = |i: usize| {
        let at = RESIDENT_PREFIX + 8 * i;
        u64::from_le_bytes(payload[at..at + 8].try_into().expect("eight bytes"))
    };
    (word(2 + n), word(3 + n))
}

#[test]
fn a_wait_clock_leaves_steps_at_the_cutoff_out_and_counts_them() {
    let _device = common::device();
    let mut peer = GpuPeer::init(GpuPeerConfig {
        user_ops_cuda: Some(OPS.to_string()),
        ..GpuPeerConfig::default()
    })
    .expect("a CUDA device and NVRTC are required for this test");
    // Steps of 500 ns, 4 us, 5 ms, 63,999 ns, exactly the cutoff, and 1 ns.
    let readings = [
        1_000_000, 1_000_500, 1_004_500, 6_004_500, 6_068_499, 6_132_499, 6_132_500,
    ];
    assert_eq!(
        clock_run(&mut peer, 64_000, &readings),
        (500 + 4_000 + 63_999 + 1, 2),
        "the 5 ms step and the step of exactly the cutoff are pauses, the rest is time spent"
    );
    assert_eq!(
        clock_run(&mut peer, 0, &readings),
        (6_132_500 - 1_000_000, 0),
        "a cutoff of zero counts every step"
    );
    let steady = [10_000, 30_000, 93_999, 157_998];
    assert_eq!(
        clock_run(&mut peer, 64_000, &steady),
        (157_998 - 10_000, 0),
        "steps under the cutoff are all time spent"
    );
}

/// Set in the child that plays the neighbor.
const NEIGHBOR: &str = "FLYNNEL_TEST_GPU_BURNER";

/// What the child prints once its first kernel has run.
const READY: &str = "gpu burner running";

/// How long the child holds the device: past the parent's whole region.
const HOLD: Duration = Duration::from_secs(15);

/// This test's name, which the child is started with.
const NAME: &str = "waits_beside_a_neighbor_leave_its_pauses_out_of_their_deadlines";

/// The team and wave barrier deadline the parent runs at.
const DEADLINE: Duration = Duration::from_millis(1);

const TEAM_OPS: usize = 10_000;
const WAVES: usize = 50;
const SEGMENTS: u32 = 32;
const GENERATIONS: u32 = 500;

/// Holds every multiprocessor for `ns` by the device's global timer.
const BURN: &str = r#"
extern "C" __global__ void burn(unsigned long long ns, unsigned int* sink)
{
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    unsigned int x = threadIdx.x;
    do {
        x = x * 1664525u + 1013904223u;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
    if (x == 0xFFFFFFFFu) sink[0] = x;
}
"#;

/// The child's life: 20 ms kernels on two blocks a multiprocessor, one
/// after another from its own context, until `hold` has passed.
fn burn(hold: Duration) {
    use cudarc::driver::sys::CUdevice_attribute;
    use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
    let ctx = CudaContext::new(0).expect("a CUDA context for the burner");
    let sms = ctx
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .expect("the multiprocessor count") as u32;
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx(BURN).expect("compile the burner");
    let module = ctx.load_module(ptx).expect("load the burner");
    let f = module.load_function("burn").expect("the burn kernel");
    let sink = stream.alloc_zeros::<u32>(1).expect("a sink word");
    let ns: u64 = 20_000_000;
    let cfg = LaunchConfig { grid_dim: (sms * 2, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let until = Instant::now() + hold;
    let mut first = true;
    while Instant::now() < until {
        let mut b = stream.launch_builder(&f);
        b.arg(&ns);
        b.arg(&sink);
        // SAFETY: the arguments match burn(u64, u32*), and the sink lives
        // for the whole run.
        unsafe { b.launch(cfg) }.expect("launch the burner");
        stream.synchronize().expect("the burner's kernel finishes");
        if first {
            println!("{READY}");
            first = false;
        }
    }
}

#[test]
fn waits_beside_a_neighbor_leave_its_pauses_out_of_their_deadlines() {
    if std::env::var_os(NEIGHBOR).is_some() {
        burn(HOLD);
        return;
    }

    let _device = common::device();
    let mut child = Command::new(std::env::current_exe().expect("this test's own binary"))
        .args([NAME, "--exact", "--nocapture", "--test-threads=1"])
        .env(NEIGHBOR, "1")
        .stdout(Stdio::piped())
        .spawn()
        .expect("start the burner");
    let pid = child.id();
    let mut lines = BufReader::new(child.stdout.take().expect("the burner's stdout")).lines();
    let mut ready = false;
    for line in lines.by_ref() {
        match line {
            Ok(text) if text.contains(READY) => {
                ready = true;
                break;
            }
            Ok(_) => {}
            Err(e) => panic!("reading the burner's output, pid {pid}: {e}"),
        }
    }
    // The rest of the child's output is read to its end, so its last
    // writes never meet a closed pipe.
    let drain = std::thread::spawn(move || {
        for line in lines {
            if let Err(e) = line {
                panic!("draining the burner's output, pid {pid}: {e}");
            }
        }
    });
    assert!(ready, "the burner, pid {pid}, exited without running a kernel");

    let mut watch = common::DeviceMemoryWatch::before_setup();
    watch.exclude(pid);
    let mut peer = GpuPeer::init(GpuPeerConfig {
        lanes: 2,
        lane_teams: vec![8, 16],
        barrier_deadline_ns: DEADLINE.as_nanos() as u64,
        user_ops_cuda: Some(OPS.to_string()),
        vram_block_bytes: 65_536,
        vram_blocks: 1024,
        ..GpuPeerConfig::default()
    })
    .expect("a CUDA device and NVRTC are required for this test");
    watch.setup_done();

    let mut incomplete = 0usize;
    let mut other = Vec::new();
    for i in 0..TEAM_OPS {
        let t = peer.submit_user_on_lane(OP_NOTHING, None, &[0u8; 8], 0).expect("submit a team op");
        let status = peer.wait_status(t, Duration::from_secs(10)).expect("the team op retires");
        peer.reap(t).expect("reap");
        match status {
            STATUS_DONE => {}
            STATUS_TEAM_INCOMPLETE => incomplete += 1,
            s => other.push((i, s)),
        }
    }
    let team_pauses = peer.barrier_pauses();

    let args: Vec<u8> = [SEGMENTS, GENERATIONS].iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut failed = Vec::new();
    let mut wave_pauses = 0u64;
    for w in 0..WAVES {
        let wave = peer
            .create_wave_on_lane(
                &WaveSpec {
                    roots: (0..SEGMENTS).collect(),
                    id_capacity: SEGMENTS * (GENERATIONS + 2),
                    arena_bytes: 64,
                    frontier: Frontier::Global,
                    resume: Resume::Device,
                    slice_budget: SliceBudget::Detected,
                    barrier_deadline: DEADLINE,
                    done_deadline: Some(Duration::from_millis(500)),
                    longest_generation_seed: Duration::ZERO,
                    rob: None,
                },
                1,
            )
            .expect("create the wave");
        let t = peer.submit_wave(&wave, OP_CHAIN, &args).expect("submit the wave");
        let status = peer.wait_status(t, Duration::from_secs(60)).expect("the wave retires");
        peer.reap(t).expect("reap the wave");
        let stats = peer.wave_stats(&wave).expect("read the wave");
        peer.release_wave(wave).expect("release the wave");
        wave_pauses += u64::from(stats.barrier_pauses);
        if status != STATUS_DONE || stats.generations != GENERATIONS {
            failed.push((w, status, stats.generations, stats.barrier_timeouts));
        }
    }

    let measured = watch.measured_or_say_why("an incomplete team or a failed wave beside the burner");
    let status = child.wait().expect("wait for the burner");
    drain.join().expect("the drain thread");
    assert!(status.success(), "the burner, pid {pid}, failed: {status}");
    println!(
        "team ops {TEAM_OPS}: {incomplete} incomplete, {team_pauses} pauses; waves {WAVES}: {} failed, \
         {wave_pauses} pauses",
        failed.len()
    );
    assert!(other.is_empty(), "team ops retired with neither done nor incomplete: {other:?}");
    if team_pauses == 0 && wave_pauses == 0 {
        println!("UNMEASURED: the burner caused no pause of the context, so no wait ran across one");
    }
    if measured {
        assert_eq!(incomplete, 0, "team ops retired incomplete across pauses of the context");
        assert!(failed.is_empty(), "waves failed across pauses of the context: {failed:?}");
    }
}
