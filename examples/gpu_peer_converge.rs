//! A loop with a convergence branch run on the device, against the same
//! loop driven by the host: Jacobi iteration on a dense n x n system with a
//! unit diagonal and positive off-diagonal entries summing to about 0.8 per
//! row, from x = 0 until the largest change in a sweep is at most 1e-5, for
//! n from 32 to 1024.
//!
//! Every side rounds each operation as the host does, so every device solve
//! must end on the CPU's x bit for bit after the CPU's number of sweeps;
//! each is checked before its time is kept.
//!
//! - `cpu`: the loop on the calling thread.
//! - `host`: one doorbell op per sweep on a one-block lane; the host reads
//!   the sweep's largest change and decides whether to submit another.
//! - `in_op`: the whole loop inside one op on a one-block lane.
//! - `wave_1`, `wave_4`: a wave with one segment per row, on a lane of one
//!   block and on a lane of four. A generation is one sweep; its segments
//!   read the previous sweep's largest change and stop by pushing nothing.
//! - `host_again`, `wave_1_again`: the host and `wave_1` arms run a second
//!   time each round, reported over the first, the run's own noise.
//!
//! Arms rotate their order every round. Times are host wall time from the
//! first submit to the last result, medians over the rounds; the `_device`
//! columns are the device's timer around the loop, and `create` is the
//! wave's creation, timed apart.
//!
//! Run with:
//!   cargo run --release --features gpu-peer --example gpu_peer_converge -- [rounds]
//!
//! Default 21 rounds. Requires an NVIDIA GPU and driver at runtime, and
//! NVRTC for the user ops; the example exits with a message when the peer
//! cannot start.

use std::time::{Duration, Instant};

use flynnel::gpu_peer::wave::{Frontier, Resume, SliceBudget, WaveSpec};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, ResidentHandle, STATUS_DONE, layout};

/// Op 700 runs one sweep and reports its largest change in args[5]; op 701
/// runs the loop and reports sweeps in args[5], the last largest change in
/// args[6] and device nanoseconds in args[7..9]; op 702 is the wave. The
/// operand span holds A by columns (a_cols[j * n + i] = a[i][j]), b, x0,
/// x1, one largest-change word per sweep, then the wave's report: start and
/// end timer readings, sweeps run and the last largest change.
const OPS: &str = r#"
#define JACOBI_MAX_N 1024u

__shared__ float jacobi_x[JACOBI_MAX_N];
__shared__ unsigned jacobi_largest;

__device__ __forceinline__ float jacobi_load_f32(const float* p) { return *(const volatile float*)p; }
__device__ __forceinline__ unsigned jacobi_load_u32(const unsigned* p) { return *(const volatile unsigned*)p; }

// Row i of a sweep over jacobi_x: b[i] less a[i][j] * x[j] for every j but
// i, in j order, over a[i][i].
__device__ float jacobi_row(const float* a_cols, const float* b, unsigned n, unsigned i)
{
    float s = __ldcg(b + i);
    for (unsigned j = 0; j < n; j++) {
        if (j != i) s = __fsub_rn(s, __fmul_rn(__ldcg(a_cols + (unsigned long long)j * n + i), jacobi_x[j]));
    }
    return __fdiv_rn(s, __ldcg(a_cols + (unsigned long long)i * n + i));
}

// Loads the sweep's x into jacobi_x, writes this block's rows of the next x
// and returns this thread's largest change as float bits.
__device__ unsigned jacobi_rows(const float* a_cols, const float* b, const float* src, float* dst,
                                unsigned n, unsigned first, unsigned step)
{
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) jacobi_x[j] = jacobi_load_f32(src + j);
    __syncthreads();
    unsigned local = 0u;
    for (unsigned i = first; i < n; i += step) {
        float v = jacobi_row(a_cols, b, n, i);
        *(volatile float*)(dst + i) = v;
        unsigned d = __float_as_uint(fabsf(__fsub_rn(v, jacobi_x[i])));
        if (d > local) local = d;
    }
    return local;
}

__device__ unsigned jacobi_sweep(unsigned char* block, unsigned count, volatile unsigned* args,
                                 unsigned team_size)
{
    unsigned n = args[0];
    unsigned k = args[1];
    if (team_size != 1u || block == (unsigned char*)0 || n == 0u || n > JACOBI_MAX_N
        || count < 4u * n * (n + 3u)) return 1u;
    const float* a_cols = (const float*)block;
    const float* b = a_cols + n * n;
    float* x0 = (float*)(b + n);
    float* x1 = x0 + n;
    if (threadIdx.x == 0) jacobi_largest = 0u;
    unsigned local = jacobi_rows(a_cols, b, (k & 1u) ? x1 : x0, (k & 1u) ? x0 : x1, n, threadIdx.x, blockDim.x);
    atomicMax(&jacobi_largest, local);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) args[5] = jacobi_largest;
    return 0u;
}

__device__ unsigned jacobi_loop(unsigned char* block, unsigned count, volatile unsigned* args,
                                unsigned team_size)
{
    unsigned n = args[0];
    unsigned max_sweeps = args[1];
    unsigned tolerance = args[2];
    if (team_size != 1u || block == (unsigned char*)0 || n == 0u || n > JACOBI_MAX_N
        || count < 4u * n * (n + 3u)) return 1u;
    const float* a_cols = (const float*)block;
    const float* b = a_cols + n * n;
    float* x0 = (float*)(b + n);
    float* x1 = x0 + n;
    unsigned long long t0 = 0ull;
    if (threadIdx.x == 0) t0 = gtimer();
    unsigned sweeps = max_sweeps;
    unsigned last = 0u;
    for (unsigned k = 0; k < max_sweeps; k++) {
        if (threadIdx.x == 0) jacobi_largest = 0u;
        unsigned local = jacobi_rows(a_cols, b, (k & 1u) ? x1 : x0, (k & 1u) ? x0 : x1, n, threadIdx.x, blockDim.x);
        atomicMax(&jacobi_largest, local);
        __syncthreads();
        last = jacobi_largest;
        __syncthreads();
        if (last <= tolerance) {
            sweeps = k + 1u;
            break;
        }
    }
    __threadfence();
    if (threadIdx.x == 0) {
        unsigned long long dt = gtimer() - t0;
        args[5] = sweeps;
        args[6] = last;
        args[7] = (unsigned)dt;
        args[8] = (unsigned)(dt >> 32);
    }
    return 0u;
}

__device__ unsigned jacobi_wave(unsigned char* block, unsigned count, volatile unsigned* args,
                                unsigned team_rank, unsigned team_size)
{
    flw_slice s;
    u32 bad = flw_slice_begin(&s, block, count, team_rank, team_size);
    if (bad != 0u) return bad;
    unsigned n = args[0];
    unsigned max_sweeps = args[1];
    unsigned tolerance = args[2];
    unsigned char* operands = (unsigned char*)((unsigned long long)args[3] | ((unsigned long long)args[4] << 32));
    const float* a_cols = (const float*)operands;
    const float* b = a_cols + n * n;
    float* x0 = (float*)(b + n);
    float* x1 = x0 + n;
    unsigned* largest = (unsigned*)(x1 + n);
    unsigned report_off = (4u * (n * n + 3u * n) + 4u * max_sweeps + 7u) & ~7u;
    volatile unsigned long long* stamps = (volatile unsigned long long*)(operands + report_off);
    volatile unsigned* result = (volatile unsigned*)(operands + report_off + 16u);
    while (s.running) {
        // Every id of a generation belongs to one sweep, so its first id names it.
        unsigned k = flw_id(&s, s.start) / n;
        unsigned prev = k == 0u ? 0xFFFFFFFFu : jacobi_load_u32(largest + k - 1u);
        if (k > 0u && (prev <= tolerance || k >= max_sweeps)) {
            if (team_rank == 0u && threadIdx.x == 0u) {
                stamps[1] = gtimer();
                result[0] = k;
                result[1] = prev;
                __threadfence();
            }
        } else {
            if (k == 0u && team_rank == 0u && threadIdx.x == 0u) stamps[0] = gtimer();
            if (threadIdx.x == 0) jacobi_largest = 0u;
            const float* src = (k & 1u) ? x1 : x0;
            float* dst = (k & 1u) ? x0 : x1;
            for (unsigned j = threadIdx.x; j < n; j += blockDim.x) jacobi_x[j] = jacobi_load_f32(src + j);
            __syncthreads();
            unsigned local = 0u;
            for (u32 q = flw_first(&s); q < s.end; q += flw_stride(&s)) {
                u32 id = flw_id(&s, q);
                unsigned i = id - k * n;
                float v = jacobi_row(a_cols, b, n, i);
                *(volatile float*)(dst + i) = v;
                unsigned d = __float_as_uint(fabsf(__fsub_rn(v, jacobi_x[i])));
                if (d > local) local = d;
                flw_push(&s, id + n);
            }
            atomicMax(&jacobi_largest, local);
            __syncthreads();
            if (threadIdx.x == 0) atomicMax(largest + k, jacobi_largest);
            __threadfence();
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
    volatile unsigned* args = (volatile unsigned*)payload;
    if (op == 700u) return jacobi_sweep(block, count, args, team_size);
    if (op == 701u) return jacobi_loop(block, count, args, team_size);
    if (op == 702u) return jacobi_wave(block, count, args, team_rank, team_size);
    return 1u;
}
"#;

/// Host opcodes of the three device ops above.
const OP_SWEEP: u32 = layout::OP_USER_BASE + 600;
const OP_LOOP: u32 = layout::OP_USER_BASE + 601;
const OP_WAVE: u32 = layout::OP_USER_BASE + 602;
const PREFIX: usize = layout::RESIDENT_PARAMS_BYTES;
const MAX_SWEEPS: u32 = 200;
const TOLERANCE: f32 = 1e-5;
const SIZES: [usize; 6] = [32, 64, 128, 256, 512, 1024];

struct Problem {
    n: usize,
    /// By rows, for the CPU's loop.
    a: Vec<f32>,
    /// By columns, for the device's coalesced reads.
    a_cols: Vec<f32>,
    b: Vec<f32>,
}

/// Byte offsets of x0 and the wave's report in the operand span, and the
/// span's length.
struct Offsets {
    x0: usize,
    report: usize,
    len: usize,
}

impl Offsets {
    fn of(n: usize) -> Self {
        let report = (4 * (n * n + 3 * n) + 4 * MAX_SWEEPS as usize + 7) & !7;
        Self { x0: 4 * (n * n + n), report, len: report + 24 }
    }

    /// Where x sits after `sweeps` sweeps: sweep k writes x1 when k is even
    /// and x0 when it is odd.
    fn x_after(&self, n: usize, sweeps: u32) -> usize {
        if sweeps % 2 == 1 { self.x0 + 4 * n } else { self.x0 }
    }
}

/// splitmix64, so every size starts from entries with no structure.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f64 {
    (splitmix(state) >> 11) as f64 / (1u64 << 53) as f64
}

fn problem(n: usize) -> Problem {
    let mut s = 0x5eed_0000 + n as u64;
    let mut a = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = if i == j {
                1.0
            } else {
                let u = 2.0 * unit(&mut s) - 1.0;
                (0.8 / (n - 1) as f64 * (1.0 + 0.5 * u)) as f32
            };
        }
    }
    let b = (0..n).map(|_| (0.5 + unit(&mut s)) as f32).collect();
    let mut a_cols = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            a_cols[j * n + i] = a[i * n + j];
        }
    }
    Problem { n, a, a_cols, b }
}

/// The loop on the calling thread: x, sweeps run, last largest change as
/// float bits.
fn cpu_solve(p: &Problem) -> (Vec<f32>, u32, u32) {
    let n = p.n;
    let mut x = vec![0f32; n];
    let mut next = vec![0f32; n];
    let mut last = 0u32;
    for k in 0..MAX_SWEEPS {
        let mut largest = 0u32;
        for i in 0..n {
            let row = &p.a[i * n..(i + 1) * n];
            let mut s = p.b[i];
            for j in 0..n {
                if j != i {
                    s -= row[j] * x[j];
                }
            }
            let v = s / row[i];
            let d = (v - x[i]).abs().to_bits();
            if d > largest {
                largest = d;
            }
            next[i] = v;
        }
        std::mem::swap(&mut x, &mut next);
        last = largest;
        if largest <= TOLERANCE.to_bits() {
            return (x, k + 1, last);
        }
    }
    (x, MAX_SWEEPS, last)
}

/// One device solve: host wall time, the device's own time where the arm
/// has one, the wave's creation time, sweeps run and the last largest
/// change.
struct Solve {
    wall_ns: f64,
    device_ns: Option<f64>,
    create_ns: Option<f64>,
    sweeps: u32,
    last: u32,
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

fn args(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn run_host(peer: &mut GpuPeer, span: &ResidentHandle, n: u32) -> Solve {
    let t = Instant::now();
    let (mut sweeps, mut last) = (MAX_SWEEPS, 0u32);
    for k in 0..MAX_SWEEPS {
        let ticket = peer.submit_user(OP_SWEEP, Some(span), &args(&[n, k, 0, 0, 0, 0])).expect("submit a sweep");
        assert_eq!(peer.wait(ticket, Duration::from_secs(5)).expect("a sweep retires"), STATUS_DONE);
        let mut out = [0u8; PREFIX + 24];
        peer.read_result(ticket, &mut out).expect("read the sweep's change");
        peer.reap(ticket).expect("reap a sweep");
        last = word(&out, PREFIX + 20);
        if last <= TOLERANCE.to_bits() {
            sweeps = k + 1;
            break;
        }
    }
    Solve { wall_ns: t.elapsed().as_nanos() as f64, device_ns: None, create_ns: None, sweeps, last }
}

fn run_in_op(peer: &mut GpuPeer, span: &ResidentHandle, n: u32) -> Solve {
    let t = Instant::now();
    let ticket = peer
        .submit_user(OP_LOOP, Some(span), &args(&[n, MAX_SWEEPS, TOLERANCE.to_bits(), 0, 0, 0, 0, 0, 0]))
        .expect("submit the loop");
    assert_eq!(peer.wait(ticket, Duration::from_secs(30)).expect("the loop retires"), STATUS_DONE);
    let mut out = [0u8; PREFIX + 36];
    peer.read_result(ticket, &mut out).expect("read the loop's report");
    peer.reap(ticket).expect("reap the loop");
    let wall_ns = t.elapsed().as_nanos() as f64;
    let dt = u64::from(word(&out, PREFIX + 28)) | u64::from(word(&out, PREFIX + 32)) << 32;
    Solve {
        wall_ns,
        device_ns: Some(dt as f64),
        create_ns: None,
        sweeps: word(&out, PREFIX + 20),
        last: word(&out, PREFIX + 24),
    }
}

fn run_wave(peer: &mut GpuPeer, span: &ResidentHandle, offsets: &Offsets, n: u32, lane: u32) -> Solve {
    let create_start = Instant::now();
    let wave = peer
        .create_wave_on_lane(
            &WaveSpec {
                roots: (0..n).collect(),
                id_capacity: n * (MAX_SWEEPS + 2),
                arena_bytes: 64,
                frontier: Frontier::Global,
                resume: Resume::Device,
                slice_budget: SliceBudget::Detected,
                barrier_deadline: Duration::from_millis(50),
                done_deadline: Some(Duration::from_millis(500)),
                longest_generation_seed: Duration::ZERO,
                rob: None,
            },
            lane,
        )
        .expect("create the wave");
    let create_ns = create_start.elapsed().as_nanos() as f64;
    let (addr, _) = peer.resident_ptr(span).expect("the operands' device address");
    let call = args(&[n, MAX_SWEEPS, TOLERANCE.to_bits(), addr as u32, (addr >> 32) as u32]);
    let t = Instant::now();
    let ticket = peer.submit_wave(&wave, OP_WAVE, &call).expect("submit the wave");
    let status = peer.wait_status(ticket, Duration::from_secs(30)).expect("the wave retires");
    assert_eq!(status, STATUS_DONE, "n={n} lane {lane}: {:?}", peer.wave_stats(&wave));
    peer.reap(ticket).expect("reap the wave");
    let wall_ns = t.elapsed().as_nanos() as f64;
    peer.release_wave(wave).expect("release the wave");
    let mut report = [0u8; 24];
    peer.fetch_bulk_at(span, offsets.report, &mut report).expect("read the wave's report");
    let t0 = u64::from_le_bytes(report[..8].try_into().expect("eight bytes"));
    let t1 = u64::from_le_bytes(report[8..16].try_into().expect("eight bytes"));
    Solve {
        wall_ns,
        device_ns: Some(t1.saturating_sub(t0) as f64),
        create_ns: Some(create_ns),
        sweeps: word(&report, 16),
        last: word(&report, 20),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Cpu,
    Host,
    HostAgain,
    InOp,
    Wave1,
    Wave4,
    Wave1Again,
}

const ARMS: [Arm; 7] = [Arm::Cpu, Arm::Host, Arm::HostAgain, Arm::InOp, Arm::Wave1, Arm::Wave4, Arm::Wave1Again];

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn main() {
    let rounds: usize = std::env::args().nth(1).map_or(21, |s| s.parse().expect("a round count"));
    let mut peer = match GpuPeer::init(GpuPeerConfig {
        lanes: 2,
        lane_teams: vec![1, 4],
        idle_exit_ns: 200_000_000,
        user_ops_cuda: Some(OPS.to_string()),
        vram_block_bytes: 65_536,
        vram_blocks: 1024,
        ..GpuPeerConfig::default()
    }) {
        Ok(peer) => peer,
        Err(e) => {
            println!("the GPU peer did not start on this host, nothing measured: {e}");
            return;
        }
    };
    println!(
        "rounds={rounds} teams={:?} {:?}; medians, us",
        peer.lane_team_size(0),
        peer.lane_team_size(1)
    );
    println!(
        "n     sweeps   cpu       host      in_op    wave_1   wave_4   in_op_device  wave_1_device  create  again/host  again/wave_1"
    );
    for n in SIZES {
        let p = problem(n);
        let (cpu_x, cpu_sweeps, cpu_last) = cpu_solve(&p);
        let want: Vec<u32> = cpu_x.iter().map(|v| v.to_bits()).collect();
        let offsets = Offsets::of(n);
        let mut bytes = vec![0u8; offsets.len];
        for (i, v) in p.a_cols.iter().chain(&p.b).enumerate() {
            bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let span = peer.pin_bulk_on_lane(&bytes, 0).expect("pin the operands on lane 0");
        let zeros = vec![0u8; offsets.len - offsets.x0];
        let mut wall: Vec<Vec<f64>> = vec![Vec::new(); ARMS.len()];
        let mut device: Vec<Vec<f64>> = vec![Vec::new(); ARMS.len()];
        let mut create = Vec::new();
        let n32 = n as u32;
        for round in 0..rounds {
            for step in 0..ARMS.len() {
                let a = (step + round) % ARMS.len();
                let arm = ARMS[a];
                if arm == Arm::Cpu {
                    let t = Instant::now();
                    let (x, sweeps, last) = cpu_solve(&p);
                    wall[a].push(t.elapsed().as_nanos() as f64);
                    assert!(sweeps == cpu_sweeps && last == cpu_last && x == cpu_x, "the CPU loop is deterministic");
                    continue;
                }
                peer.write_resident_bulk_at(&span, offsets.x0, &zeros).expect("zero x, the sweep words and the report");
                let solve = match arm {
                    Arm::Host | Arm::HostAgain => run_host(&mut peer, &span, n32),
                    Arm::InOp => run_in_op(&mut peer, &span, n32),
                    Arm::Wave1 | Arm::Wave1Again => run_wave(&mut peer, &span, &offsets, n32, 0),
                    Arm::Wave4 => run_wave(&mut peer, &span, &offsets, n32, 1),
                    Arm::Cpu => unreachable!("handled above"),
                };
                assert_eq!(
                    (solve.sweeps, solve.last),
                    (cpu_sweeps, cpu_last),
                    "n={n}: a device solve must run the CPU's sweeps to the CPU's last change"
                );
                let mut back = vec![0u8; 4 * n];
                peer.fetch_bulk_at(&span, offsets.x_after(n, solve.sweeps), &mut back).expect("read x back");
                let got: Vec<u32> = back.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
                assert_eq!(got, want, "n={n}: a device solve must end on the CPU's x bit for bit");
                wall[a].push(solve.wall_ns);
                if let Some(d) = solve.device_ns {
                    device[a].push(d);
                }
                if let (Arm::Wave1, Some(c)) = (arm, solve.create_ns) {
                    create.push(c);
                }
            }
        }
        peer.unpin(span).expect("unpin the operands");
        let us = |v: &[f64]| median(v) / 1e3;
        println!(
            "{n:<5} {cpu_sweeps:>6} {:>8.1} {:>9.1} {:>8.1} {:>8.1} {:>8.1} {:>13.1} {:>14.1} {:>7.1} {:>11.3} {:>13.3}",
            us(&wall[0]),
            us(&wall[1]),
            us(&wall[3]),
            us(&wall[4]),
            us(&wall[5]),
            us(&device[3]),
            us(&device[4]),
            us(&create),
            median(&wall[2]) / median(&wall[1]),
            median(&wall[6]) / median(&wall[4])
        );
    }
}
