//! How much slower one dependent chain runs on a single GPU block than on
//! one CPU core: x <- x * m mod 2^(32K), low-half K-word multiplies, for K
//! from 4 to 512 u32 words, on the calling thread, as one doorbell user
//! op on a single block, and as a wave of one segment per step resumed on
//! the device.
//!
//! Every side runs the same schoolbook algorithm: each output column sums
//! the low and high halves of its 32x32 products, then one pass carries.
//! In the doorbell op the block's threads share the columns and thread 0
//! carries, with a block barrier between the phases. In the wave each step
//! is a segment that one thread runs whole and that pushes the next step,
//! so a step costs a generation of the wave besides its multiply. Both
//! device sides are timed on the device, by the global timer around the
//! whole chain, so no round trip is in either figure; the host wall time
//! of the doorbell call is printed beside it. Each side's final value is
//! compared with the CPU's before any time is used.
//!
//! `s_block` and `s_wave` are the device side's nanoseconds per step over
//! the CPU's: below 1 the device step is the faster one.
//!
//! Run with:
//!   cargo run --release --features gpu-peer --example gpu_peer_serial_slowdown -- [steps] [repeats]
//!
//! Defaults: 1000 steps, 5 repeats a width; each column is the median of
//! the repeats. Requires an NVIDIA GPU and driver at runtime, and NVRTC
//! for the user ops; the example exits with a message when the peer
//! cannot start.

use std::time::{Duration, Instant};

use flynnel::gpu_peer::wave::{Frontier, Resume, SliceBudget, WaveSpec};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, STATUS_DONE, layout};

/// Device op 500 runs `args[1]` steps of x <- x * m mod 2^(32 * args[0])
/// over the span, laid out as x (k words), m (k words), then k low-half
/// and k high-half column sums (u64 each), and reports the device
/// nanoseconds the chain took in args[2] (low word) and args[3] (high
/// word).
const OPS: &str = r#"
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    if (op == 501u) return flynnel_wave_chain(block, count, payload, team_rank, team_size);
    if (op != 500u || block == (unsigned char*)0 || team_size != 1u) return 1u;
    volatile unsigned* args = (volatile unsigned*)payload;
    unsigned k = args[0];
    unsigned steps = args[1];
    if (count < k * 24u) return 1u;
    unsigned* x = (unsigned*)block;
    const unsigned* m = x + k;
    unsigned long long* lo = (unsigned long long*)(block + 8u * k);
    unsigned long long* hi = lo + k;
    unsigned long long t0 = 0ull;
    if (threadIdx.x == 0) t0 = gtimer();
    for (unsigned s = 0; s < steps; s++) {
        for (unsigned c = threadIdx.x; c < k; c += blockDim.x) {
            unsigned long long l = 0ull, h = 0ull;
            for (unsigned i = 0; i <= c; i++) {
                unsigned long long p = (unsigned long long)x[i] * m[c - i];
                l += p & 0xffffffffull;
                h += p >> 32;
            }
            lo[c] = l;
            hi[c] = h;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long carry = 0ull;
            for (unsigned c = 0; c < k; c++) {
                unsigned long long v = lo[c] + carry + (c > 0u ? hi[c - 1u] : 0ull);
                x[c] = (unsigned)v;
                carry = v >> 32;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        unsigned long long dt = gtimer() - t0;
        args[2] = (unsigned)dt;
        args[3] = (unsigned)(dt >> 32);
    }
    return 0u;
}
"#;

/// Device op 501 runs the same chain as a wave: segment `id` is step
/// `id`, run whole by the thread that takes it, over x, m and the column
/// sums laid out as in op 500 at the start of the wave's arena; it pushes
/// step `id + 1` until `args[1]` steps have run. Step 0 stamps the global
/// timer at the arena's byte 24k and the last step at 24k + 8.
const WAVE_OPS: &str = r#"
extern "C" __device__ unsigned flynnel_wave_chain(
    unsigned char* block, unsigned count, volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    volatile unsigned* args = (volatile unsigned*)payload;
    unsigned k = args[0];
    unsigned steps = args[1];
    flw_slice s;
    u32 bad = flw_slice_begin(&s, block, count, team_rank, team_size);
    if (bad != 0u) return bad;
    unsigned char* arena = s.base + flw_get(s.base, FLW_ARENA_OFF_OFF);
    unsigned* x = (unsigned*)arena;
    const unsigned* m = x + k;
    unsigned long long* lo = (unsigned long long*)(arena + 8u * k);
    unsigned long long* hi = lo + k;
    unsigned long long* stamps = (unsigned long long*)(arena + 24u * k);
    while (s.running) {
        for (u32 q = flw_first(&s); q < s.end; q += flw_stride(&s)) {
            u32 id = flw_id(&s, q);
            if (id == 0u) stamps[0] = gtimer();
            for (unsigned c = 0; c < k; c++) {
                unsigned long long l = 0ull, h = 0ull;
                for (unsigned i = 0; i <= c; i++) {
                    unsigned long long p = (unsigned long long)x[i] * m[c - i];
                    l += p & 0xffffffffull;
                    h += p >> 32;
                }
                lo[c] = l;
                hi[c] = h;
            }
            unsigned long long carry = 0ull;
            for (unsigned c = 0; c < k; c++) {
                unsigned long long v = lo[c] + carry + (c > 0u ? hi[c - 1u] : 0ull);
                x[c] = (unsigned)v;
                carry = v >> 32;
            }
            if (id + 1u < steps) flw_push(&s, id + 1u);
            else stamps[1] = gtimer();
        }
        flw_generation_end(&s);
    }
    return flw_slice_end(&s);
}
"#;

/// Host opcodes of the two device ops above.
const OP_CHAIN: u32 = layout::OP_USER_BASE + 400;
const OP_WAVE: u32 = layout::OP_USER_BASE + 401;
const PREFIX: usize = layout::RESIDENT_PARAMS_BYTES;
const WIDTHS: [usize; 8] = [4, 8, 16, 32, 64, 128, 256, 512];

/// The same chain on the calling thread.
fn cpu_chain(x: &mut [u32], m: &[u32], steps: u32, lo: &mut [u64], hi: &mut [u64]) {
    let k = x.len();
    for _ in 0..steps {
        for c in 0..k {
            let (mut l, mut h) = (0u64, 0u64);
            for i in 0..=c {
                let p = u64::from(x[i]) * u64::from(m[c - i]);
                l += p & 0xffff_ffff;
                h += p >> 32;
            }
            lo[c] = l;
            hi[c] = h;
        }
        let mut carry = 0u64;
        for c in 0..k {
            let v = lo[c] + carry + if c > 0 { hi[c - 1] } else { 0 };
            x[c] = v as u32;
            carry = v >> 32;
        }
    }
}

/// splitmix64, so every width starts from words with no structure.
fn words(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as u32
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let steps: u32 = args.next().map_or(1000, |s| s.parse().expect("a step count"));
    let repeats: usize = args.next().map_or(5, |s| s.parse().expect("a repeat count"));
    let mut peer = match GpuPeer::init(GpuPeerConfig {
        user_ops_cuda: Some(format!("{WAVE_OPS}{OPS}")),
        blocks_per_lane: 1,
        vram_block_bytes: 65_536,
        vram_blocks: 256,
        ..GpuPeerConfig::default()
    }) {
        Ok(peer) => peer,
        Err(e) => {
            println!("the GPU peer did not start on this host, nothing measured: {e}");
            return;
        }
    };
    println!("steps={steps} repeats={repeats} team={}", peer.team_size());
    println!(
        "K    cpu_ns/step  block_ns/step  s_block  host_ms/call  wave_ns/step  s_wave  wave_slices"
    );
    for k in WIDTHS {
        let x0 = words(k as u64, k);
        let mut m = words(1000 + k as u64, k);
        m[0] |= 1;

        let mut cpu_x = Vec::new();
        let mut cpu = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let mut x = x0.clone();
            let (mut lo, mut hi) = (vec![0u64; k], vec![0u64; k]);
            let t = Instant::now();
            cpu_chain(&mut x, &m, steps, &mut lo, &mut hi);
            cpu.push(t.elapsed().as_nanos() as f64 / f64::from(steps));
            cpu_x = x;
        }

        let mut span_bytes = vec![0u8; k * 24];
        for (i, w) in x0.iter().chain(m.iter()).enumerate() {
            span_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let span = peer.pin_bulk(&span_bytes).expect("pin the chain's span");
        let mut gpu = Vec::with_capacity(repeats);
        let mut host = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            peer.write_resident_bulk(&span, &span_bytes).expect("reset the chain's span");
            let mut call = [0u8; 16];
            call[..4].copy_from_slice(&(k as u32).to_le_bytes());
            call[4..8].copy_from_slice(&steps.to_le_bytes());
            let t = Instant::now();
            let ticket = peer.submit_user(OP_CHAIN, Some(&span), &call).expect("submit the chain");
            assert_eq!(
                peer.wait(ticket, Duration::from_secs(30)).expect("the chain retires"),
                STATUS_DONE
            );
            host.push(t.elapsed().as_secs_f64() * 1e3);
            let mut result = [0u8; PREFIX + 16];
            peer.read_result(ticket, &mut result).expect("read the chain's report");
            peer.reap(ticket).expect("reap");
            let lo = u32::from_le_bytes(result[PREFIX + 8..PREFIX + 12].try_into().expect("a word"));
            let hi = u32::from_le_bytes(result[PREFIX + 12..PREFIX + 16].try_into().expect("a word"));
            gpu.push((u64::from(lo) | u64::from(hi) << 32) as f64 / f64::from(steps));
        }
        let mut back = vec![0u8; k * 4];
        peer.fetch_bulk(&span, &mut back).expect("read the chain's value back");
        assert_eq!(words_of(&back), cpu_x, "K={k}: the device's chain must end on the CPU's value");
        peer.unpin(span).expect("unpin the chain's span");

        let mut wave_ns = Vec::with_capacity(repeats);
        let mut slices = 0u64;
        for _ in 0..repeats {
            let wave = peer
                .create_wave(&WaveSpec {
                    roots: vec![0],
                    id_capacity: steps + 64,
                    arena_bytes: (24 * k + 16) as u32,
                    frontier: Frontier::Global,
                    resume: Resume::Device,
                    slice_budget: SliceBudget::Detected,
                    barrier_deadline: Duration::from_millis(50),
                    done_deadline: Some(Duration::from_millis(500)),
                    longest_generation_seed: Duration::ZERO,
                    rob: None,
                })
                .expect("create the chain's wave");
            let arena = wave.layout().arena_off as usize;
            peer.write_resident_bulk_at(wave.handle(), arena, &span_bytes[..k * 8])
                .expect("write x and m into the wave's arena");
            let mut call = [0u8; 8];
            call[..4].copy_from_slice(&(k as u32).to_le_bytes());
            call[4..8].copy_from_slice(&steps.to_le_bytes());
            let ticket = peer.submit_wave(&wave, OP_WAVE, &call).expect("submit the wave");
            assert_eq!(
                peer.wait_status(ticket, Duration::from_secs(600)).expect("the wave retires"),
                STATUS_DONE,
                "K={k}: {:?}",
                peer.wave_stats(&wave)
            );
            peer.reap(ticket).expect("reap");
            let stats = peer.wave_stats(&wave).expect("read the wave");
            slices = slices.max(u64::from(stats.slices));
            let mut back = vec![0u8; k * 4];
            peer.fetch_bulk_at(wave.handle(), arena, &mut back).expect("read the wave's value");
            assert_eq!(words_of(&back), cpu_x, "K={k}: the wave's chain must end on the CPU's value");
            let mut stamps = [0u8; 16];
            peer.fetch_bulk_at(wave.handle(), arena + 24 * k, &mut stamps).expect("read the stamps");
            let t0 = u64::from_le_bytes(stamps[..8].try_into().expect("eight bytes"));
            let t1 = u64::from_le_bytes(stamps[8..].try_into().expect("eight bytes"));
            wave_ns.push(t1.saturating_sub(t0) as f64 / f64::from(steps));
            peer.release_wave(wave).expect("release the wave");
        }

        let (c, g, h, w) = (median(cpu), median(gpu), median(host), median(wave_ns));
        println!(
            "{k:<3}  {c:>11.1}  {g:>13.1}  {:>7.2}  {h:>12.3}  {w:>12.1}  {:>6.2}  {slices:>11}",
            g / c,
            w / c
        );
    }
}
