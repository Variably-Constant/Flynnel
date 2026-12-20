//! Shipping a sparse f32 block to the device as (index, value) pairs and
//! scattering it there, against shipping the whole block, by density, for
//! blocks of 64 KiB, 1 MiB and 16 MiB.
//!
//! - `full`: the dense block, host to device (`write_resident_bulk`).
//! - `pairs_1`, `pairs_16`: the pairs, sorted by index, host to a staging
//!   span, then one op that zeroes the destination and scatters the pairs,
//!   on a lane of one block and on a lane of 16. Each block owns a
//!   contiguous slice of the destination and finds its pairs by binary
//!   search, so no block waits for another.
//! - `slot_1`, `slot_16`: the same op reading the pairs from the doorbell
//!   slot's payload, at densities whose pairs fit in one slot.
//! - `encode`: the host scan that builds the pairs from the dense block.
//! - `full_again`: the full arm run a second time each round, reported
//!   over the first, the run's own noise.
//!
//! The destination is filled with 0xFF bytes before every arm, read back
//! after it and compared with the dense block. Arms rotate their order
//! every round; times are host wall time, medians over the rounds, and
//! `best/full` is the fastest pairs arm over the full block.
//!
//! Run with:
//!   cargo run --release --features gpu-peer --example gpu_peer_sparse_ship -- [rounds]
//!
//! Default 15 rounds. Requires an NVIDIA GPU and driver at runtime, and
//! NVRTC for the user ops; the example exits with a message when the peer
//! cannot start.

use std::time::{Duration, Instant};

use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, ResidentHandle, STATUS_DONE, layout};

/// Op 710 reads `args[1]` pairs from the device address in args[2..4]; op
/// 711 reads them from the payload after a four-word header. Both zero
/// `args[0]` floats of the handle's span and write the pairs into it.
const OPS: &str = r#"
__shared__ unsigned scatter_range[2];

// The first pair whose index is at least v.
__device__ unsigned scatter_lower_bound(const volatile unsigned* pairs, unsigned count, unsigned v)
{
    unsigned lo = 0u, hi = count;
    while (lo < hi) {
        unsigned mid = lo + (hi - lo) / 2u;
        if (pairs[2u * mid] < v) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

// Rank r owns elements [r * n / T, (r + 1) * n / T): it zeroes them, then
// writes the pairs that fall there.
__device__ unsigned scatter_pairs(float* dst, unsigned bytes, unsigned n, unsigned count,
                                  const volatile unsigned* pairs, unsigned team_rank, unsigned team_size)
{
    if (dst == (float*)0 || bytes < 4u * n) return 1u;
    unsigned lo = (unsigned)((unsigned long long)team_rank * n / team_size);
    unsigned hi = (unsigned)((unsigned long long)(team_rank + 1u) * n / team_size);
    for (unsigned i = lo + threadIdx.x; i < hi; i += blockDim.x) dst[i] = 0.0f;
    if (threadIdx.x == 0) {
        scatter_range[0] = scatter_lower_bound(pairs, count, lo);
        scatter_range[1] = scatter_lower_bound(pairs, count, hi);
    }
    __syncthreads();
    unsigned first = scatter_range[0];
    unsigned last = scatter_range[1];
    for (unsigned k = first + threadIdx.x; k < last; k += blockDim.x) {
        dst[pairs[2u * k]] = __uint_as_float(pairs[2u * k + 1u]);
    }
    __threadfence();
    __syncthreads();
    return 0u;
}

__shared__ unsigned scatter_args[4];

extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    volatile unsigned* args = (volatile unsigned*)payload;
    // The payload is host memory: thread 0 reads the four argument words
    // once for the block, and the block reads them from shared memory.
    if (threadIdx.x == 0) {
        scatter_args[0] = args[0];
        scatter_args[1] = args[1];
        scatter_args[2] = args[2];
        scatter_args[3] = args[3];
    }
    __syncthreads();
    unsigned n = scatter_args[0];
    unsigned pairs = scatter_args[1];
    if (op == 710u) {
        const volatile unsigned* staged = (const volatile unsigned*)
            ((unsigned long long)scatter_args[2] | ((unsigned long long)scatter_args[3] << 32));
        return scatter_pairs((float*)block, count, n, pairs, staged, team_rank, team_size);
    }
    if (op == 711u) return scatter_pairs((float*)block, count, n, pairs, args + 4, team_rank, team_size);
    return 1u;
}
"#;

/// Host opcodes of the two device ops above.
const OP_SCATTER_STAGED: u32 = layout::OP_USER_BASE + 610;
const OP_SCATTER_SLOT: u32 = layout::OP_USER_BASE + 611;
const NARROW_LANE: u32 = 0;
const WIDE_LANE: u32 = 1;
const BLOCK_KIB: [usize; 3] = [64, 1024, 16384];
const DENSITIES: [f64; 11] = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5];

/// splitmix64, so positions and values have no structure.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A dense block of `n` floats with `nonzeros` of them at distinct random
/// positions, each in [1, 2).
fn dense_block(n: usize, nonzeros: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut positions: Vec<u32> = (0..n as u32).collect();
    for k in 0..nonzeros {
        let r = k + (splitmix(&mut s) % (n - k) as u64) as usize;
        positions.swap(k, r);
    }
    let mut dense = vec![0f32; n];
    for &i in &positions[..nonzeros] {
        dense[i as usize] = 1.0 + (splitmix(&mut s) >> 40) as f32 / (1u32 << 24) as f32;
    }
    dense
}

/// The nonzeros of `dense` as little-endian (index, value bits) pairs in
/// index order.
fn encode(dense: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, v) in dense.iter().enumerate() {
        if *v != 0.0 {
            out.extend_from_slice(&(i as u32).to_le_bytes());
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    out
}

fn words(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn scatter(peer: &mut GpuPeer, dest: &ResidentHandle, op: u32, call: &[u8], lane: u32) {
    let ticket = peer.submit_user_on_lane(op, Some(dest), call, lane).expect("submit the scatter");
    assert_eq!(peer.wait(ticket, Duration::from_secs(10)).expect("the scatter retires"), STATUS_DONE);
    peer.reap(ticket).expect("reap the scatter");
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Full,
    FullAgain,
    PairsNarrow,
    PairsWide,
    SlotNarrow,
    SlotWide,
    Encode,
}

const ARMS: [Arm; 7] =
    [Arm::Full, Arm::FullAgain, Arm::PairsNarrow, Arm::PairsWide, Arm::SlotNarrow, Arm::SlotWide, Arm::Encode];

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn main() {
    let rounds: usize = std::env::args().nth(1).map_or(15, |s| s.parse().expect("a round count"));
    let mut peer = match GpuPeer::init(GpuPeerConfig {
        lanes: 2,
        lane_teams: vec![1, 16],
        slot_bytes: 65_536,
        slots_per_lane: 16,
        idle_exit_ns: 200_000_000,
        user_ops_cuda: Some(OPS.to_string()),
        vram_block_bytes: 1 << 20,
        vram_blocks: 64,
        ..GpuPeerConfig::default()
    }) {
        Ok(peer) => peer,
        Err(e) => {
            println!("the GPU peer did not start on this host, nothing measured: {e}");
            return;
        }
    };
    let payload_max = peer.geometry().payload_max();
    println!(
        "rounds={rounds} teams={:?} {:?} payload_max={payload_max} pool_compressed={}; medians, us",
        peer.lane_team_size(NARROW_LANE),
        peer.lane_team_size(WIDE_LANE),
        peer.pool_compressed()
    );
    println!(
        "block   density  nonzeros     full  pairs_1 pairs_16   slot_1  slot_16    encode  best/full  again/full"
    );
    for kib in BLOCK_KIB {
        let n = kib * 256;
        let dest = peer.pin_bulk_on_lane(&vec![0u8; 4 * n], WIDE_LANE).expect("pin the destination");
        let staging = peer.pin_bulk_on_lane(&vec![0u8; 4 * n], WIDE_LANE).expect("pin the staging span");
        let (staging_addr, _) = peer.resident_ptr(&staging).expect("the staging span's address");
        let poison = vec![0xFFu8; 4 * n];
        for (d, density) in DENSITIES.iter().enumerate() {
            let nonzeros = ((density * n as f64).round() as usize).max(1);
            let dense = dense_block(n, nonzeros, 0xe6_0000 + d as u64);
            let dense_bytes: Vec<u8> = dense.iter().flat_map(|x| x.to_le_bytes()).collect();
            let pairs = encode(&dense);
            assert_eq!(pairs.len(), 8 * nonzeros, "every nonzero becomes one pair");
            let slot_call = (8 + 16 + pairs.len() <= payload_max).then(|| {
                let mut c = words(&[n as u32, nonzeros as u32, 0, 0]);
                c.extend_from_slice(&pairs);
                c
            });
            let staged_call = words(&[n as u32, nonzeros as u32, staging_addr as u32, (staging_addr >> 32) as u32]);
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); ARMS.len()];
            for round in 0..rounds {
                for step in 0..ARMS.len() {
                    let a = (step + round) % ARMS.len();
                    let arm = ARMS[a];
                    if arm == Arm::Encode {
                        let t = Instant::now();
                        let p = encode(&dense);
                        times[a].push(t.elapsed().as_nanos() as f64);
                        assert_eq!(p, pairs, "the encode is deterministic");
                        continue;
                    }
                    if matches!(arm, Arm::SlotNarrow | Arm::SlotWide) && slot_call.is_none() {
                        continue;
                    }
                    peer.write_resident_bulk(&dest, &poison).expect("poison the destination");
                    let t = Instant::now();
                    match arm {
                        Arm::Full | Arm::FullAgain => {
                            peer.write_resident_bulk(&dest, &dense_bytes).expect("ship the dense block");
                        }
                        Arm::PairsNarrow | Arm::PairsWide => {
                            let lane = if arm == Arm::PairsNarrow { NARROW_LANE } else { WIDE_LANE };
                            peer.write_resident_bulk(&staging, &pairs).expect("ship the pairs");
                            scatter(&mut peer, &dest, OP_SCATTER_STAGED, &staged_call, lane);
                        }
                        Arm::SlotNarrow | Arm::SlotWide => {
                            let lane = if arm == Arm::SlotNarrow { NARROW_LANE } else { WIDE_LANE };
                            let call = slot_call.as_deref().expect("fits a slot");
                            scatter(&mut peer, &dest, OP_SCATTER_SLOT, call, lane);
                        }
                        Arm::Encode => unreachable!("handled above"),
                    }
                    times[a].push(t.elapsed().as_nanos() as f64);
                    let mut back = vec![0u8; 4 * n];
                    peer.fetch_bulk(&dest, &mut back).expect("read the destination back");
                    assert!(back == dense_bytes, "{kib} KiB at {density}: the destination must equal the dense block");
                }
            }
            let us = |a: usize| if times[a].is_empty() { f64::NAN } else { median(&times[a]) / 1e3 };
            let (full, again) = (us(0), us(1));
            let (pairs_1, pairs_16, slot_1, slot_16, encode_us) = (us(2), us(3), us(4), us(5), us(6));
            let best = [pairs_1, pairs_16, slot_1, slot_16].into_iter().filter(|v| !v.is_nan()).fold(f64::INFINITY, f64::min);
            println!(
                "{:<7} {density:<8} {nonzeros:>8} {full:>8.1} {pairs_1:>8.1} {pairs_16:>8.1} {slot_1:>8.1} {slot_16:>8.1} {encode_us:>9.1} {:>10.3} {:>11.3}",
                format!("{kib}K"),
                best / full,
                again / full
            );
        }
        peer.unpin(staging).expect("unpin the staging span");
        peer.unpin(dest).expect("unpin the destination");
    }
}
