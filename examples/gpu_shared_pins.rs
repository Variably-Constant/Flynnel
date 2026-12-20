//! What shared pins save a pipeline that ships its operands again every
//! iteration: a conjugate-gradient-shaped loop that pins, per iteration,
//! the unchanged 2048 x 2048 f64 matrix A, the unchanged right-hand side
//! b, and four fresh 2048-element vectors, holding every handle to the
//! end as a dispatcher that materializes each tensor it touches does.
//!
//! Two arms in one process, alternating: `plain` pins everything with
//! `pin_bulk`; `shared` pins A and b with `pin_bulk_shared` and the fresh
//! vectors with `pin_bulk`. Each round reports the pinning loop's wall
//! time and the pool bytes the arm holds at the end, then reads every
//! handle back and fails the run if any holds other than what was pinned
//! into it. Requires a CUDA device.
//!
//! ```sh
//! cargo run --release --example gpu_shared_pins -- 4 40
//! ```

use std::time::Instant;

use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, ResidentHandle};

const N: usize = 2048;

fn arg(n: usize, default: usize) -> usize {
    match std::env::args().nth(n) {
        None => default,
        Some(text) => match text.parse() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("argument {n} is not a count: {text:?} ({e})");
                std::process::exit(2);
            }
        },
    }
}

fn bytes_of(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A vector whose every element depends on `seed`, so no two seeds share
/// bytes.
fn vector(seed: u64) -> Vec<u8> {
    bytes_of(&(0..N).map(|i| (seed as f64) * 1e-3 + (i as f64).sqrt()).collect::<Vec<_>>())
}

struct Round {
    wall_ms: f64,
    held_bytes: u64,
    failures: u32,
}

/// The pool's block size, set in `main`'s config.
const BLOCK_BYTES: u32 = 1 << 20;

fn run(peer: &mut GpuPeer, shared: bool, iterations: usize, a: &[u8], b: &[u8], round: usize) -> Round {
    let (free_before, _) = peer.pool_stats();
    let block_bytes = u64::from(BLOCK_BYTES);
    let mut held: Vec<(ResidentHandle, Vec<u8>)> = Vec::new();
    let t0 = Instant::now();
    for it in 0..iterations {
        let pin_operand = |peer: &mut GpuPeer, data: &[u8]| {
            if shared { peer.pin_bulk_shared(data) } else { peer.pin_bulk(data) }
        };
        let ha = match pin_operand(peer, a) {
            Ok(h) => h,
            Err(e) => panic!("pin A at iteration {it}: {e:?}"),
        };
        let hb = match pin_operand(peer, b) {
            Ok(h) => h,
            Err(e) => panic!("pin b at iteration {it}: {e:?}"),
        };
        held.push((ha, a.to_vec()));
        held.push((hb, b.to_vec()));
        for k in 0..4u64 {
            let fresh = vector(((round * iterations + it) as u64) << 2 | k);
            match peer.pin_bulk(&fresh) {
                Ok(h) => held.push((h, fresh)),
                Err(e) => panic!("pin a fresh vector at iteration {it}: {e:?}"),
            }
        }
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (free_after, _) = peer.pool_stats();
    let held_bytes = (free_before - free_after) as u64 * block_bytes;
    let mut failures = 0;
    let mut back = Vec::new();
    for (handle, want) in &held {
        back.resize(want.len(), 0);
        if let Err(e) = peer.fetch_bulk(handle, &mut back) {
            eprintln!("FAIL fetch: {e:?}");
            failures += 1;
        } else if back != *want {
            eprintln!("FAIL a handle holds other bytes than were pinned into it");
            failures += 1;
        }
    }
    for (handle, _) in held {
        if let Err(e) = peer.unpin(handle) {
            eprintln!("FAIL unpin: {e:?}");
            failures += 1;
        }
    }
    if peer.pool_stats().0 != free_before {
        eprintln!("FAIL the pool did not get every block back");
        failures += 1;
    }
    Round { wall_ms, held_bytes, failures }
}

fn main() {
    let rounds = arg(1, 4);
    let iterations = arg(2, 40);
    let a = bytes_of(&(0..N * N).map(|i| 1.0 / (1.0 + (i % 977) as f64)).collect::<Vec<_>>());
    let b = vector(u64::MAX);
    // Room for the plain arm's every copy of A at 1 MiB blocks, plus slack.
    let per_iteration_blocks = (a.len() >> 20) + 5;
    let config = GpuPeerConfig {
        vram_block_bytes: BLOCK_BYTES,
        vram_blocks: (per_iteration_blocks * iterations + 16) as u32,
        ..GpuPeerConfig::default()
    };
    let mut peer = match GpuPeer::init(config) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("no peer: {e:?}");
            std::process::exit(2);
        }
    };
    let plain_bytes = iterations as u64 * (a.len() + b.len() + 4 * N * 8) as u64;
    let shared_bytes = (a.len() + b.len()) as u64 + iterations as u64 * (4 * N * 8) as u64;
    println!(
        "HOST iterations={iterations} rounds={rounds} a_bytes={} b_bytes={} fresh_bytes_per_iteration={} shipped_plain={plain_bytes} shipped_shared={shared_bytes}",
        a.len(),
        b.len(),
        4 * N * 8
    );
    let mut failures = 0;
    let (mut plain_ms, mut shared_ms) = (Vec::new(), Vec::new());
    for round in 0..rounds {
        let order = if round % 2 == 0 { [false, true] } else { [true, false] };
        for shared in order {
            let r = run(&mut peer, shared, iterations, &a, &b, round);
            println!(
                "ROW round={round} arm={} wall_ms={:.3} held_bytes={}",
                if shared { "shared" } else { "plain" },
                r.wall_ms,
                r.held_bytes
            );
            failures += r.failures;
            if shared { shared_ms.push(r.wall_ms) } else { plain_ms.push(r.wall_ms) }
        }
    }
    plain_ms.sort_by(f64::total_cmp);
    shared_ms.sort_by(f64::total_cmp);
    if let (Some(p), Some(s)) = (plain_ms.get(plain_ms.len() / 2), shared_ms.get(shared_ms.len() / 2)) {
        println!(
            "MEDIAN plain_ms={p:.3} shared_ms={s:.3} shared_over_plain={:.3} traffic_saved={:.4}",
            s / p,
            1.0 - shared_bytes as f64 / plain_bytes as f64
        );
    }
    println!("GPU_SHARED_PINS_DONE failures={failures}");
    if failures > 0 {
        std::process::exit(1);
    }
}
