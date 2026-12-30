//! What a GPU peer's doorbell costs a caller: a NOP, a built-in op on its
//! own payload and a user op on a pinned span, each submitted, waited on
//! and reaped before the next; 32 NOPs submitted before the first is waited
//! on; a write to a resident block; and a pin and unpin of one. `add1_f32_cpu`
//! beside them runs on the host alone, so it is the cell a change to the peer
//! does not affect. The NOP and the user op then run again through a peer whose
//! user op came as relocatable PTX, linked with the poller by the driver.
//!
//! Each cell runs quiet and beside threads spinning on every logical
//! processor. Built from two trees, the same cells compare two builds:
//! run the base build, the tip build and the base again from a second
//! file as the copy, one process a run, and read each cell's tip against
//! the base beside the copy's. Requires a CUDA device and NVRTC, and
//! times nothing without them.
//!
//!   cargo bench --bench gpu_peer_doorbell

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

use flynnel::gpu_peer::hybrid::add1_f32_cpu;
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, OP_ADD1_F32, OP_NOP, STATUS_DONE, Ticket, layout};

/// Op 400 writes its count into the first byte of its block.
const OPS: &str = r#"
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    if (block == (unsigned char*)0 || op != 400u) return 1u;
    if (team_rank == 0u && threadIdx.x == 0) block[0] = (unsigned char)count;
    return 0u;
}
"#;

const OP_TOUCH: u32 = layout::OP_USER_BASE + 300;

/// NOPs in flight at once in the window cell.
const WINDOW: usize = 32;

/// f32 values in the built-in op's payload.
const VALUES: usize = 64;

/// Threads spinning until dropped.
struct Spinners {
    stop: Arc<AtomicBool>,
    threads: Vec<std::thread::JoinHandle<u64>>,
}

impl Spinners {
    fn start(count: usize) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let threads = (0..count)
            .map(|_| {
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    let mut spins = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        spins = black_box(spins.wrapping_add(1));
                    }
                    spins
                })
            })
            .collect();
        Self { stop, threads }
    }
}

impl Drop for Spinners {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for thread in self.threads.drain(..) {
            if let Err(panicked) = thread.join() {
                panic!("a spinner panicked: {panicked:?}");
            }
        }
    }
}

fn finish(peer: &mut GpuPeer, t: Ticket) {
    assert_eq!(peer.wait(t, Duration::from_secs(10)).expect("the op retires"), STATUS_DONE);
    peer.reap(t).expect("reap");
}

fn bench_all(c: &mut Criterion) {
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .expect("logical processor count");
    eprintln!("gpu_peer_doorbell logical_processors={logical}");

    let mut peer = match GpuPeer::init(GpuPeerConfig {
        user_ops_cuda: Some(OPS.to_string()),
        ..GpuPeerConfig::default()
    }) {
        Ok(peer) => peer,
        Err(e) => {
            eprintln!("gpu_peer_doorbell: no GPU peer on this host ({e}); nothing timed");
            return;
        }
    };
    let span = peer.pin_bulk(&[0u8; 4096]).expect("pin a span for the user op");
    let mut payload = vec![0u8; VALUES * 4];
    for (i, v) in payload.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *v = (i as f32).to_le_bytes();
    }
    let mut host = payload.clone();
    let resident = peer.pin(&payload).expect("pin a block to write");

    for (label, spinners) in [("quiet", 0), ("all", logical)] {
        let load = Spinners::start(spinners);
        let mut group = c.benchmark_group(format!("doorbell_{label}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("nop_round_trip", |b| {
            b.iter(|| {
                let t = peer.submit(OP_NOP, &[]).expect("submit");
                finish(&mut peer, t);
            })
        });
        group.bench_function("add1_round_trip", |b| {
            b.iter(|| {
                let t = peer.submit(OP_ADD1_F32, black_box(&payload)).expect("submit");
                finish(&mut peer, t);
            })
        });
        group.bench_function("user_op_round_trip", |b| {
            b.iter(|| {
                let t = peer.submit_user(OP_TOUCH, Some(&span), &[0u8; 8]).expect("submit");
                finish(&mut peer, t);
            })
        });
        group.bench_function("nop_window_32", |b| {
            b.iter(|| {
                let mut tickets = [None; WINDOW];
                for slot in &mut tickets {
                    *slot = Some(peer.submit(OP_NOP, &[]).expect("submit"));
                }
                for t in tickets.into_iter().flatten() {
                    finish(&mut peer, t);
                }
            })
        });
        group.bench_function("write_resident_round_trip", |b| {
            b.iter(|| peer.write_resident(&resident, black_box(&payload)).expect("write"))
        });
        group.bench_function("pin_unpin_round_trip", |b| {
            b.iter(|| {
                let handle = peer.pin(black_box(&payload)).expect("pin");
                peer.unpin(handle).expect("unpin");
            })
        });
        group.bench_function("add1_f32_cpu", |b| {
            b.iter(|| add1_f32_cpu(black_box(&mut host)))
        });
        group.finish();
        drop(load);
    }
    peer.unpin(resident).expect("unpin the written block");
    peer.unpin(span).expect("unpin the span");
    drop(peer);

    let opts = cudarc::nvrtc::CompileOptions {
        options: vec!["-rdc=true".to_string()],
        arch: Some("compute_75"),
        ..Default::default()
    };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(OPS, opts)
        .expect("NVRTC builds the user op as relocatable PTX")
        .to_src();
    let mut linked = match GpuPeer::init(GpuPeerConfig {
        user_ops_ptx: vec![ptx],
        ..GpuPeerConfig::default()
    }) {
        Ok(peer) => peer,
        Err(e) => {
            eprintln!("gpu_peer_doorbell: the linked peer did not start ({e}); its cells are not timed");
            return;
        }
    };
    let span = linked.pin_bulk(&[0u8; 4096]).expect("pin a span for the linked peer's user op");
    for (label, spinners) in [("quiet", 0), ("all", logical)] {
        let load = Spinners::start(spinners);
        let mut group = c.benchmark_group(format!("doorbell_linked_{label}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("nop_round_trip", |b| {
            b.iter(|| {
                let t = linked.submit(OP_NOP, &[]).expect("submit");
                finish(&mut linked, t);
            })
        });
        group.bench_function("user_op_round_trip", |b| {
            b.iter(|| {
                let t = linked.submit_user(OP_TOUCH, Some(&span), &[0u8; 8]).expect("submit");
                finish(&mut linked, t);
            })
        });
        group.finish();
        drop(load);
    }
    linked.unpin(span).expect("unpin the span");
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
