//! What a launch costs on each GPU wgpu opens here: the submit and cold hop
//! the backend measured, the mode it set, then a stream of launches that do
//! not wait in each mode, timed at the caller and to the last launch's end,
//! with the words they leave checked against the same work on the CPU, one
//! launch that waits, with the device's own time for its pass, and placement
//! measured by racing the device against the CPU.
//!
//! A row per adapter opened, in order. An adapter that does not open writes
//! why and the run goes on.
//!
//! ```sh
//! cargo run --release --example wgpu_launch -- 2000
//! ```

use std::sync::Arc;
use std::time::{Duration, Instant};

use flynnel::backend::accel_op::unregister_accel_op;
use flynnel::backend::registry::unregister_backend;
use flynnel::backend::wgpu::{Binding, Launch, LaunchSize, SubmitMode, WgpuBackend, adapters};
use flynnel::backend::{BackendRef, DispatchBackend, KernelArg};
use flynnel::{JobPlan, Placement, bind_accel_kernel, dispatch_accel, register_accel_op, register_backend};

const WORDS: u32 = 256;
const ROUNDS: u32 = 8;

const KERNEL: &str = r#"
struct Args { rounds: u32 }
var<immediate> args: Args;
@group(0) @binding(0) var<storage, read_write> words: array<u32>;

@compute @workgroup_size(64)
fn hash(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&words)) { return; }
    var x = words[id.x];
    for (var r = 0u; r < args.rounds; r = r + 1u) {
        x = x * 1664525u + 1013904223u;
        x = x ^ (x >> 16u);
    }
    words[id.x] = x;
}
"#;

fn hash_on_cpu(word: u32, rounds: u32) -> u32 {
    let mut x = word;
    for _round in 0..rounds {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        x ^= x >> 16;
    }
    x
}

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

fn seed() -> Vec<u32> {
    (0..WORDS).map(|i| i.wrapping_mul(2_654_435_761)).collect()
}

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn stream(backend: &WgpuBackend, kernel: flynnel::backend::KernelHandle, mode: SubmitMode, launches: u32) -> bool {
    backend.set_submit_mode(mode);
    let buffer = backend.alloc(u64::from(WORDS) * 4).expect("alloc");
    backend.write(&buffer, 0, &bytes_of(&seed())).expect("write");
    let mut calls = Vec::with_capacity(launches as usize);
    let started = Instant::now();
    for _launch in 0..launches {
        let call = Instant::now();
        backend
            .dispatch_kernel(kernel, WORDS, &[KernelArg::Buffer(&buffer), KernelArg::U32(ROUNDS)])
            .expect("a launch that does not wait");
        calls.push(call.elapsed());
    }
    let handed = started.elapsed();
    let mut out = vec![0u8; WORDS as usize * 4];
    backend.read(&buffer, 0, &mut out).expect("read");
    let total = started.elapsed();
    let words: Vec<u32> = out.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
    let expected: Vec<u32> = seed().iter().map(|&word| hash_on_cpu(word, ROUNDS * launches)).collect();
    let matches = words == expected;
    println!(
        "STREAM mode={} launches={launches} call_median_us={:.2} handed_ms={:.2} total_ms={:.2} us_per_launch={:.2} cpu_bits={matches}",
        match mode {
            SubmitMode::Inline => "inline",
            SubmitMode::Thread => "thread",
        },
        median(&mut calls).as_secs_f64() * 1e6,
        handed.as_secs_f64() * 1e3,
        total.as_secs_f64() * 1e3,
        total.as_secs_f64() * 1e6 / f64::from(launches),
    );
    matches
}

fn waited(backend: &WgpuBackend, kernel: flynnel::backend::KernelHandle) {
    let buffer = backend.alloc(u64::from(WORDS) * 4).expect("alloc");
    let rounds = ROUNDS.to_le_bytes();
    let bindings = [("words", Binding::Buffer(&buffer))];
    let launch = Launch {
        bindings: &bindings,
        size: LaunchSize::Invocations([u64::from(WORDS), 1, 1]),
        immediates: &rounds,
        timed: true,
    };
    let mut calls = Vec::with_capacity(64);
    let mut device_ns = None;
    for _launch in 0..64 {
        let call = Instant::now();
        let report = backend.launch_sync(kernel, &launch).expect("a launch that waits");
        calls.push(call.elapsed());
        device_ns = report.device_ns;
    }
    let device = match device_ns {
        Some(ns) => format!("{ns:.0}"),
        None => "-".to_string(),
    };
    println!(
        "WAITED launches=64 call_median_us={:.2} last_device_ns={device}",
        median(&mut calls).as_secs_f64() * 1e6
    );
}

/// The CPU side of [`route`]: the kernel's hash over host words given as
/// `[U64 address, U32 words, U32 rounds]`.
fn hash_host_words(_count: u32, args: &[KernelArg<'_>]) {
    let [KernelArg::U64(address), KernelArg::U32(words), KernelArg::U32(rounds)] = *args else {
        panic!("the CPU side's arguments: {args:?}");
    };
    // SAFETY: `route` passes a live Vec it does not touch while
    // dispatch_accel, which blocks on this call, runs.
    let host = unsafe { std::slice::from_raw_parts_mut(address as *mut u32, words as usize) };
    for word in host.iter_mut() {
        *word = hash_on_cpu(*word, rounds);
    }
}

/// Placement measured against the CPU: one op with this device's kernel
/// bound, dispatched from one line, and the words of whichever side ran
/// checked after every call. Returns whether they all matched.
fn route(backend: &Arc<WgpuBackend>) -> bool {
    const CALLS: u32 = 24;
    const ROUTE_WORDS: u32 = 1 << 16;
    const ROUTE_ROUNDS: u32 = 16;
    let registered: BackendRef = backend.clone();
    register_backend(registered.clone());
    let id = backend.id();
    let op = register_accel_op("flynnel.example.wgpu.hash", 4, hash_host_words);
    bind_accel_kernel(op, id, "hash", KERNEL.as_bytes()).expect("the kernel binds");
    let seeds: Vec<u32> = (0..ROUTE_WORDS).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let expected: Vec<u32> = seeds.iter().map(|&word| hash_on_cpu(word, ROUTE_ROUNDS)).collect();
    let plan = JobPlan::bare(0, ROUTE_WORDS).with_backend(id);
    let (mut raced, mut device_only, mut cpu_only, mut fell_back) = (0u32, 0u32, 0u32, 0u32);
    let (mut device_ns, mut cpu_ns) = (Vec::new(), Vec::new());
    let mut matched = true;
    for _call in 0..CALLS {
        let mut host = seeds.clone();
        let device = backend.alloc(u64::from(ROUTE_WORDS) * 4).expect("alloc");
        backend.write(&device, 0, &bytes_of(&seeds)).expect("write");
        let report = dispatch_accel(
            &plan,
            op,
            ROUTE_WORDS,
            &[KernelArg::U64(host.as_mut_ptr() as u64), KernelArg::U32(ROUTE_WORDS), KernelArg::U32(ROUTE_ROUNDS)],
            &[KernelArg::Buffer(&device), KernelArg::U32(ROUTE_ROUNDS)],
        );
        match report.placement {
            Placement::Race => raced += 1,
            Placement::Backend => device_only += 1,
            Placement::Cpu => cpu_only += 1,
        }
        fell_back += u32::from(report.fell_back);
        if let Some(ns) = report.cpu_ns {
            cpu_ns.push(Duration::from_nanos(ns));
            matched &= host == expected;
        }
        if let Some(ns) = report.backend_ns {
            device_ns.push(Duration::from_nanos(ns));
            let mut out = vec![0u8; ROUTE_WORDS as usize * 4];
            backend.read(&device, 0, &mut out).expect("read");
            let words: Vec<u32> = out.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
            matched &= words == expected;
        }
    }
    let median_us = |samples: &mut Vec<Duration>| {
        if samples.is_empty() { "-".to_string() } else { format!("{:.1}", median(samples).as_secs_f64() * 1e6) }
    };
    println!(
        "ROUTE calls={CALLS} words={ROUTE_WORDS} raced={raced} device={device_only} cpu={cpu_only} fell_back={fell_back} device_median_us={} cpu_median_us={} cpu_bits={matched}",
        median_us(&mut device_ns),
        median_us(&mut cpu_ns),
    );
    assert!(unregister_accel_op(op), "the op was registered");
    assert!(unregister_backend(&registered), "the backend was registered");
    matched && fell_back == 0
}

fn main() {
    let launches = match std::env::args().nth(1) {
        Some(text) => match text.parse::<u32>() {
            Ok(launches) => launches,
            Err(error) => {
                eprintln!("the launch count is not a number: {text:?} ({error})");
                std::process::exit(2);
            }
        },
        None => 2000,
    };
    let list = adapters().expect("the adapter list");
    println!("ADAPTERS {}", list.len());
    let mut failures = 0u32;
    for (position, adapter) in list.iter().enumerate() {
        let info = adapter.get_info();
        println!("ADAPTER position={position} name={:?} api={:?} type={:?}", info.name, info.backend, info.device_type);
        let backend = match WgpuBackend::open(position as u32) {
            Ok(backend) => Arc::new(backend),
            Err(error) => {
                println!("NOT_OPENED {error}");
                continue;
            }
        };
        let caps = backend.capabilities();
        println!(
            "OPENED submit_ns={} hop_ns={:?} chose={:?} launch_latency_ns={} h2d_mb_s={}",
            backend.measured_submit_ns(),
            backend.measured_hop_ns(),
            backend.submit_mode(),
            caps.launch_latency_ns,
            caps.h2d_bw_bytes_per_sec / 1_000_000,
        );
        let kernel = backend.register_kernel("hash", KERNEL.as_bytes()).expect("the kernel compiles");
        for mode in [SubmitMode::Inline, SubmitMode::Thread, SubmitMode::Inline, SubmitMode::Thread] {
            if !stream(&backend, kernel, mode, launches) {
                failures += 1;
            }
        }
        waited(&backend, kernel);
        if !route(&backend) {
            failures += 1;
        }
    }
    println!("WGPU_LAUNCH_DONE failures={failures}");
    if failures > 0 {
        std::process::exit(1);
    }
}
