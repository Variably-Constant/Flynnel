//! A program site prices whole runs: every step of a run lands on the
//! run's placement, and finishing records the run's totals once.
//! Requires a CUDA device.
//!
//! A test binary of its own with one test, because it points the
//! calibration directory at a fresh one before anything reads it: a run
//! stores its site's placement, and a later run would otherwise seed from
//! it and never race.
#![cfg(feature = "gpu-peer")]

use flynnel::Placement;
use flynnel::gpu_peer::hybrid::{ADD1_F32_RESIDENT, MirrorBuf, ProgramSite, add1_f32_cpu};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig};

mod common;

const STEPS: usize = 3;
const N: usize = 4096;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

#[test]
fn a_program_run_steps_on_one_placement_and_records_its_totals_once() {
    let since_epoch = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(since) => since,
        Err(before) => before.duration(),
    };
    let dir = std::env::temp_dir().join(format!(
        "flynnel-program-site-{}-{:x}",
        std::process::id(),
        since_epoch.as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("this run's calibration directory can be made");
    // SAFETY: set before this process's first read of it, while no other
    // thread of the test runs.
    unsafe { std::env::set_var("FLYNNEL_CALIBRATION_DIR", &dir) };
    let _device = common::device();
    let mut peer = GpuPeer::init(GpuPeerConfig {
        slot_bytes: 65_536,
        slots_per_lane: 16,
        ..GpuPeerConfig::default()
    })
    .expect("a CUDA device is required for this test");
    let site = ProgramSite::for_key(0x5052_4f47_5349_5445);
    let batch = N as u32;
    assert_eq!(site.placement_ewmas(batch), (0, 0), "a fresh site has measured nothing");

    let mut mirror = MirrorBuf::new(vec![0u8; N * 4]);
    let mut run = site.begin(batch);
    assert_eq!(run.placement(), Placement::Race, "a cold site races");
    for _ in 0..STEPS {
        run.step(&mut peer, &mut mirror, ADD1_F32_RESIDENT, add1_f32_cpu)
            .expect("a step runs");
    }
    let outcome = run.finish();

    let host = f32s(mirror.host_bytes(&mut peer).expect("the host copy"));
    assert!(host.iter().all(|&x| x == STEPS as f32), "each step applied once");
    let cpu = outcome.cpu_ns.expect("the race ran the CPU");
    let device = outcome.device_ns.expect("and the device");
    assert_eq!(
        site.placement_ewmas(batch),
        (cpu.max(1), device.max(1)),
        "one sample per run, the run's totals"
    );
}
