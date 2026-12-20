//! The GPU tests' watch names another CUDA process that used the device
//! across a timed region, including one already running when setup
//! began.
//!
//! The test runs its own binary again as the neighbor: a child that
//! starts a GPU peer and keeps submitting work to it while the parent
//! reads, so the peer's kernel occupies an engine of the device for the
//! whole region. A peer with nothing queued runs no kernel. Requires a
//! CUDA device.
#![cfg(feature = "gpu-peer")]

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, OP_NOP};

mod common;

/// Set in the child that plays the neighbor.
const NEIGHBOR: &str = "FLYNNEL_TEST_GPU_NEIGHBOR";

/// What the child prints once its peer is up.
const READY: &str = "gpu neighbor ready";

/// How long the child holds its peer: past the parent's whole reading.
const HOLD: Duration = Duration::from_secs(3);

/// The region the parent reads across.
const REGION: Duration = Duration::from_millis(500);

/// This test's name, which the child is started with.
const NAME: &str = "a_neighbor_running_before_setup_makes_the_reading_unmeasured";

#[test]
fn a_neighbor_running_before_setup_makes_the_reading_unmeasured() {
    if std::env::var_os(NEIGHBOR).is_some() {
        let mut peer = GpuPeer::init(GpuPeerConfig::default())
            .expect("a CUDA device is required for this test");
        println!("{READY}");
        let until = Instant::now() + HOLD;
        while Instant::now() < until {
            let t = peer.submit(OP_NOP, &[]).expect("submit to the neighbor's peer");
            peer.wait(t, Duration::from_secs(10)).expect("the neighbor's op retires");
            peer.reap(t).expect("reap the neighbor's op");
        }
        return;
    }

    let _device = common::device();
    let mut child = Command::new(std::env::current_exe().expect("this test's own binary"))
        .args([NAME, "--exact", "--nocapture", "--test-threads=1"])
        .env(NEIGHBOR, "1")
        .stdout(Stdio::piped())
        .spawn()
        .expect("start the neighbor");
    let pid = child.id();
    let mut lines = BufReader::new(child.stdout.take().expect("the neighbor's stdout")).lines();
    let ready = lines.by_ref().map_while(Result::ok).any(|line| line.contains(READY));
    // The rest of the child's output is read to its end, so its last
    // writes never meet a closed pipe.
    let drain = std::thread::spawn(move || lines.map_while(Result::ok).count());
    assert!(ready, "the neighbor, pid {pid}, exited without starting its peer");

    let mut watch = common::DeviceMemoryWatch::before_setup();
    watch.setup_done();
    std::thread::sleep(REGION);
    let measurable = watch.measurable();
    let described = watch.describe();
    println!("{described}");

    let status = child.wait().expect("wait for the neighbor");
    drain.join().expect("the drain thread");
    assert!(status.success(), "the neighbor, pid {pid}, failed: {status}");
    assert!(
        !measurable,
        "a GPU peer in another process held the device across the region and the watch \
         did not see it: {described}"
    );
    assert!(
        described.contains(&format!("pid {pid} ")),
        "the watch did not name the neighbor, pid {pid}: {described}"
    );
}
