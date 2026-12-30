//! User ops given as relocatable native code built ahead of time link with
//! the poller and run, and the peer compiles nothing for them: a cubin, and
//! a fatbinary holding this device's cubin beside another architecture's,
//! each run the op with the process's NVRTC compile count unchanged. An
//! object with no code for this device, one past the 80-register cap and
//! one that is no object at all are each refused with an error naming this
//! device's architecture, and native code beside source or PTX is refused.
//!
//! The objects are built here by NVRTC as relocatable cubins, as a caller's
//! toolchain builds them, and packed into a fatbinary by the CUDA toolkit's
//! `fatbinary`.
//!
//! Requires a CUDA device and NVRTC. The fatbinary cases also need the
//! toolkit's `fatbinary`, and report it when they cannot run.
#![cfg(feature = "gpu-peer")]

use std::time::Duration;

use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, GpuPeerError, STATUS_DONE, layout};

mod common;
#[path = "common/native.rs"]
mod native;

/// Payload: a, b, c as f64 at bytes 0, 8 and 16; the op writes a * b + c at
/// byte 24.
const MUL_ADD: &str = r#"
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    if (op != 700u) return 1u;
    if (threadIdx.x != 0) return 0u;
    volatile double* v = (volatile double*)payload;
    v[3] = v[0] * v[1] + v[2];
    return 0u;
}
"#;

/// Payload: four f64 inputs at bytes 0 to 31; the op writes at byte 32 the
/// sum of 48 values each updated six times from the others. All 48 are live
/// at once, so built without a register cap the op needs far more than 80
/// registers a thread.
const HEAVY: &str = r#"
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    if (op != 701u) return 1u;
    if (threadIdx.x != 0) return 0u;
    volatile double* v = (volatile double*)payload;
    double acc[48];
#pragma unroll
    for (int i = 0; i < 48; ++i) acc[i] = v[i & 3] * (double)(i + 1);
#pragma unroll
    for (int r = 0; r < 6; ++r) {
#pragma unroll
        for (int i = 0; i < 48; ++i) acc[i] = acc[i] * 0.5 + acc[(i + 7) % 48] * v[(r + i) & 3];
    }
    double s = 0.0;
#pragma unroll
    for (int i = 0; i < 48; ++i) s += acc[i];
    v[4] = s;
    return 0u;
}
"#;

const OP_MUL_ADD: u32 = layout::OP_USER_BASE + 600;
const OP_HEAVY: u32 = layout::OP_USER_BASE + 601;
const PREFIX: usize = layout::RESIDENT_PARAMS_BYTES;

/// A peer whose user ops are `objects`.
fn native_peer(objects: Vec<Vec<u8>>) -> Result<GpuPeer, GpuPeerError> {
    GpuPeer::init(GpuPeerConfig { user_ops_native: objects, ..GpuPeerConfig::default() })
}

/// Runs `op` with `inputs` as f64 payload words and returns payload word
/// `out` after it retires done.
fn run_on_device(peer: &mut GpuPeer, op: u32, inputs: &[f64], out: usize) -> f64 {
    let mut args = vec![0u8; (out + 1) * 8];
    for (i, x) in inputs.iter().enumerate() {
        args[i * 8..i * 8 + 8].copy_from_slice(&x.to_le_bytes());
    }
    let t = peer.submit_user(op, None, &args).expect("submit");
    assert_eq!(peer.wait_status(t, Duration::from_secs(10)).expect("retires"), STATUS_DONE);
    let mut result = vec![0u8; PREFIX + args.len()];
    peer.read_result(t, &mut result).expect("the result fits the slot");
    peer.reap(t).expect("reap");
    let mut word = [0u8; 8];
    word.copy_from_slice(&result[PREFIX + out * 8..PREFIX + out * 8 + 8]);
    f64::from_le_bytes(word)
}

/// What [`HEAVY`] computes, in the same order.
fn heavy_on_host(v: [f64; 4]) -> f64 {
    let mut acc: Vec<f64> = (0..48).map(|i| v[i & 3] * (i + 1) as f64).collect();
    for r in 0..6 {
        for i in 0..48 {
            acc[i] = acc[i] * 0.5 + acc[(i + 7) % 48] * v[(r + i) & 3];
        }
    }
    acc.iter().fold(0.0, |s, x| s + x)
}

/// The message of the driver error in `result`, failing the test on
/// anything else.
fn driver_error(result: Result<GpuPeer, GpuPeerError>, what: &str) -> String {
    match result {
        Err(GpuPeerError::Driver(message)) => message,
        Err(other) => panic!("{what} is a driver error, not {other:?}"),
        Ok(_) => panic!("{what} started a peer"),
    }
}

#[test]
fn an_op_given_as_a_native_cubin_runs_with_nothing_compiled() {
    let _device = common::device();
    let sm = native::device_sm();
    let cubin = native::cubin(MUL_ADD, &sm, &["--fmad=false"]);
    let before = GpuPeer::user_ops_compiles();
    let mut peer = native_peer(vec![cubin]).expect("a native cubin for this device links with the poller");
    assert_eq!(GpuPeer::user_ops_compiles(), before, "the peer compiles nothing for an op given as native code");
    assert!(peer.user_ops_composed(), "the peer reports its user ops");
    let (a, b, c) = (0.1f64, 10.0f64, -1.0f64);
    let device = run_on_device(&mut peer, OP_MUL_ADD, &[a, b, c], 3);
    assert_eq!(
        device.to_bits(),
        (a * b + c).to_bits(),
        "a cubin built with --fmad=false gave {device:e}; the host gives {:e}",
        a * b + c
    );
}

#[test]
fn an_op_given_in_a_fatbinary_runs_from_this_devices_cubin() {
    let _device = common::device();
    let sm = native::device_sm();
    let other = native::other_sm(&sm);
    let here = native::cubin(MUL_ADD, &sm, &["--fmad=false"]);
    let there = native::cubin(MUL_ADD, other, &["--fmad=false"]);
    let Some(fatbin) = native::fatbinary("mul_add", &[(other, &there), (&sm, &here)]) else {
        println!("an_op_given_in_a_fatbinary_runs_from_this_devices_cubin: no fatbinary tool here, so the test body did not run");
        return;
    };
    let before = GpuPeer::user_ops_compiles();
    let mut peer = native_peer(vec![fatbin]).expect("a fatbinary with this device's cubin links with the poller");
    assert_eq!(GpuPeer::user_ops_compiles(), before, "the peer compiles nothing for a fatbinary");
    let (a, b, c) = (0.1f64, 10.0f64, -1.0f64);
    let device = run_on_device(&mut peer, OP_MUL_ADD, &[a, b, c], 3);
    assert_eq!(device.to_bits(), (a * b + c).to_bits(), "the fatbinary's op gave {device:e}");
}

#[test]
fn native_code_with_no_cubin_for_this_device_is_refused_naming_it() {
    let _device = common::device();
    let sm = native::device_sm();
    let other = native::other_sm(&sm);
    let there = native::cubin(MUL_ADD, other, &[]);
    let named = format!("sm_{sm}");
    let message = driver_error(native_peer(vec![there.clone()]), "a cubin for another architecture");
    assert!(message.contains(&named), "the error names this device, {named}: {message}");
    match native::fatbinary("other_only", &[(other, &there)]) {
        Some(fatbin) => {
            let message = driver_error(native_peer(vec![fatbin]), "a fatbinary without this device's cubin");
            assert!(message.contains(&named), "the error names this device, {named}: {message}");
        }
        None => println!(
            "native_code_with_no_cubin_for_this_device_is_refused_naming_it: no fatbinary tool here, so the \
             fatbinary case did not run"
        ),
    }
}

#[test]
fn native_code_past_the_register_cap_is_refused_and_capped_code_runs() {
    let _device = common::device();
    let sm = native::device_sm();
    let uncapped = native::cubin(HEAVY, &sm, &["--fmad=false"]);
    let message = driver_error(native_peer(vec![uncapped]), "an op built past 80 registers");
    assert!(message.contains(&format!("sm_{sm}")), "the error names this device: {message}");
    assert!(message.contains("regcount"), "the linker's log names the register counts: {message}");

    let capped = native::cubin(HEAVY, &sm, &["--fmad=false", "--maxrregcount=80"]);
    let mut peer = native_peer(vec![capped]).expect("the same op built with --maxrregcount=80 links");
    let v = [0.5, 0.25, 0.125, 0.0625];
    let device = run_on_device(&mut peer, OP_HEAVY, &v, 4);
    assert_eq!(device.to_bits(), heavy_on_host(v).to_bits(), "the capped op gave {device:e}");
}

#[test]
fn bytes_that_are_no_object_are_refused_naming_this_device() {
    let _device = common::device();
    let sm = native::device_sm();
    let message = driver_error(native_peer(vec![b"not an object".to_vec()]), "bytes that are no object");
    assert!(message.contains("neither a cubin nor a fatbinary"), "the error says what the bytes are not: {message}");
    assert!(message.contains(&format!("sm_{sm}")), "the error names this device: {message}");
}

#[test]
fn native_code_beside_source_or_ptx_is_refused() {
    let _device = common::device();
    let object = vec![vec![0x7f, b'E', b'L', b'F']];
    for config in [
        GpuPeerConfig { user_ops_native: object.clone(), user_ops_cuda: Some(MUL_ADD.to_string()), ..GpuPeerConfig::default() },
        GpuPeerConfig { user_ops_native: object.clone(), user_ops_ptx: vec![String::from("// ptx")], ..GpuPeerConfig::default() },
    ] {
        match GpuPeer::init(config) {
            Err(GpuPeerError::Unavailable(message)) => {
                assert!(message.contains("mutually exclusive"), "the refusal says why: {message}")
            }
            Err(other) => panic!("native code beside another form is refused as unavailable, not {other:?}"),
            Ok(_) => panic!("native code beside another form started a peer"),
        }
    }
}
