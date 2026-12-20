//! Reference TPU backend driven by a Python-JAX child process.
//! Compiled only when the `tpu-jax-reference` Cargo feature is
//! enabled.
//!
//! ## How it works
//!
//! At construction the backend locates a Python interpreter (tries
//! `python3` first, then `python`), spawns it with the embedded
//! `tpu_jax_bridge.py` script, and exchanges a `ping` handshake.
//! The handshake verifies that:
//!
//! 1. The interpreter starts.
//! 2. `import jax` succeeds (JAX is installed).
//! 3. `jax.devices()` reports at least one device.
//!
//! Any of these failing returns
//! [`crate::backend::BackendError::DeviceUnavailable`], so a binary
//! built with `--features tpu-jax-reference` runs unchanged on hosts
//! without Python / without JAX / without TPU - the routing helper
//! falls back to the CPU backend.
//!
//! The bridge script is `include_str!`-baked into the Rust binary at
//! compile time. At construction it is written to a temp file under
//! the platform temp directory; the path is passed to the child as
//! its script argument. The temp file is cleaned up when the
//! backend drops.
//!
//! ## Wire protocol
//!
//! See `src/backend/tpu_jax_bridge.py` for the protocol contract.
//! Every Rust call (`register_kernel`, `dispatch_kernel`, the
//! `ping` handshake, `shutdown`) serializes a one-line JSON
//! request, writes it to the child's stdin, reads one line from the
//! child's stdout, and parses the JSON response.
//!
//! Concurrency: the bridge is request-response over one pipe, and a
//! response carries no request id, so it can only be matched to its
//! request by order. One state word says who holds the pipe. A caller
//! that finds it free takes it with one compare-exchange and makes its
//! own exchange; one that finds it held queues its request with a reply
//! slot of its own for the thread that owns the bridge, which serves
//! every queued request in turn. Two callers therefore cannot interleave
//! lines, which is what the protocol needs, no thread waits for the pipe
//! itself, only for its own answer, and an uncontended call makes no
//! thread hand-off. Throughput-wise the bridge is single-flight either
//! way, which matches JAX's actual TPU launch semantics (per-device).

#![allow(clippy::missing_errors_doc)]

use std::cell::UnsafeCell;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering, fence};
use std::thread::{JoinHandle, Thread};

use serde::{Deserialize, Serialize};

use crate::backend::{
    Backend, BackendCapabilities, BackendError, DispatchBackend, KernelArg, KernelHandle,
};
use crate::sched::injector::{Injector, InjectorSteal};

/// Embedded Python bridge script. Compile-time `include_str!` so the
/// crate ships as a single artifact (no external file dependency at
/// runtime).
const BRIDGE_PY: &str = include_str!("tpu_jax_bridge.py");

/// Reference TPU backend that drives a Python-JAX child process.
pub struct TpuJaxBackend {
    device_id: u32,
    caps: BackendCapabilities,
    /// What the handshake reported. Fixed once the child has
    /// answered, so it is read without asking the bridge.
    devices: Vec<String>,
    /// The pipe, which thread holds it, and the requests queued for it.
    bridge: Arc<Bridge>,
    /// The owning thread, unparked when it is handed the pipe.
    owner_thread: Thread,
    /// The owning thread, taken by `Drop`, which holds this
    /// exclusively and so needs nothing to guard it.
    owner: Option<JoinHandle<()>>,
}

/// The child and its pipes, reached only by the thread the bridge's
/// state word names.
struct BridgeState {
    child: Option<Child>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    script_path: PathBuf,
    devices: Vec<String>,
}

/// No thread holds the pipe.
const FREE: u8 = 0;
/// A caller holds the pipe for its own exchange.
const CALLER: u8 = 1;
/// The owning thread holds the pipe and is serving the queue.
const OWNER: u8 = 2;

/// The pipe, which thread may use it, and the requests waiting for the
/// owning thread.
struct Bridge {
    /// [`FREE`], [`CALLER`] or [`OWNER`]: the one thread that may reach
    /// `state`.
    pipe: AtomicU8,
    state: UnsafeCell<BridgeState>,
    /// Requests for the owning thread, in arrival order.
    queue: Injector<BridgeRequest>,
    /// Set when the backend is dropped, which ends the owning thread.
    closing: AtomicBool,
    /// Exchanges made on the calling thread, for the tests that check an
    /// uncontended call takes the pipe itself.
    #[cfg(test)]
    direct: AtomicU64,
}

// SAFETY: `state` is reached only by the thread `pipe` names. A thread
// takes the pipe with a compare-exchange that acquires and gives it back
// with a store that releases, so no two threads touch `state` at once
// and each sees what the previous holder wrote.
unsafe impl Sync for Bridge {}

/// One exchange for the owning thread: a serialized request and the
/// slot its response goes to.
struct BridgeRequest {
    body: String,
    reply: Arc<Reply>,
}

/// Where the owning thread leaves one queued request's answer, and the
/// thread waiting for it.
struct Reply {
    filled: AtomicBool,
    answer: UnsafeCell<Option<Result<String, BackendError>>>,
    waiter: Thread,
}

// SAFETY: `answer` is written once, by the owning thread, before `filled`
// is stored true with Release, and read only by the waiter after it loads
// `filled` true with Acquire.
unsafe impl Sync for Reply {}

impl Reply {
    /// An empty slot for the calling thread to wait on.
    fn new() -> Self {
        Self {
            filled: AtomicBool::new(false),
            answer: UnsafeCell::new(None),
            waiter: std::thread::current(),
        }
    }

    /// Leave the answer and wake its waiter. Called once, by the thread
    /// holding the pipe.
    fn fill(&self, outcome: Result<String, BackendError>) {
        // SAFETY: the one write, before the Release store the waiter
        // acquires.
        unsafe { *self.answer.get() = Some(outcome) };
        self.filled.store(true, Ordering::Release);
        self.waiter.unpark();
    }

    /// Park until the answer is left, then take it.
    fn wait(&self) -> Result<String, BackendError> {
        while !self.filled.load(Ordering::Acquire) {
            std::thread::park();
        }
        // SAFETY: `filled` was stored after the one write, and only this
        // thread reads.
        match unsafe { (*self.answer.get()).take() } {
            Some(answer) => answer,
            None => Err(BackendError::Launch(
                "the bridge marked an answer left that was not there".into(),
            )),
        }
    }
}

impl Bridge {
    /// One exchange: made on this thread when the pipe is free, else
    /// queued for the owning thread and waited for.
    fn round_trip(&self, owner: &Thread, body: String) -> Result<String, BackendError> {
        // Read before the compare-exchange, so a caller that finds the
        // pipe held writes no line every waiting caller shares.
        if self.pipe.load(Ordering::Relaxed) == FREE
            && self
                .pipe
                .compare_exchange(FREE, CALLER, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            // SAFETY: CALLER gives this thread `state` alone until the
            // release below.
            let outcome = exchange(unsafe { &mut *self.state.get() }, &body);
            #[cfg(test)]
            self.direct.fetch_add(1, Ordering::Relaxed);
            self.release(owner);
            return outcome;
        }
        let reply = Arc::new(Reply::new());
        self.queue.push(BridgeRequest {
            body,
            reply: Arc::clone(&reply),
        });
        // Against the fence in `release`: either this thread finds the pipe
        // free and hands it over, or the holder's release finds this
        // request queued and does.
        fence(Ordering::SeqCst);
        self.hand_over(owner);
        reply.wait()
    }

    /// Let the pipe go, and hand it to the owning thread when a request
    /// is queued.
    fn release(&self, owner: &Thread) {
        self.pipe.store(FREE, Ordering::Release);
        fence(Ordering::SeqCst);
        if !self.queue.is_empty() {
            self.hand_over(owner);
        }
    }

    /// Give a free pipe to the owning thread and wake it; a pipe already
    /// held is left to its holder, whose release looks at the queue.
    fn hand_over(&self, owner: &Thread) {
        if self.pipe.load(Ordering::Relaxed) == FREE
            && self
                .pipe
                .compare_exchange(FREE, OWNER, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            owner.unpark();
        }
    }
}

/// Responses the owning thread produced for a caller that had already
/// stopped waiting. Nonzero means a caller timed out or was dropped
/// mid-transaction, not that the bridge lost anything: the exchange
/// completed and the line was read.
static REPLIES_UNCLAIMED: AtomicU64 = AtomicU64::new(0);

/// Responses that completed with nobody left to take them, since
/// process start.
pub fn replies_unclaimed() -> u64 {
    REPLIES_UNCLAIMED.load(Ordering::Relaxed)
}

impl std::fmt::Debug for TpuJaxBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TpuJaxBackend")
            .field("device_id", &self.device_id)
            .finish()
    }
}

impl TpuJaxBackend {
    /// Spawn the JAX bridge on the primary TPU device.
    pub fn new() -> Result<Self, BackendError> {
        Self::with_device(0)
    }

    /// Spawn the JAX bridge targeting `device_id` (passed through as
    /// the identity tag on the resulting [`Backend::Tpu`] id only;
    /// JAX itself manages device selection per its own
    /// `jax.devices()` order).
    pub fn with_device(device_id: u32) -> Result<Self, BackendError> {
        let script_path = write_bridge_script()?;
        // The handshake runs on the constructing thread, before the
        // state moves and before any thread starts: a backend that
        // cannot answer `ping` is not constructed, so the owning
        // thread never starts for one. It is also what chooses the
        // interpreter, because starting one proves nothing.
        let (state, pong) = open_bridge(script_path)?;
        let devices = pong.devices;

        // A ring deep enough that callers hand over their requests
        // rather than queue on the handover itself. The bridge is
        // single-flight, so depth past the callers that can be waiting
        // buys nothing and this is already more than the pool has
        // workers on the hosts here.
        const BRIDGE_RING_CAPACITY: usize = 256;
        let bridge = Arc::new(Bridge {
            pipe: AtomicU8::new(FREE),
            state: UnsafeCell::new(state),
            queue: Injector::with_capacity(BRIDGE_RING_CAPACITY),
            closing: AtomicBool::new(false),
            #[cfg(test)]
            direct: AtomicU64::new(0),
        });
        let for_owner = Arc::clone(&bridge);
        let owner = std::thread::Builder::new()
            .name(format!("flynnel-tpu-jax-{device_id}"))
            .spawn(move || owner_loop(&for_owner))
            .map_err(|_| BackendError::DeviceUnavailable(Backend::Tpu { device_id }))?;
        let owner_thread = owner.thread().clone();

        Ok(Self {
            device_id,
            caps: probe_capabilities(),
            devices,
            bridge,
            owner_thread,
            owner: Some(owner),
        })
    }

    /// Devices the JAX runtime reported during the handshake (e.g.
    /// `["TpuDevice(id=0, ...)"]`). Useful for telemetry.
    pub fn devices(&self) -> Vec<String> {
        self.devices.clone()
    }
}

/// The thread that owns the bridge: parked until it is handed the pipe,
/// then serving the queue. Returns once the backend is dropped.
fn owner_loop(bridge: &Bridge) {
    loop {
        while bridge.pipe.load(Ordering::Acquire) != OWNER {
            if bridge.closing.load(Ordering::Acquire) {
                return;
            }
            std::thread::park();
        }
        serve(bridge);
    }
}

/// Serve queued requests in the order they arrived while this thread
/// holds the pipe, and let it go once the queue is empty; a request
/// queued meanwhile takes the pipe straight back.
fn serve(bridge: &Bridge) {
    loop {
        {
            // SAFETY: OWNER gives this thread `state` alone until it
            // stores FREE below.
            let state = unsafe { &mut *bridge.state.get() };
            while let InjectorSteal::Success(request) = bridge.queue.steal() {
                let outcome = exchange(state, &request.body);
                if Arc::strong_count(&request.reply) == 1 {
                    // The caller stopped waiting before its answer arrived.
                    // The exchange itself completed, so the pipe is still
                    // in step; what is lost is one response nobody wants.
                    REPLIES_UNCLAIMED.fetch_add(1, Ordering::Relaxed);
                }
                request.reply.fill(outcome);
            }
        }
        bridge.pipe.store(FREE, Ordering::Release);
        fence(Ordering::SeqCst);
        if bridge.queue.is_empty()
            || bridge
                .pipe
                .compare_exchange(FREE, OWNER, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
    }
}

/// The polite shutdown: tell the child to exit, wait for it, and remove
/// the script. Run by `Drop` once the owning thread has ended, when this
/// thread is the only one that can still reach the child.
fn shut_down(state: &mut BridgeState) {
    let farewell = serde_json::json!({"op": "shutdown"});
    match writeln!(state.stdin, "{farewell}") {
        Ok(()) => {}
        // The child is already gone, which is the common way to reach
        // this line and needs no answer beyond not waiting for one.
        Err(gone) => drop(gone),
    }
    if let Some(mut child) = state.child.take() {
        match child.wait() {
            // The bridge was told to shut down a few lines above, so
            // a status other than success is the child having ended
            // of something else, which the next run would otherwise
            // meet as an unexplained missing bridge.
            Ok(status) => {
                if !status.success() {
                    notice!("tpu_jax: the bridge process ended with {status}");
                }
            }
            Err(unwaitable) => {
                notice!("tpu_jax: the bridge process could not be waited for: {unwaitable}");
            }
        }
    }
    match std::fs::remove_file(&state.script_path) {
        Ok(()) => {}
        // The temp directory may have been swept already.
        Err(absent) => drop(absent),
    }
}

impl Drop for TpuJaxBackend {
    fn drop(&mut self) {
        // Drop holds the backend exclusively, so no caller is inside a
        // transaction: the pipe is free and the queue empty. Ending the
        // owning thread first leaves this thread the only one that can
        // reach the child, and the shutdown below has happened before
        // this returns.
        self.bridge.closing.store(true, Ordering::Release);
        self.owner_thread.unpark();
        if let Some(owner) = self.owner.take() {
            match owner.join() {
                Ok(()) => {}
                // The owning thread panicked. Drop cannot recover, and
                // the child is reaped by the OS.
                Err(panicked) => drop(panicked),
            }
        }
        match Arc::get_mut(&mut self.bridge) {
            Some(bridge) => shut_down(bridge.state.get_mut()),
            None => notice!(
                "tpu_jax: the bridge was still shared when the backend dropped, so its child was \
                 not told to shut down"
            ),
        }
    }
}

impl DispatchBackend for TpuJaxBackend {
    fn id(&self) -> Backend {
        Backend::Tpu {
            device_id: self.device_id,
        }
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.caps
    }

    fn dispatch_parallel_for(&self, count: u32, work: &(dyn Fn(u32) + Send + Sync)) {
        // The closure body is a Rust closure, not a JAX function;
        // there is no codegen path from Rust source to TPU XLA. To
        // keep parity with the other backends' parallel-for shape
        // we run the closure host-side, fanned out across worker
        // threads. For real TPU compute, consumers use the
        // `dispatch_kernel` handle path with a Python source body.
        if count == 0 {
            return;
        }
        std::thread::scope(|scope| {
            let threads = (count as usize).min(
                std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1),
            );
            let chunks = count.div_ceil(threads as u32);
            for t in 0..threads as u32 {
                let lo = t.saturating_mul(chunks);
                let hi = (lo + chunks).min(count);
                if lo >= hi {
                    continue;
                }
                scope.spawn(move || {
                    for i in lo..hi {
                        work(i);
                    }
                });
            }
        });
    }

    fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
        std::thread::spawn(work);
    }

    fn register_kernel(&self, name: &str, source: &[u8]) -> Result<KernelHandle, BackendError> {
        let source_str = std::str::from_utf8(source).map_err(|e| {
            BackendError::KernelCompile(format!("source must be UTF-8 Python: {e}"))
        })?;
        let req = RegisterRequest {
            op: "register",
            name,
            source: source_str,
        };
        let resp: RegisterResponse = transact(&self.bridge, &self.owner_thread, &req)?;
        if !resp.ok {
            return Err(BackendError::KernelCompile(
                resp.error.unwrap_or_else(|| "register failed".into()),
            ));
        }
        let handle =
            resp.handle.ok_or_else(|| BackendError::KernelCompile("missing handle".into()))?;
        Ok(KernelHandle(handle))
    }

    fn dispatch_kernel(
        &self,
        handle: KernelHandle,
        count: u32,
        args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        let json_args = args
            .iter()
            .map(arg_to_json)
            .collect::<Result<Vec<_>, _>>()?;
        let req = DispatchRequest {
            op: "dispatch",
            handle: handle.0,
            count,
            args: json_args,
        };
        let resp: PlainResponse = transact(&self.bridge, &self.owner_thread, &req)?;
        if !resp.ok {
            return Err(BackendError::Launch(
                resp.error.unwrap_or_else(|| "dispatch failed".into()),
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct PingRequest<'a> {
    op: &'a str,
}

#[derive(Deserialize)]
struct PingResponse {
    ok: bool,
    #[serde(default)]
    devices: Vec<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    jax_version: Option<String>,
}

#[derive(Serialize)]
struct RegisterRequest<'a> {
    op: &'a str,
    name: &'a str,
    source: &'a str,
}

#[derive(Deserialize)]
struct RegisterResponse {
    ok: bool,
    #[serde(default)]
    handle: Option<u64>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Serialize)]
struct DispatchRequest<'a> {
    op: &'a str,
    handle: u64,
    count: u32,
    args: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct PlainResponse {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn write_bridge_script() -> Result<PathBuf, BackendError> {
    let mut path = std::env::temp_dir();
    let pid = std::process::id();
    path.push(format!("flynnel_tpu_jax_bridge_{pid}.py"));
    std::fs::write(&path, BRIDGE_PY).map_err(|e| {
        BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context(format!("write bridge script: {e}"))
    })?;
    Ok(path)
}

/// Start the bridge on the first interpreter that answers `ping`.
///
/// Starting is not the test. Windows ships an execution alias named
/// `python3` that starts, says where Python can be installed and
/// exits, so a spawn that succeeds says nothing about whether an
/// interpreter is there, and a host carrying that alias beside a real
/// `python` has the working one second in this list. The handshake is
/// the test, and an interpreter that fails it is reaped and the next
/// one tried.
fn open_bridge(script_path: PathBuf) -> Result<(BridgeState, PingResponse), BackendError> {
    let mut last = String::from("no python3 or python interpreter on PATH");
    for interpreter in ["python3", "python"] {
        let started = Command::new(interpreter)
            .arg(&script_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();
        let mut child = match started {
            Ok(child) => child,
            Err(absent) => {
                last = format!("{interpreter}: {absent}");
                continue;
            }
        };
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            last = format!("{interpreter}: started without both pipes");
            reap(interpreter, child);
            continue;
        };
        let mut state = BridgeState {
            child: Some(child),
            stdin,
            stdout: BufReader::new(stdout),
            script_path: script_path.clone(),
            devices: Vec::new(),
        };
        match ping_handshake(&mut state) {
            Ok(pong) => {
                state.devices = pong.devices.clone();
                return Ok((state, pong));
            }
            Err(refused) => {
                last = format!("{interpreter}: {refused}");
                if let Some(child) = state.child.take() {
                    reap(interpreter, child);
                }
            }
        }
    }
    match std::fs::remove_file(&script_path) {
        Ok(()) => {}
        // No interpreter got as far as owning the script, so nothing
        // else will remove it, and a temp directory that has already
        // been swept is the ordinary way to reach this.
        Err(absent) => drop(absent),
    }
    Err(BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 }).map_io_context(last))
}

/// End a child that will not be used and wait for it, so a rejected
/// interpreter leaves no process behind.
fn reap(interpreter: &str, mut child: Child) {
    match child.kill() {
        Ok(()) => {}
        Err(gone) => {
            notice!("tpu_jax: the {interpreter} child was already gone: {gone}");
        }
    }
    match child.wait() {
        Ok(_ended) => {}
        Err(unwaitable) => {
            notice!("tpu_jax: the {interpreter} child could not be waited for: {unwaitable}");
        }
    }
}

fn ping_handshake(state: &mut BridgeState) -> Result<PingResponse, BackendError> {
    let req = PingRequest { op: "ping" };
    let req_json = serde_json::to_string(&req).map_err(|e| {
        BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context(format!("ping serialize: {e}"))
    })?;
    writeln!(state.stdin, "{req_json}").map_err(|e| {
        BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context(format!("ping stdin write: {e}"))
    })?;
    state.stdin.flush().map_err(|e| {
        BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context(format!("ping stdin flush: {e}"))
    })?;
    let mut line = String::new();
    state.stdout.read_line(&mut line).map_err(|e| {
        BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context(format!("ping stdout read: {e}"))
    })?;
    if line.trim().is_empty() {
        return Err(BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context("ping: bridge sent empty response".into()));
    }
    let pong: PingResponse = serde_json::from_str(line.trim()).map_err(|e| {
        BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context(format!("ping parse `{}`: {e}", line.trim()))
    })?;
    if !pong.ok {
        return Err(BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context(
                pong.error.unwrap_or_else(|| "ping reported not-ok".into()),
            ));
    }
    if pong.devices.is_empty() {
        return Err(BackendError::DeviceUnavailable(Backend::Tpu { device_id: 0 })
            .map_io_context("ping: jax reported zero devices".into()));
    }
    Ok(pong)
}

/// One request out and one response line back, performed by whichever
/// thread holds the pipe.
fn exchange(state: &mut BridgeState, body: &str) -> Result<String, BackendError> {
    writeln!(state.stdin, "{body}")
        .map_err(|e| BackendError::Launch(format!("stdin write: {e}")))?;
    state
        .stdin
        .flush()
        .map_err(|e| BackendError::Launch(format!("stdin flush: {e}")))?;
    let mut line = String::new();
    state
        .stdout
        .read_line(&mut line)
        .map_err(|e| BackendError::Launch(format!("stdout read: {e}")))?;
    Ok(line)
}

/// One request through the bridge and its parsed answer: exchanged on
/// this thread when the pipe is free, else by the owning thread while
/// this one waits on a reply slot of its own.
fn transact<Req, Resp>(bridge: &Bridge, owner: &Thread, req: &Req) -> Result<Resp, BackendError>
where
    Req: Serialize,
    Resp: for<'de> Deserialize<'de>,
{
    let body = serde_json::to_string(req)
        .map_err(|e| BackendError::Launch(format!("request serialize: {e}")))?;
    let line = bridge.round_trip(owner, body)?;
    serde_json::from_str(line.trim())
        .map_err(|e| BackendError::Launch(format!("response parse `{}`: {e}", line.trim())))
}

fn arg_to_json(arg: &KernelArg<'_>) -> Result<serde_json::Value, BackendError> {
    let v = match *arg {
        KernelArg::I32(v) => serde_json::json!({"i32": v}),
        KernelArg::I64(v) => serde_json::json!({"i64": v}),
        KernelArg::U32(v) => serde_json::json!({"u32": v}),
        KernelArg::U64(v) => serde_json::json!({"u64": v}),
        KernelArg::F32(v) => serde_json::json!({"f32": v}),
        KernelArg::F64(v) => serde_json::json!({"f64": v}),
        KernelArg::DevicePtr(p) => serde_json::json!({"device_ptr": p as u64}),
        KernelArg::HostSlice(_) | KernelArg::Buffer(_) => return Err(BackendError::NotSupported),
    };
    Ok(v)
}

fn probe_capabilities() -> BackendCapabilities {
    BackendCapabilities {
        // TPU "MXU lane" sized at the 128-wide systolic array.
        simt_width: 128,
        // TPU v4 + v5 are good for hundreds of thousands of in-
        // flight tiles; nominal upper bound.
        max_threads_in_flight: 200_000,
        // Python-JAX dispatch round-trip dominated by JSON encode +
        // subprocess pipe latency: ~100us is realistic.
        launch_latency_ns: 100_000,
        // PCIe class on standalone TPU edge; cloud TPU is hosted
        // through high-bandwidth interconnect that's not bottle-
        // necked by host transfer.
        h2d_bw_bytes_per_sec: 25_000_000_000,
    }
}

/// Internal helper trait so the BackendError construction sites
/// above can attach an I/O context message without exposing the
/// detail in the public error variant. Keeps DeviceUnavailable as a
/// single-variant tag while still surfacing the cause via Display.
trait WithIoContext: Sized {
    fn map_io_context(self, msg: String) -> Self;
}

impl WithIoContext for BackendError {
    fn map_io_context(self, msg: String) -> Self {
        match self {
            BackendError::DeviceUnavailable(b) => {
                notice!("[flynnel::tpu_jax] {}: {msg}", b.name());
                BackendError::DeviceUnavailable(b)
            }
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn construction_matches_python_jax_availability() {
        let res = TpuJaxBackend::new();
        // No assertion about Ok vs Err: hosts vary. We only assert
        // that construction returns a typed Result, not a panic /
        // process abort.
        match res {
            Ok(b) => {
                assert_eq!(b.id(), Backend::Tpu { device_id: 0 });
                assert_eq!(b.capabilities().simt_width, 128);
                let devices = b.devices();
                assert!(
                    !devices.is_empty(),
                    "successful ping must report at least one device"
                );
            }
            Err(BackendError::DeviceUnavailable(Backend::Tpu { device_id })) => {
                assert_eq!(device_id, 0);
            }
            Err(other) => panic!("unexpected construction error: {other}"),
        }
    }

    #[test]
    fn capabilities_have_expected_shape() {
        let caps = probe_capabilities();
        assert_eq!(caps.simt_width, 128);
        assert_eq!(caps.h2d_bw_bytes_per_sec, 25_000_000_000);
        assert!(caps.launch_latency_ns >= 10_000);
    }

    /// The line `EchoBridge::start` sends to decide whether a child echoes.
    const PROBE: &str = "{\"op\":\"probe\"}";

    /// A bridge around an echo child with its owning thread running, so
    /// the transport is tested without JAX. An echo answers each line with
    /// itself, so a caller that gets back exactly what it sent had its own
    /// exchange and no other caller's.
    struct EchoBridge {
        bridge: Arc<Bridge>,
        owner_thread: Thread,
        owner: Option<JoinHandle<()>>,
    }

    impl EchoBridge {
        /// On the first interpreter that echoes the probe, or `None` when
        /// none on `PATH` does.
        fn start() -> Option<Self> {
            const ECHO: &str = "import sys\nfor line in sys.stdin:\n    sys.stdout.write(line)\n    \
                                sys.stdout.flush()\n";
            for interpreter in ["python3", "python"] {
                let started = Command::new(interpreter)
                    .arg("-c")
                    .arg(ECHO)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn();
                let mut child = match started {
                    Ok(child) => child,
                    Err(absent) => {
                        eprintln!("tpu_jax echo: {interpreter} did not start: {absent}");
                        continue;
                    }
                };
                let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
                    reap(interpreter, child);
                    continue;
                };
                let mut state = BridgeState {
                    child: Some(child),
                    stdin,
                    stdout: BufReader::new(stdout),
                    script_path: PathBuf::new(),
                    devices: Vec::new(),
                };
                let refused = match exchange(&mut state, PROBE) {
                    Ok(back) if back.trim() == PROBE => None,
                    Ok(other) => Some(format!("answered {:?}", other.trim())),
                    Err(broken) => Some(format!("did not echo: {broken}")),
                };
                if let Some(why) = refused {
                    eprintln!("tpu_jax echo: {interpreter} {why}");
                    if let Some(child) = state.child.take() {
                        reap(interpreter, child);
                    }
                    continue;
                }
                let bridge = Arc::new(Bridge {
                    pipe: AtomicU8::new(FREE),
                    state: UnsafeCell::new(state),
                    queue: Injector::with_capacity(256),
                    closing: AtomicBool::new(false),
                    direct: AtomicU64::new(0),
                });
                let for_owner = Arc::clone(&bridge);
                let owner = std::thread::spawn(move || owner_loop(&for_owner));
                let owner_thread = owner.thread().clone();
                return Some(Self {
                    bridge,
                    owner_thread,
                    owner: Some(owner),
                });
            }
            eprintln!(
                "tpu_jax echo: skipped, no interpreter on PATH echoed a line, so the bridge's \
                 transport was not exercised"
            );
            None
        }
    }

    impl Drop for EchoBridge {
        fn drop(&mut self) {
            self.bridge.closing.store(true, Ordering::Release);
            self.owner_thread.unpark();
            if let Some(owner) = self.owner.take()
                && let Err(panicked) = owner.join()
            {
                eprintln!("tpu_jax echo: the owning thread panicked: {panicked:?}");
            }
            match Arc::get_mut(&mut self.bridge) {
                Some(bridge) => {
                    if let Some(child) = bridge.state.get_mut().child.take() {
                        reap("echo", child);
                    }
                }
                None => eprintln!("tpu_jax echo: the bridge was still shared at drop"),
            }
        }
    }

    #[test]
    fn an_uncontended_call_makes_its_own_exchange() {
        let Some(echo) = EchoBridge::start() else {
            return;
        };
        for i in 0..50 {
            let body = format!("{{\"i\":{i}}}");
            let back = echo
                .bridge
                .round_trip(&echo.owner_thread, body.clone())
                .expect("the echo answers");
            assert_eq!(back.trim(), body);
        }
        assert_eq!(
            echo.bridge.direct.load(Ordering::Relaxed),
            50,
            "every call that found the pipe free took it itself"
        );
    }

    #[test]
    fn a_call_that_finds_the_pipe_held_is_served_by_the_owning_thread() {
        let Some(echo) = EchoBridge::start() else {
            return;
        };
        // Hold the pipe as a caller does, so the next call has to queue.
        assert!(
            echo.bridge
                .pipe
                .compare_exchange(FREE, CALLER, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        );
        let bridge = Arc::clone(&echo.bridge);
        let owner = echo.owner_thread.clone();
        let queued =
            std::thread::spawn(move || bridge.round_trip(&owner, "{\"queued\":1}".to_string()));
        while echo.bridge.queue.is_empty() {
            std::thread::yield_now();
        }
        // Letting the pipe go hands it to the owning thread, which serves
        // the queued request.
        echo.bridge.release(&echo.owner_thread);
        let back = queued
            .join()
            .expect("the queued caller")
            .expect("the echo answers");
        assert_eq!(back.trim(), "{\"queued\":1}");
        assert_eq!(
            echo.bridge.direct.load(Ordering::Relaxed),
            0,
            "the call queued rather than taking the pipe"
        );
    }

    #[test]
    fn concurrent_callers_each_get_their_own_answer() {
        let Some(echo) = EchoBridge::start() else {
            return;
        };
        const THREADS: usize = 16;
        const CALLS: usize = 100;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let bridge = &echo.bridge;
                let owner = &echo.owner_thread;
                s.spawn(move || {
                    for i in 0..CALLS {
                        let body = format!("{{\"t\":{t},\"i\":{i}}}");
                        let back = bridge
                            .round_trip(owner, body.clone())
                            .expect("the echo answers");
                        assert_eq!(back.trim(), body, "a caller got another caller's answer");
                    }
                });
            }
        });
        assert!(echo.bridge.queue.is_empty(), "every queued request was served");
    }
}
