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
//! falls back to the CPU backend. The reason is raised as a note, which
//! [`crate::notice::raised_during`] returns.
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
//! [`TpuJaxBackend::call`] sends the bytes of its arrays after the
//! request's line and reads the bytes of the results after the
//! response's.
//!
//! Concurrency: the bridge is request-response over one pipe, and a
//! response has no request id, so it can only be matched to its
//! request by order. One state word says who holds the pipe. A caller
//! that finds it free takes it with one compare-exchange and makes its
//! own exchange; one that finds it held queues its request with a reply
//! slot of its own for the thread that owns the bridge, which serves
//! every queued request in turn. Two callers therefore cannot interleave
//! lines, which is what the protocol needs, no thread waits for the pipe
//! itself, only for its own response, and an uncontended call makes no
//! thread hand-off. Throughput-wise the bridge is single-flight either
//! way, which matches JAX's actual TPU launch semantics (per-device).

#![allow(clippy::missing_errors_doc)]

use std::borrow::Cow;
use std::cell::UnsafeCell;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering, fence};
use std::thread::{JoinHandle, Thread};

use serde::{Deserialize, Serialize};

use crate::backend::{
    Backend, BackendCapabilities, BackendError, DispatchBackend, KernelArg, KernelHandle,
};
use crate::sched::injector::{Injector, InjectorSteal};
use crate::sched::spare_threads;

/// Embedded Python bridge script. Compile-time `include_str!` so the
/// crate ships as a single artifact (no external file dependency at
/// runtime).
const BRIDGE_PY: &str = include_str!("tpu_jax_bridge.py");

/// Reference TPU backend that drives a Python-JAX child process.
pub struct TpuJaxBackend {
    device_id: u32,
    caps: BackendCapabilities,
    /// What the handshake reported. Fixed once the child has
    /// replied, so it is read without querying the bridge.
    devices: Vec<String>,
    /// The pipe, which thread holds it, and the requests queued for it.
    bridge: Arc<Bridge>,
    /// The owning thread, unparked when it is given the pipe.
    owner_thread: Thread,
    /// The owning thread, taken by `Drop`, which holds this
    /// exclusively and so needs nothing to guard it.
    owner: Option<JoinHandle<()>>,
}

/// The child and its pipes, used only by the thread the bridge's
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
    /// [`FREE`], [`CALLER`] or [`OWNER`]: the one thread that may use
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

// SAFETY: `state` is used only by the thread `pipe` names. A thread
// takes the pipe with a compare-exchange that acquires and gives it back
// with a store that releases, so no two threads touch `state` at once
// and each sees what the previous holder wrote.
unsafe impl Sync for Bridge {}

/// A serialized request: its line, and for a `call`, whose response has
/// arrays too, the bytes of its arrays.
struct Request {
    line: String,
    arrays: Option<Vec<u8>>,
}

impl Request {
    fn line(line: String) -> Self {
        Self { line, arrays: None }
    }
}

/// A response's line, and the bytes of the arrays after it.
struct Response {
    line: Vec<u8>,
    arrays: Vec<u8>,
}

/// One exchange for the owning thread: a serialized request and the
/// slot its response goes to.
struct BridgeRequest {
    request: Request,
    reply: Arc<Reply>,
}

/// Where the owning thread leaves one queued request's response, and the
/// thread waiting for it.
struct Reply {
    filled: AtomicBool,
    answer: UnsafeCell<Option<Result<Response, BackendError>>>,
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

    /// Leave the response and wake its waiter. Called once, by the thread
    /// holding the pipe.
    fn fill(&self, outcome: Result<Response, BackendError>) {
        // SAFETY: the one write, before the Release store the waiter
        // acquires.
        unsafe { *self.answer.get() = Some(outcome) };
        self.filled.store(true, Ordering::Release);
        self.waiter.unpark();
    }

    /// Park until the response is left, then take it.
    fn wait(&self) -> Result<Response, BackendError> {
        while !self.filled.load(Ordering::Acquire) {
            std::thread::park();
        }
        // SAFETY: `filled` was stored after the one write, and only this
        // thread reads.
        match unsafe { (*self.answer.get()).take() } {
            Some(answer) => answer,
            None => Err(BackendError::Launch(
                "the bridge marked a response left that was not there".into(),
            )),
        }
    }
}

impl Bridge {
    /// One exchange: made on this thread when the pipe is free, else
    /// queued for the owning thread and waited for.
    fn round_trip(&self, owner: &Thread, request: Request) -> Result<Response, BackendError> {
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
            let outcome = exchange(unsafe { &mut *self.state.get() }, &request);
            #[cfg(test)]
            self.direct.fetch_add(1, Ordering::Relaxed);
            self.release(owner);
            return outcome;
        }
        let reply = Arc::new(Reply::new());
        self.queue.push(BridgeRequest {
            request,
            reply: Arc::clone(&reply),
        });
        // Against the fence in `release`: either this thread finds the pipe
        // free and passes it to the owning thread, or the holder's release finds this
        // request queued and does.
        fence(Ordering::SeqCst);
        self.hand_over(owner);
        reply.wait()
    }

    /// Let the pipe go, and give it to the owning thread when a request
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
        let script_path = write_bridge_script().map_err(|error| {
            unavailable(device_id, &format!("the bridge's script could not be written: {error}"))
        })?;
        // The handshake runs on the constructing thread, before the
        // state moves and before any thread starts: a backend that
        // gets no reply to `ping` is not constructed, so the owning
        // thread never starts for one. It is also how an interpreter
        // is accepted, because starting one proves nothing.
        let (state, pong) =
            open_bridge(&script_path).map_err(|why| unavailable(device_id, &why))?;
        let devices = pong.devices;

        // A ring deep enough that callers pass on their requests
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
            .map_err(|error| {
                unavailable(device_id, &format!("the bridge's thread did not start: {error}"))
            })?;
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

    /// Run the kernel on arrays and return the arrays it returns.
    ///
    /// JAX calls the function with `count` first, as a dispatch does, and
    /// then with `args` in order. A function that returns an array or a
    /// number gives one array, and one that returns a tuple or a list gives
    /// one for each item.
    ///
    /// JAX uses 32-bit numbers by default. An array of 64-bit numbers is
    /// refused, unless the kernel's source turns them on with
    /// `jax.config.update("jax_enable_x64", True)`. One 64-bit number is
    /// passed as a number of Python, which takes the type of the array that
    /// the function combines it with.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use flynnel::DispatchBackend;
    /// use flynnel::backend::tpu_jax::{JaxArray, TpuJaxBackend};
    ///
    /// let jax = TpuJaxBackend::new()?;
    /// let source = "def scale(count, numbers, factor): return numbers * factor";
    /// let scale = jax.register_kernel("scale", source.as_bytes())?;
    /// let args = [JaxArray::from_slice(&[1.0f32, 2.0, 3.0]), JaxArray::from_number(2.5f32)];
    /// let results = jax.call(scale, 3, &args)?;
    /// assert_eq!(results[0].to_vec::<f32>()?, [2.5, 5.0, 7.5]);
    /// # Ok::<(), flynnel::BackendError>(())
    /// ```
    pub fn call(
        &self,
        handle: KernelHandle,
        count: u32,
        args: &[JaxArray],
    ) -> Result<Vec<JaxArray>, BackendError> {
        let data: Vec<&[u8]> = args.iter().map(JaxArray::as_bytes).collect();
        let data = data.concat();
        let request = CallRequest {
            op: "call",
            handle: handle.0,
            count,
            arrays: args
                .iter()
                .map(|array| ArrayOut {
                    dtype: &array.dtype,
                    shape: &array.shape,
                    bytes: array.bytes.len(),
                })
                .collect(),
            bytes: data.len(),
        };
        let request = Request { line: to_line(&request)?, arrays: Some(data) };
        let response = self.bridge.round_trip(&self.owner_thread, request)?;
        let described: CallResponse = parse(&response.line)?;
        if !described.ok {
            return Err(BackendError::Launch(match described.error {
                Some(why) => why,
                None => "the call failed, and the bridge gave no reason".into(),
            }));
        }
        let mut start = 0;
        described
            .arrays
            .into_iter()
            .map(|array| {
                let end = start + array.bytes;
                let bytes = response.arrays.get(start..end).ok_or_else(|| {
                    BackendError::Launch(format!(
                        "the response describes {end} bytes of arrays and has {}",
                        response.arrays.len()
                    ))
                })?;
                start = end;
                Ok(JaxArray {
                    dtype: Cow::Owned(array.dtype),
                    shape: array.shape,
                    bytes: bytes.to_vec(),
                })
            })
            .collect()
    }
}

mod number {
    /// The conversions between a slice of numbers and an array's bytes.
    pub trait Number: Sized {
        fn to_bytes(numbers: &[Self]) -> Vec<u8>;
        fn from_bytes(bytes: &[u8]) -> Vec<Self>;
    }
}

/// A number type that a JAX array and a Rust slice can both hold: the
/// integers of 8 to 64 bits, `f32`, `f64` and `bool`.
pub trait JaxNumber: Copy + number::Number {
    /// The type's name in JAX, such as `float32`.
    const DTYPE: &'static str;
}

macro_rules! jax_numbers {
    ($($number:ty => $name:literal),+ $(,)?) => {$(
        impl JaxNumber for $number {
            const DTYPE: &'static str = $name;
        }

        impl number::Number for $number {
            fn to_bytes(numbers: &[Self]) -> Vec<u8> {
                let mut bytes = vec![0; size_of_val(numbers)];
                for (slot, number) in bytes.as_chunks_mut().0.iter_mut().zip(numbers) {
                    *slot = number.to_le_bytes();
                }
                bytes
            }

            fn from_bytes(bytes: &[u8]) -> Vec<Self> {
                bytes.as_chunks().0.iter().map(|b| Self::from_le_bytes(*b)).collect()
            }
        }
    )+};
}

jax_numbers! {
    f32 => "float32",
    f64 => "float64",
    i8 => "int8",
    i16 => "int16",
    i32 => "int32",
    i64 => "int64",
    u8 => "uint8",
    u16 => "uint16",
    u32 => "uint32",
    u64 => "uint64",
}

impl JaxNumber for bool {
    const DTYPE: &'static str = "bool";
}

impl number::Number for bool {
    fn to_bytes(numbers: &[Self]) -> Vec<u8> {
        numbers.iter().map(|&number| u8::from(number)).collect()
    }

    fn from_bytes(bytes: &[u8]) -> Vec<Self> {
        bytes.iter().map(|&byte| byte != 0).collect()
    }
}

/// An array of numbers, or one number, that a JAX kernel takes or
/// returns: the type of the numbers, the shape, and the numbers row by
/// row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JaxArray {
    dtype: Cow<'static, str>,
    shape: Vec<usize>,
    /// The numbers row by row, little-endian.
    bytes: Vec<u8>,
}

impl JaxArray {
    /// An array with one dimension.
    pub fn from_slice<T: JaxNumber>(numbers: &[T]) -> Self {
        Self {
            dtype: Cow::Borrowed(T::DTYPE),
            shape: vec![numbers.len()],
            bytes: T::to_bytes(numbers),
        }
    }

    /// An array of `shape` that holds `numbers` row by row. Refused when
    /// the shape has room for more or fewer numbers.
    pub fn with_shape<T: JaxNumber>(numbers: &[T], shape: &[usize]) -> Result<Self, BackendError> {
        let room: usize = shape.iter().product();
        if room != numbers.len() {
            return Err(BackendError::Memory(format!(
                "an array of shape {shape:?} holds {room} numbers, not {}",
                numbers.len()
            )));
        }
        Ok(Self { shape: shape.to_vec(), ..Self::from_slice(numbers) })
    }

    /// One number, which JAX treats as an array without dimensions.
    pub fn from_number<T: JaxNumber>(number: T) -> Self {
        Self { shape: Vec::new(), ..Self::from_slice(&[number]) }
    }

    /// An array of `shape` from the bytes of its numbers row by row,
    /// little-endian. `dtype` is the name of their type in JAX. This is the
    /// way to pass a type that has no [`JaxNumber`], such as `bfloat16`, and
    /// numbers whose type a program finds out only while it runs. An empty
    /// `shape` is one number.
    ///
    /// Refused when the bytes are not a whole number of bytes for each
    /// number of the shape. JAX refuses a `dtype` it does not have when a
    /// kernel is called.
    pub fn from_bytes(dtype: &str, shape: &[usize], bytes: Vec<u8>) -> Result<Self, BackendError> {
        let room: usize = shape.iter().product();
        let fits = match room {
            0 => bytes.is_empty(),
            _ => !bytes.is_empty() && bytes.len().is_multiple_of(room),
        };
        if !fits {
            return Err(BackendError::Memory(format!(
                "an array of shape {shape:?} holds {room} numbers, which {} bytes do not fill",
                bytes.len()
            )));
        }
        Ok(Self { dtype: Cow::Owned(dtype.into()), shape: shape.to_vec(), bytes })
    }

    /// The type of the numbers, by its name in JAX, such as `float32`.
    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    /// The length of each dimension, empty for one number.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The numbers row by row. Refused when they are of another type than
    /// `T`.
    pub fn to_vec<T: JaxNumber>(&self) -> Result<Vec<T>, BackendError> {
        if self.dtype != T::DTYPE {
            return Err(BackendError::Memory(format!(
                "the array holds {} numbers, not {}",
                self.dtype,
                T::DTYPE
            )));
        }
        Ok(T::from_bytes(&self.bytes))
    }

    /// The bytes of the numbers row by row, little-endian. The way to read
    /// a type that has no [`JaxNumber`], such as `bfloat16`.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// The thread that owns the bridge: parked until it is given the pipe,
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
            while let InjectorSteal::Success(BridgeRequest { request, reply }) = bridge.queue.steal() {
                let outcome = exchange(state, &request);
                if Arc::strong_count(&reply) == 1 {
                    // The caller stopped waiting before its response arrived.
                    // The exchange itself completed, so the pipe is still
                    // in step; what is lost is one response nobody wants.
                    REPLIES_UNCLAIMED.fetch_add(1, Ordering::Relaxed);
                }
                reply.fill(outcome);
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
/// thread is the only one that can still get to the child.
fn shut_down(state: &mut BridgeState) {
    let farewell = serde_json::json!({"op": "shutdown"});
    match writeln!(state.stdin, "{farewell}") {
        Ok(()) => {}
        // The child is already gone, which is the common way to get to
        // this line and needs no handling beyond not waiting for a reply.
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
        // get to the child, and the shutdown below has happened before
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
        // A closure is host code, so it runs on this computer's
        // processors. Work for the device goes through `call` and
        // `dispatch_kernel`.
        spare_threads::for_each_index(count, work);
    }

    fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
        spare_threads::run(work);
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

#[derive(Serialize)]
struct CallRequest<'a> {
    op: &'a str,
    handle: u64,
    count: u32,
    arrays: Vec<ArrayOut<'a>>,
    /// The bytes of all the arrays, which follow the line.
    bytes: usize,
}

#[derive(Serialize)]
struct ArrayOut<'a> {
    dtype: &'a str,
    shape: &'a [usize],
    bytes: usize,
}

#[derive(Deserialize)]
struct CallResponse {
    ok: bool,
    #[serde(default)]
    arrays: Vec<ArrayIn>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct ArrayIn {
    dtype: String,
    shape: Vec<usize>,
    bytes: usize,
}

/// How many bytes of arrays follow a response's line.
#[derive(Deserialize)]
struct BytesAfter {
    #[serde(default)]
    bytes: usize,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Write the bridge script to a file of this backend's own, so that a
/// backend dropped while another starts does not remove the other's.
fn write_bridge_script() -> std::io::Result<PathBuf> {
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let mut path = std::env::temp_dir();
    let pid = std::process::id();
    let nth = WRITTEN.fetch_add(1, Ordering::Relaxed);
    path.push(format!("flynnel_tpu_jax_bridge_{pid}_{nth}.py"));
    std::fs::write(&path, BRIDGE_PY)?;
    Ok(path)
}

/// Start the bridge on the first interpreter that replies to `ping`.
///
/// Starting is not the test. Windows ships an execution alias named
/// `python3` that starts, says where Python can be installed and
/// exits, so a spawn that succeeds says nothing about whether an
/// interpreter is there, and a host with that alias beside a real
/// `python` has the working one second in this list. The handshake is
/// the test, and an interpreter that fails it is reaped and the next
/// one tried. When none passes, the error is the reason of each.
fn open_bridge(script_path: &Path) -> Result<(BridgeState, PingResponse), String> {
    let mut refused = Vec::new();
    for interpreter in ["python3", "python"] {
        match start_on(interpreter, script_path) {
            Ok(opened) => return Ok(opened),
            Err(why) => refused.push(format!("{interpreter}: {why}")),
        }
    }
    match std::fs::remove_file(script_path) {
        Ok(()) => {}
        // No interpreter got as far as owning the script, so nothing
        // else will remove it, and a temp directory that has already
        // been swept is the ordinary way to get to this.
        Err(absent) => drop(absent),
    }
    Err(format!("no Python with JAX on PATH: {}", refused.join("; ")))
}

/// The bridge on `interpreter`, or why it cannot run there.
fn start_on(
    interpreter: &str,
    script_path: &Path,
) -> Result<(BridgeState, PingResponse), String> {
    let mut command = Command::new(interpreter);
    command
        .arg(script_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    // On Windows, the folder of this program is searched before `PATH` unless
    // the child's `PATH` is set explicitly. In a Python program that folder has
    // a `python` of its own.
    if let Some(path) = std::env::var_os("PATH") {
        command.env("PATH", path);
    }
    let mut child = command.spawn().map_err(|absent| absent.to_string())?;
    let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        reap(interpreter, child);
        return Err("it started without both pipes".into());
    };
    let mut state = BridgeState {
        child: Some(child),
        stdin,
        stdout: BufReader::new(stdout),
        script_path: script_path.to_path_buf(),
        devices: Vec::new(),
    };
    match ping_handshake(&mut state) {
        Ok(pong) => {
            state.devices = pong.devices.clone();
            Ok((state, pong))
        }
        Err(why) => {
            if let Some(child) = state.child.take() {
                reap(interpreter, child);
            }
            Err(why)
        }
    }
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

/// The devices JAX reports, or why the bridge cannot run a kernel.
fn ping_handshake(state: &mut BridgeState) -> Result<PingResponse, String> {
    let pong: PingResponse = to_line(&PingRequest { op: "ping" })
        .and_then(|ping| exchange(state, &Request::line(ping)))
        .and_then(|response| parse(&response.line))
        .map_err(|error| match error {
            BackendError::Launch(why) => why,
            other => other.to_string(),
        })?;
    if !pong.ok {
        return Err(match pong.error {
            Some(why) => why,
            None => "the bridge refused the ping and gave no reason".into(),
        });
    }
    if pong.devices.is_empty() {
        return Err("JAX reports no device".into());
    }
    Ok(pong)
}

/// How every response starts. Anything else in the pipe is what a kernel
/// printed.
const RESPONSE_START: &[u8] = b"{\"ok\"";

/// One request out and one response back, performed by whichever
/// thread holds the pipe.
fn exchange(state: &mut BridgeState, request: &Request) -> Result<Response, BackendError> {
    writeln!(state.stdin, "{}", request.line)
        .map_err(|e| BackendError::Launch(format!("stdin write: {e}")))?;
    if let Some(arrays) = &request.arrays {
        state
            .stdin
            .write_all(arrays)
            .map_err(|e| BackendError::Launch(format!("stdin write: {e}")))?;
    }
    state
        .stdin
        .flush()
        .map_err(|e| BackendError::Launch(format!("stdin flush: {e}")))?;
    let line = response_line(&mut state.stdout)?;
    let mut arrays = Vec::new();
    if request.arrays.is_some() {
        let after: BytesAfter = parse(&line)?;
        arrays.resize(after.bytes, 0);
        state
            .stdout
            .read_exact(&mut arrays)
            .map_err(|e| BackendError::Launch(format!("stdout read: {e}")))?;
    }
    Ok(Response { line, arrays })
}

/// The next response's line. What a kernel printed before it is written
/// as a notice.
fn response_line(stdout: &mut impl BufRead) -> Result<Vec<u8>, BackendError> {
    let mut line = Vec::new();
    loop {
        let read = stdout
            .read_until(b'\n', &mut line)
            .map_err(|e| BackendError::Launch(format!("stdout read: {e}")))?;
        if read == 0 {
            return Err(BackendError::Launch("the bridge process ended without a response".into()));
        }
        let start = line
            .windows(RESPONSE_START.len())
            .position(|bytes| bytes == RESPONSE_START);
        if start == Some(0) {
            return Ok(line);
        }
        let printed: Vec<u8> = match start {
            Some(start) => line.drain(..start).collect(),
            None => std::mem::take(&mut line),
        };
        notice!(
            "[flynnel::tpu_jax] a kernel printed: {}",
            String::from_utf8_lossy(&printed).trim_end()
        );
        if start.is_some() {
            return Ok(line);
        }
    }
}

/// `message` as the one line the bridge reads.
fn to_line(message: &impl Serialize) -> Result<String, BackendError> {
    serde_json::to_string(message)
        .map_err(|e| BackendError::Launch(format!("request serialize: {e}")))
}

/// A response's line as the message it is.
fn parse<Resp: for<'de> Deserialize<'de>>(line: &[u8]) -> Result<Resp, BackendError> {
    serde_json::from_slice(line).map_err(|e| {
        BackendError::Launch(format!(
            "response parse `{}`: {e}",
            String::from_utf8_lossy(line).trim_end()
        ))
    })
}

/// One request through the bridge and its parsed response: exchanged on
/// this thread when the pipe is free, else by the owning thread while
/// this one waits on a reply slot of its own.
fn transact<Req, Resp>(bridge: &Bridge, owner: &Thread, req: &Req) -> Result<Resp, BackendError>
where
    Req: Serialize,
    Resp: for<'de> Deserialize<'de>,
{
    parse(&bridge.round_trip(owner, Request::line(to_line(req)?))?.line)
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

/// The error of a backend that could not start. The variant has no text, so
/// `why` is raised as a note.
fn unavailable(device_id: u32, why: &str) -> BackendError {
    notice!("[flynnel::tpu_jax] {why}");
    BackendError::DeviceUnavailable(Backend::Tpu { device_id })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn construction_matches_python_jax_availability() {
        let (res, notes) = crate::notice::raised_during(TpuJaxBackend::new);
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
                assert!(
                    notes.iter().any(|note| note.contains("no Python with JAX on PATH: python3: ")),
                    "no note gives the reason: {notes:?}"
                );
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

    /// The line `EchoBridge::start` sends to check whether a child echoes.
    const PROBE: &str = "{\"ok\":\"probe\"}";

    /// The line of a response, without its line break.
    fn text(response: &Response) -> String {
        String::from_utf8_lossy(&response.line).trim_end().to_string()
    }

    /// A bridge around an echo child with its owning thread running, so
    /// the transport is tested without JAX. An echo replies to each line with
    /// that line and the bytes the line describes, so a caller that gets back
    /// exactly what it sent had its own exchange and no other caller's. For a
    /// line with a `print` key it writes that text first, as a kernel that
    /// prints does.
    struct EchoBridge {
        bridge: Arc<Bridge>,
        owner_thread: Thread,
        owner: Option<JoinHandle<()>>,
    }

    impl EchoBridge {
        /// On the first interpreter that echoes the probe, or `None` when
        /// none on `PATH` does.
        fn start() -> Option<Self> {
            const ECHO: &str = "import json, sys\n\
                                source, out = sys.stdin.buffer, sys.stdout.buffer\n\
                                for line in source:\n    \
                                    request = json.loads(line)\n    \
                                    out.write(request.get('print', '').encode())\n    \
                                    out.write(line + source.read(request.get('bytes', 0)))\n    \
                                    out.flush()\n";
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
                let refused = match exchange(&mut state, &Request::line(PROBE.to_string())) {
                    Ok(back) if text(&back) == PROBE => None,
                    Ok(other) => Some(format!("replied {:?}", text(&other))),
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
            let body = format!("{{\"ok\":{i}}}");
            let back = echo
                .bridge
                .round_trip(&echo.owner_thread, Request::line(body.clone()))
                .expect("the echo replies");
            assert_eq!(text(&back), body);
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
        let body = "{\"ok\":\"queued\"}";
        let queued =
            std::thread::spawn(move || bridge.round_trip(&owner, Request::line(body.to_string())));
        while echo.bridge.queue.is_empty() {
            std::thread::yield_now();
        }
        // Letting the pipe go gives it to the owning thread, which serves
        // the queued request.
        echo.bridge.release(&echo.owner_thread);
        let back = queued
            .join()
            .expect("the queued caller")
            .expect("the echo replies");
        assert_eq!(text(&back), body);
        assert_eq!(
            echo.bridge.direct.load(Ordering::Relaxed),
            0,
            "the call queued rather than taking the pipe"
        );
    }

    #[test]
    fn concurrent_callers_each_get_their_own_reply() {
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
                        // Every other call has arrays, of a length of its own.
                        let has_arrays = i % 2 == 1;
                        let sent = vec![t as u8; if has_arrays { i * 50 + t } else { 0 }];
                        let body = format!("{{\"ok\":{t},\"i\":{i},\"bytes\":{}}}", sent.len());
                        let arrays = has_arrays.then(|| sent.clone());
                        let request = Request { line: body.clone(), arrays };
                        let back = bridge.round_trip(owner, request).expect("the echo replies");
                        assert_eq!(text(&back), body, "a caller got another caller's reply");
                        assert_eq!(back.arrays, sent, "a caller got another caller's arrays");
                    }
                });
            }
        });
        assert!(echo.bridge.queue.is_empty(), "every queued request was served");
    }

    #[test]
    fn what_a_kernel_prints_is_not_read_as_a_response() {
        let Some(echo) = EchoBridge::start() else {
            return;
        };
        for printed in ["two\\nlines\\n", "no line break", "{\\\"braces\\\": 1}\\n"] {
            let body = format!("{{\"ok\":true,\"print\":\"{printed}\",\"bytes\":3}}");
            let request = Request { line: body.clone(), arrays: Some(vec![7, 8, 9]) };
            let back = echo.bridge.round_trip(&echo.owner_thread, request).expect("a reply");
            assert_eq!(text(&back), body, "after {printed:?}");
            assert_eq!(back.arrays, [7, 8, 9], "after {printed:?}");
        }
    }

    #[test]
    fn an_interpreter_that_cannot_run_the_bridge_gives_the_reason() {
        let absent = Path::new("flynnel-no-such-script.py");
        match start_on("flynnel-no-such-interpreter", absent) {
            Err(why) => assert!(!why.is_empty()),
            Ok(_) => panic!("an interpreter that is not there ran the bridge"),
        }
        // An interpreter without the script ends before it responds, as the
        // Windows alias of `python3` does. A computer without Python takes
        // the branch above instead.
        match start_on("python", absent) {
            Err(why) => assert!(!why.is_empty()),
            Ok(_) => panic!("a missing script replied to the ping"),
        }
    }

    #[test]
    fn a_bridge_process_that_ended_is_an_error_and_not_an_empty_response() {
        let mut nothing: &[u8] = b"";
        assert!(matches!(response_line(&mut nothing), Err(BackendError::Launch(_))));
        let mut only_printed: &[u8] = b"a kernel printed this and the process ended\n";
        assert!(matches!(response_line(&mut only_printed), Err(BackendError::Launch(_))));
    }

    #[test]
    fn an_array_gives_back_the_numbers_it_was_made_from() {
        let table = JaxArray::with_shape(&[1i16, -2, 3, -4, 5, -6], &[2, 3]).expect("six numbers");
        assert_eq!((table.dtype(), table.shape()), ("int16", &[2, 3][..]));
        assert_eq!(table.to_vec::<i16>().expect("int16"), [1, -2, 3, -4, 5, -6]);
        assert_eq!(table.as_bytes()[..4], [1, 0, 0xFE, 0xFF]);

        let one = JaxArray::from_number(2.5f64);
        assert_eq!((one.dtype(), one.shape()), ("float64", &[][..]));
        assert_eq!(one.to_vec::<f64>().expect("float64"), [2.5]);
        let flags = JaxArray::from_slice(&[true, false, true]);
        assert_eq!(flags.to_vec::<bool>().expect("bool"), [true, false, true]);
        assert_eq!(JaxArray::from_slice::<u8>(&[]).shape(), [0]);

        let wrong = table.to_vec::<f32>().expect_err("the numbers are int16").to_string();
        assert!(wrong.contains("holds int16 numbers, not float32"), "{wrong}");
        let short = JaxArray::with_shape(&[1.0f32], &[2, 3]).expect_err("six numbers are missing");
        assert!(short.to_string().contains("holds 6 numbers, not 1"), "{short}");
    }

    #[test]
    fn an_array_from_bytes_has_whole_numbers() {
        let table = JaxArray::with_shape(&[1i16, -2, 3, -4, 5, -6], &[2, 3]).expect("six numbers");
        let bytes = table.as_bytes().to_vec();
        assert_eq!(JaxArray::from_bytes("int16", &[2, 3], bytes).expect("six numbers"), table);
        assert!(JaxArray::from_bytes("bfloat16", &[], vec![0; 2]).is_ok(), "one number");
        assert!(JaxArray::from_bytes("bfloat16", &[0, 3], Vec::new()).is_ok(), "no numbers");
        for (shape, bytes) in [(&[2][..], 3), (&[2], 0), (&[0], 1), (&[], 0)] {
            let refused = JaxArray::from_bytes("bfloat16", shape, vec![0; bytes]);
            assert!(refused.is_err(), "{bytes} bytes for the shape {shape:?}");
        }
    }

    /// The backend, or `None` with a line saying that no Python with JAX is
    /// on `PATH`.
    fn jax() -> Option<TpuJaxBackend> {
        match TpuJaxBackend::new() {
            Ok(jax) => Some(jax),
            Err(missing) => {
                eprintln!("tpu_jax: skipped, no Python with JAX on PATH: {missing}");
                None
            }
        }
    }

    #[test]
    fn a_kernel_returns_its_arrays() {
        let Some(jax) = jax() else { return };
        let register = |name: &str, source: &str| {
            jax.register_kernel(name, source.as_bytes()).expect("the kernel compiles")
        };
        let numbers = JaxArray::from_slice(&[1.0f32, 2.0, 3.0]);
        let scale = register("scale", "def scale(count, numbers, factor): return numbers * factor");
        let args = [numbers.clone(), JaxArray::from_number(2.5f32)];
        assert_eq!(
            jax.call(scale, 3, &args).expect("a call"),
            [JaxArray::from_slice(&[2.5f32, 5.0, 7.5])]
        );

        // Two results of different types and shapes, and `count` as a length.
        let two = register(
            "two",
            "def two(count, table):\n    return table.sum(axis=0), jnp.arange(count) > 1",
        );
        let table = JaxArray::with_shape(&[1i32, 2, 3, 4, 5, 6], &[2, 3]).expect("six numbers");
        assert_eq!(
            jax.call(two, 4, &[table]).expect("a call"),
            [
                JaxArray::from_slice(&[5i32, 7, 9]),
                JaxArray::from_slice(&[false, false, true, true])
            ]
        );
        let total = register("total", "def total(count, numbers): return numbers.sum()");
        assert_eq!(
            jax.call(total, 0, std::slice::from_ref(&numbers)).expect("a call"),
            [JaxArray::from_number(6.0f32)]
        );
        let none = register("none", "def none(count): return None");
        assert_eq!(jax.call(none, 0, &[]).expect("a call"), []);
        let half = register("half", "def half(count, a): return a.astype(jnp.bfloat16)");
        let half = &jax.call(half, 0, &[JaxArray::from_number(1.0f32)]).expect("a call")[0];
        assert_eq!((half.dtype(), half.as_bytes()), ("bfloat16", &[0x80, 0x3F][..]));
        let wider = register("wider", "def wider(count, a): return a.astype(jnp.float32)");
        let of_type = |dtype: &str| {
            JaxArray::from_bytes(dtype, &[2], vec![0x80, 0x3F, 0x00, 0x40]).expect("two numbers")
        };
        assert_eq!(
            jax.call(wider, 0, &[of_type("bfloat16")]).expect("a call"),
            [JaxArray::from_slice(&[1.0f32, 2.0])]
        );
        match jax.call(wider, 0, &[of_type("float17")]) {
            Err(BackendError::Launch(why)) => assert!(why.contains("float17"), "{why}"),
            other => panic!("a type JAX does not have gave {other:?}"),
        }

        // A kernel that prints, and one that fails, leave the next call its
        // own response.
        let loud = register(
            "loud",
            "def loud(count, numbers):\n    print('compiling')\n    return -numbers",
        );
        assert_eq!(
            jax.call(loud, 0, std::slice::from_ref(&numbers)).expect("a call"),
            [JaxArray::from_slice(&[-1.0f32, -2.0, -3.0])]
        );
        let bad = register("bad", "def bad(count, a, b): return a @ b");
        let shapes = [numbers.clone(), JaxArray::from_slice(&[1.0f32; 5])];
        match jax.call(bad, 0, &shapes) {
            Err(BackendError::Launch(why)) => assert!(why.contains("TypeError"), "{why}"),
            other => panic!("shapes that do not fit gave {other:?}"),
        }
        assert_eq!(jax.call(scale, 3, &args).expect("a call").len(), 1);

        // One 64-bit number takes the type of the array beside it. An array
        // of them is refused rather than rounded to 32 bits.
        let factor = [numbers.clone(), JaxArray::from_number(2.5f64)];
        assert_eq!(
            jax.call(scale, 3, &factor).expect("a call"),
            [JaxArray::from_slice(&[2.5f32, 5.0, 7.5])]
        );
        let wide = [JaxArray::from_slice(&[0.1f64]), JaxArray::from_number(1.0f64)];
        match jax.call(scale, 1, &wide) {
            Err(BackendError::Launch(why)) => assert!(why.contains("jax_enable_x64"), "{why}"),
            other => panic!("float64 with 32-bit JAX gave {other:?}"),
        }
        let exact = register(
            "exact",
            "jax.config.update('jax_enable_x64', True)\ndef exact(count, a): return a + a",
        );
        assert_eq!(
            jax.call(exact, 1, &[JaxArray::from_slice(&[0.1f64])]).expect("a call"),
            [JaxArray::from_slice(&[0.2f64])]
        );
        assert!(matches!(jax.call(KernelHandle(999), 0, &[]), Err(BackendError::Launch(_))));
    }
}
