//! The wgpu reference backend (`wgpu-reference`): compute on a GPU wgpu
//! opens through Vulkan, Metal, Direct3D 12 or OpenGL ES, as
//! [`Backend::Wgpu`].
//!
//! [`adapters`] lists the process's adapters once, on the first thread
//! that asks. A thread that asks while that list is being made is answered
//! at once with [`BackendError::DeviceUnavailable`], never with a second
//! list and never by waiting: NVIDIA's Vulkan driver faults when two
//! threads query one instance's adapters at once, and libglvnd's EGL
//! initializer is not safe on two threads at once. Without `WGPU_BACKEND`
//! the list covers Vulkan and Direct3D 12 on Windows, where a thread that
//! has used OpenGL deadlocks NVIDIA's driver if it exits while another
//! thread opens or closes a device, and Vulkan, Metal and OpenGL ES
//! elsewhere. On Windows `psapi.dll` and `dbghelp.dll` are loaded from
//! System32 before the first instance and kept: NVIDIA's driver loads and
//! frees both under a lock of its own each time it makes an instance or a
//! device.
//!
//! [`WgpuBackend::open`] opens the adapter at a position in that list with
//! every feature it has, wgpu's experimental ones aside, and every limit at
//! the adapter's own maximum. An error the device raises outside any call
//! is returned by the backend's next call, and once the device is lost
//! every call returns [`BackendError::DeviceUnavailable`]. Direct3D 12 makes
//! one device per adapter in a process, so every wgpu device on WARP, its
//! software adapter, is a queue of that one device, and WARP faults when two
//! of its queues run work at once. One backend holds WARP at a time, and
//! opening it again while that backend lives gets
//! [`BackendError::DeviceUnavailable`].
//!
//! A kernel is WGSL text or SPIR-V, told apart by SPIR-V's magic number,
//! and its entry point is the name it is registered under. Its arguments
//! are the buffers and immediate data that entry point uses, so a module
//! can hold entry points with bindings of their own. [`DispatchBackend`]'s
//! launches take them by position: each buffer argument (a [`WgpuBuffer`]
//! as [`KernelArg::Buffer`], or a [`KernelArg::HostSlice`] copied to the
//! device for the launch) fills the next storage or uniform binding in
//! group, then binding order, and the scalar arguments fill its immediate
//! data (`var<immediate>`) in order, each at its own size and alignment. A
//! launch of `count` work items dispatches `count` divided by the
//! workgroup's x size, rounded up.
//!
//! [`WgpuBackend::launch`] and [`WgpuBackend::launch_sync`] take them by
//! name: a [`Launch`] gives each binding's resource by variable name or
//! `group:binding`, a workgroup count in up to three dimensions
//! ([`LaunchSize`]) and the immediate data as bytes, and can ask how long
//! the device spent. [`WgpuBackend::binding_info`] lists what a kernel
//! declares. Every buffer binds with an explicit size, so `arrayLength`
//! counts what was given.
//!
//! [`DispatchBackend::dispatch_kernel`] and [`WgpuBackend::launch`] return
//! once the work is on its way. They submit on the calling thread, or, when
//! the device's measured submit cost is above a cold thread hop, hand the
//! work to a submission thread of the backend's ([`SubmitMode`]); either way
//! launches reach the queue in the order they were made.
//! [`DispatchBackend::dispatch_kernel_sync`] and [`WgpuBackend::launch_sync`]
//! submit on the calling thread and wait, with no timeout, for the work to
//! finish. On an OpenGL ES device wgpu's own wait
//! can return before a compute dispatch finishes, and a read through wgpu's
//! mapping waits about 170 ms whatever its size (measured on a Mali-T820).
//! There the backend makes its buffers as GL buffers itself, reads them
//! with the driver's own glMapBufferRange, and ends a synchronous dispatch
//! with glFinish.

use std::borrow::Cow;
use std::future::Future;
use std::num::{NonZeroU32, NonZeroU64};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, Ordering};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use glow::HasContext;

use crate::backend::number::{bytes_of, fill};
use crate::backend::{
    Backend, BackendCapabilities, BackendError, DeviceArg, DispatchBackend, KernelArg,
    KernelHandle, Number,
};
use crate::sched::set_once::ClaimOnce;
use crate::sched::spare_threads;

/// Kernels one backend can register, as [`crate::backend::cuda`] holds
/// them: a registration is a startup act per distinct kernel source, and
/// the table costs one pointer per slot whether or not it is used.
const MAX_KERNELS: usize = 1024;

/// SPIR-V's magic number, the first word of every SPIR-V module.
const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Samples of the empty dispatch whose median is the backend's launch
/// latency, after one more that warms the pipeline.
const LATENCY_SAMPLES: usize = 16;

/// The upload whose median of three is the backend's host-to-device rate.
const UPLOAD_PROBE_BYTES: usize = 1 << 20;

/// Samples of a parked thread's wake whose median is the cold hop a
/// submission thread would add.
const HOP_SAMPLES: usize = 8;

/// How long a parked thread sits before each sample of its wake.
const HOP_PARKED: Duration = Duration::from_millis(1);

/// How long either side of a handover keeps looking for the other before it
/// sleeps. A sleeping thread is woken by the operating system, which takes
/// tens of microseconds, and the next launch usually comes sooner than that.
const LOOK: Duration = Duration::from_micros(50);

/// The process's wgpu instance and the adapters it listed.
struct AdapterList {
    _instance: ::wgpu::Instance,
    adapters: Vec<::wgpu::Adapter>,
}

static ADAPTERS: ClaimOnce<AdapterList> = ClaimOnce::new();

/// Identifies the backend a [`WgpuBuffer`] belongs to.
static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

/// Whether a live backend holds WARP.
static WARP_HELD: AtomicBool = AtomicBool::new(false);

/// A backend's hold on WARP, released when dropped.
struct WarpHold;

impl WarpHold {
    /// The hold, or `None` while another backend has it. A refused take makes
    /// no `WarpHold`, whose drop would release the other backend's hold.
    fn take() -> Option<Self> {
        if WARP_HELD.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            Some(WarpHold)
        } else {
            None
        }
    }
}

impl Drop for WarpHold {
    fn drop(&mut self) {
        WARP_HELD.store(false, Ordering::Release);
    }
}

/// Whether `info` is WARP, Direct3D 12's software adapter.
fn is_warp(info: &::wgpu::AdapterInfo) -> bool {
    info.backend == ::wgpu::Backend::Dx12 && info.device_type == ::wgpu::DeviceType::Cpu
}

/// The process's wgpu adapters, in the order [`WgpuBackend::open`] takes a
/// position in. Listed once, on the first thread that asks; a thread that
/// asks while the list is being made gets
/// [`BackendError::DeviceUnavailable`] at once.
pub fn adapters() -> Result<&'static [::wgpu::Adapter], BackendError> {
    match ADAPTERS.get_or_claim(list_adapters) {
        Some(list) => Ok(&list.adapters),
        None => {
            notice!("[flynnel::wgpu] another thread is listing the adapters, so this call goes on without them");
            Err(BackendError::DeviceUnavailable(Backend::Wgpu { device_id: 0 }))
        }
    }
}

fn list_adapters() -> AdapterList {
    #[cfg(windows)]
    preload_driver_helpers();
    let mut desc = ::wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    if std::env::var_os("WGPU_BACKEND").is_none() {
        desc.backends = default_backends();
    }
    let backends = desc.backends;
    let instance = ::wgpu::Instance::new(desc);
    let adapters = block_on(instance.enumerate_adapters(backends));
    AdapterList { _instance: instance, adapters }
}

fn default_backends() -> ::wgpu::Backends {
    if cfg!(windows) {
        ::wgpu::Backends::VULKAN | ::wgpu::Backends::DX12
    } else {
        ::wgpu::Backends::VULKAN | ::wgpu::Backends::METAL | ::wgpu::Backends::GL
    }
}

/// Loads `psapi.dll` and `dbghelp.dll` from System32 for the life of the
/// process, so NVIDIA's driver finds both already loaded.
#[cfg(windows)]
fn preload_driver_helpers() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(
            name: *const u16,
            file: *mut core::ffi::c_void,
            flags: u32,
        ) -> *mut core::ffi::c_void;
    }
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    for name in ["psapi.dll", "dbghelp.dll"] {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 name, and the module
        // stays loaded because nothing frees the handle.
        let handle = unsafe {
            LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
        };
        if handle.is_null() {
            notice!(
                "[flynnel::wgpu] {name} did not load from System32 ({}), so NVIDIA's driver loads it itself",
                std::io::Error::last_os_error()
            );
        }
    }
}

/// Runs `future` to its end on this thread, parking while it is pending.
fn block_on<F: Future>(future: F) -> F::Output {
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}

struct Raised {
    message: String,
    next: *mut Raised,
}

/// Errors the device raised outside any call, taken whole by the next
/// call.
#[derive(Default)]
struct RaisedErrors {
    head: AtomicPtr<Raised>,
}

impl RaisedErrors {
    fn push(&self, message: String) {
        let node = Box::into_raw(Box::new(Raised { message, next: std::ptr::null_mut() }));
        let mut head = self.head.load(Ordering::Acquire);
        loop {
            // SAFETY: `node` is this thread's until the exchange publishes it.
            unsafe { (*node).next = head };
            match self.head.compare_exchange_weak(head, node, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_published) => return,
                Err(current) => head = current,
            }
        }
    }

    /// Every error raised since the last take, oldest first.
    fn take(&self) -> Vec<String> {
        let mut node = self.head.swap(std::ptr::null_mut(), Ordering::AcqRel);
        let mut out = Vec::new();
        while !node.is_null() {
            // SAFETY: the swap made this chain this thread's alone.
            let raised = unsafe { Box::from_raw(node) };
            node = raised.next;
            out.push(raised.message);
        }
        out.reverse();
        out
    }
}

impl Drop for RaisedErrors {
    fn drop(&mut self) {
        drop(self.take());
    }
}

/// What the device's callbacks report: errors raised outside a call, and
/// whether the device is lost.
#[derive(Default)]
struct Health {
    raised: RaisedErrors,
    lost: AtomicBool,
}

/// Device memory a [`WgpuBackend`] allocated ([`WgpuBackend::alloc`]),
/// passed to its kernels as [`KernelArg::Buffer`]. On an OpenGL ES device
/// it is a GL buffer the backend made, which its reads map directly.
pub struct WgpuBuffer {
    buffer: ::wgpu::Buffer,
    bytes: u64,
    gl_name: Option<NonZeroU32>,
    owner: u64,
    indirect: bool,
}

impl WgpuBuffer {
    /// The buffer's size in bytes.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl DeviceArg for WgpuBuffer {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl std::fmt::Debug for WgpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuBuffer")
            .field("bytes", &self.bytes)
            .field("gl", &self.gl_name.is_some())
            .finish()
    }
}

/// What a kernel declares for one binding its entry point uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindingInfo {
    /// The binding's variable name, empty when SPIR-V gives it none.
    pub name: String,
    /// Its `@group`.
    pub group: u32,
    /// Its `@binding`.
    pub binding: u32,
    /// Whether the kernel may write it: a storage buffer declared
    /// `read_write`.
    pub writable: bool,
    /// Whether it is a uniform buffer rather than a storage buffer.
    pub uniform: bool,
    /// The fewest bytes it binds: its type's size, with a runtime-sized
    /// array counted as one element.
    pub min_bytes: u64,
}

/// A resource for one binding of a [`Launch`].
#[derive(Clone, Copy, Debug)]
pub enum Binding<'a> {
    /// A whole buffer.
    Buffer(&'a WgpuBuffer),
    /// `size` bytes of a buffer from byte `offset`. The offset is a multiple
    /// of the device's offset alignment for the binding's kind
    /// ([`::wgpu::Limits::min_storage_buffer_offset_alignment`] or
    /// [`::wgpu::Limits::min_uniform_buffer_offset_alignment`]), and the size
    /// a nonzero multiple of 4.
    Range {
        /// The buffer.
        buffer: &'a WgpuBuffer,
        /// The first byte bound.
        offset: u64,
        /// The bytes bound.
        size: u64,
    },
    /// Bytes copied to the device for this launch. Zeros fill the copy to the
    /// binding's [`BindingInfo::min_bytes`], to a multiple of 4, and for a
    /// uniform to a multiple of 16; what the kernel writes to it is dropped
    /// with the copy.
    Host(&'a [u8]),
}

/// How many workgroups a [`Launch`] dispatches.
#[derive(Clone, Copy, Debug)]
pub enum LaunchSize<'a> {
    /// Workgroups in x, y and z.
    Workgroups([u32; 3]),
    /// Invocations in x, y and z, each divided by the kernel's workgroup
    /// size and rounded up.
    Invocations([u64; 3]),
    /// Workgroups in x, y and z that the device reads as three `u32` from
    /// byte `offset` of `buffer`, which [`WgpuBackend::alloc_indirect`] made.
    Indirect {
        /// The buffer holding the counts.
        buffer: &'a WgpuBuffer,
        /// The byte the counts start at, a multiple of 4.
        offset: u64,
    },
}

/// One launch of a registered kernel, for [`WgpuBackend::launch`] and
/// [`WgpuBackend::launch_sync`].
#[derive(Clone, Copy, Debug)]
pub struct Launch<'a> {
    /// Each binding's resource, by variable name or `group:binding`. Every
    /// binding the kernel uses takes exactly one.
    pub bindings: &'a [(&'a str, Binding<'a>)],
    /// How many workgroups it dispatches.
    pub size: LaunchSize<'a>,
    /// The immediate data the kernel reads, from its first byte and no longer
    /// than it declares; zeros fill the rest.
    pub immediates: &'a [u8],
    /// Whether to measure how long the device spent in the pass, which
    /// [`WgpuBackend::launch_sync`] can on a device with
    /// [`::wgpu::Features::TIMESTAMP_QUERY`].
    pub timed: bool,
}

/// What [`WgpuBackend::launch_sync`] did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaunchReport {
    /// The workgroups dispatched in x, y and z; all 0 for an indirect
    /// dispatch.
    pub workgroups: [u32; 3],
    /// Nanoseconds the device spent in the pass, when the launch asked and
    /// the device has [`::wgpu::Features::TIMESTAMP_QUERY`].
    pub device_ns: Option<f64>,
}

/// A registered kernel: its pipeline, one layout per bind group from 0 to
/// the highest it uses, the bindings its entry point uses in group, then
/// binding order, its workgroup size and the bytes of its immediate data.
struct Program {
    pipeline: ::wgpu::ComputePipeline,
    groups: Vec<::wgpu::BindGroupLayout>,
    bindings: Vec<BindingInfo>,
    workgroup_size: [u32; 3],
    immediate_bytes: u32,
}

/// The query set and resolve buffer of a timed launch.
struct Timing {
    set: ::wgpu::QuerySet,
    resolve: WgpuBuffer,
}

/// One launch's commands, the buffers made for its host bytes, which must
/// outlive the submit, and the workgroups it dispatches, all 0 for an
/// indirect dispatch.
struct Encoded {
    commands: ::wgpu::CommandBuffer,
    host_copies: Vec<::wgpu::Buffer>,
    workgroups: [u32; 3],
}

/// A kernel's source as the backend takes it.
enum Source<'a> {
    Wgsl(&'a str),
    SpirV(Vec<u32>),
}

/// How a map of a staging buffer ended, written by its callback: `state`
/// is 0 until the callback runs, then [`MAP_DONE`] or [`MAP_FAILED`].
#[derive(Default)]
struct MapOutcome {
    state: AtomicU8,
    message: AtomicPtr<String>,
}

const MAP_DONE: u8 = 1;
const MAP_FAILED: u8 = 2;

impl Drop for MapOutcome {
    fn drop(&mut self) {
        let message = *self.message.get_mut();
        if !message.is_null() {
            // SAFETY: the callback published the box and nothing else took it.
            drop(unsafe { Box::from_raw(message) });
        }
    }
}

/// How launches that do not wait reach the device's queue:
/// [`DispatchBackend::dispatch_kernel`] and [`WgpuBackend::launch`]. Launches
/// that wait always submit on their own thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitMode {
    /// On the calling thread, which pays the submit.
    Inline,
    /// Through the backend's submission thread, so the caller pays a handover
    /// and the launch starts up to one hop later.
    Thread,
}

/// One launch handed to the submission thread.
struct HandedLaunch {
    commands: ::wgpu::CommandBuffer,
    host_copies: Vec<::wgpu::Buffer>,
    next: *mut HandedLaunch,
}

/// A thread waiting until the submission thread has submitted what was handed
/// to it.
struct DrainWaiter {
    thread: std::thread::Thread,
    next: *mut DrainWaiter,
}

/// What a backend's submission thread and its callers share.
struct SubmitShared {
    queue: ::wgpu::Queue,
    health: Arc<Health>,
    /// Handed launches, newest first.
    handed_head: AtomicPtr<HandedLaunch>,
    /// Launches handed over, counted before each joins the stack, so a drain
    /// that reads this waits for every launch that came before it.
    handed: AtomicU64,
    submitted: AtomicU64,
    waiters: AtomicPtr<DrainWaiter>,
    sleeping: AtomicBool,
    stop: AtomicBool,
}

impl SubmitShared {
    /// Waits, with no timeout, until every launch handed over before this
    /// call has been submitted.
    fn wait_submitted(&self) {
        let target = self.handed.load(Ordering::SeqCst);
        let done = || self.submitted.load(Ordering::SeqCst) >= target;
        if done() || look_for(&done) {
            return;
        }
        loop {
            let waiter = Box::into_raw(Box::new(DrainWaiter {
                thread: std::thread::current(),
                next: std::ptr::null_mut(),
            }));
            let mut head = self.waiters.load(Ordering::Relaxed);
            loop {
                // SAFETY: `waiter` is this thread's until the exchange publishes it.
                unsafe { (*waiter).next = head };
                match self.waiters.compare_exchange_weak(head, waiter, Ordering::SeqCst, Ordering::Relaxed) {
                    Ok(_published) => break,
                    Err(current) => head = current,
                }
            }
            // Either this read sees the count or the submission thread's
            // swap, which follows its store, sees the waiter.
            if done() {
                return;
            }
            std::thread::park();
            if done() {
                return;
            }
        }
    }

    fn wake_waiters(&self) {
        let mut node = self.waiters.swap(std::ptr::null_mut(), Ordering::SeqCst);
        while !node.is_null() {
            // SAFETY: the swap made this chain this thread's alone, and each
            // node is a box `wait_submitted` published.
            let waiter = unsafe { Box::from_raw(node) };
            node = waiter.next;
            waiter.thread.unpark();
        }
    }

    /// Submits one handed launch. A panic in the submit becomes an error the
    /// backend's next call returns, so the launches behind it still go and
    /// nobody's drain waits for ever.
    fn run(&self, commands: ::wgpu::CommandBuffer, host_copies: Vec<::wgpu::Buffer>) {
        let queue = &self.queue;
        let submit = std::panic::AssertUnwindSafe(move || {
            queue.submit([commands]);
        });
        if let Err(payload) = std::panic::catch_unwind(submit) {
            let why = match payload.downcast_ref::<&str>() {
                Some(text) => (*text).to_owned(),
                None => match payload.downcast_ref::<String>() {
                    Some(text) => text.clone(),
                    None => "a panic with no message".to_owned(),
                },
            };
            self.health.raised.push(format!("a handed launch's submit panicked: {why}"));
        }
        drop(host_copies);
    }
}

/// The submission thread's life: submits handed launches in the order they
/// were handed, looks for more for [`LOOK`], and otherwise sleeps with no
/// timeout. Ends once `stop` is set and nothing is left.
fn run_submissions(shared: &SubmitShared) {
    loop {
        let mut newest = shared.handed_head.swap(std::ptr::null_mut(), Ordering::SeqCst);
        if newest.is_null() {
            if shared.stop.load(Ordering::SeqCst) {
                return;
            }
            let arrived = || {
                !shared.handed_head.load(Ordering::SeqCst).is_null() || shared.stop.load(Ordering::SeqCst)
            };
            if !look_for(&arrived) {
                shared.sleeping.store(true, Ordering::SeqCst);
                if !arrived() {
                    std::thread::park();
                }
                shared.sleeping.store(false, Ordering::SeqCst);
            }
            continue;
        }
        let mut oldest: *mut HandedLaunch = std::ptr::null_mut();
        while !newest.is_null() {
            // SAFETY: the swap made this chain this thread's alone.
            let next = unsafe { (*newest).next };
            unsafe { (*newest).next = oldest };
            oldest = newest;
            newest = next;
        }
        while !oldest.is_null() {
            // SAFETY: as above, and each node is a box `hand_over` published.
            let handed = unsafe { Box::from_raw(oldest) };
            oldest = handed.next;
            let HandedLaunch { commands, host_copies, next: _next } = *handed;
            shared.run(commands, host_copies);
            shared.submitted.fetch_add(1, Ordering::SeqCst);
            shared.wake_waiters();
        }
    }
}

/// A backend's submission thread, stopped and joined when dropped once it has
/// submitted everything handed to it.
struct SubmitThread {
    shared: Arc<SubmitShared>,
    thread: std::thread::Thread,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl SubmitThread {
    /// `None` when the thread cannot start, which leaves launches inline.
    fn start(queue: &::wgpu::Queue, health: &Arc<Health>) -> Option<Self> {
        let shared = Arc::new(SubmitShared {
            queue: queue.clone(),
            health: Arc::clone(health),
            handed_head: AtomicPtr::new(std::ptr::null_mut()),
            handed: AtomicU64::new(0),
            submitted: AtomicU64::new(0),
            waiters: AtomicPtr::new(std::ptr::null_mut()),
            sleeping: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        let for_thread = Arc::clone(&shared);
        match std::thread::Builder::new()
            .name("flynnel-wgpu-submit".into())
            .spawn(move || run_submissions(&for_thread))
        {
            Ok(handle) => Some(SubmitThread { shared, thread: handle.thread().clone(), handle: Some(handle) }),
            Err(error) => {
                notice!("[flynnel::wgpu] the submission thread did not start ({error}), so launches submit inline");
                None
            }
        }
    }

    fn hand_over(&self, commands: ::wgpu::CommandBuffer, host_copies: Vec<::wgpu::Buffer>) {
        let shared = &*self.shared;
        shared.handed.fetch_add(1, Ordering::SeqCst);
        let node = Box::into_raw(Box::new(HandedLaunch { commands, host_copies, next: std::ptr::null_mut() }));
        let mut head = shared.handed_head.load(Ordering::Relaxed);
        loop {
            // SAFETY: `node` is this thread's until the exchange publishes it.
            unsafe { (*node).next = head };
            match shared.handed_head.compare_exchange_weak(head, node, Ordering::SeqCst, Ordering::Relaxed) {
                Ok(_published) => break,
                Err(current) => head = current,
            }
        }
        // Either this read sees it asleep or its read of the stack, which
        // follows its store, sees this launch.
        if shared.sleeping.load(Ordering::SeqCst) {
            self.thread.unpark();
        }
    }
}

impl Drop for SubmitThread {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.thread.unpark();
        if let Some(handle) = self.handle.take()
            && let Err(panic) = handle.join()
        {
            notice!("[flynnel::wgpu] the submission thread panicked: {panic:?}");
        }
    }
}

/// Looks for `ready` for [`LOOK`] without sleeping: spinning, and every
/// sixteenth turn yielding, which runs the other side where both share a
/// processor. Answers whether it came.
fn look_for(ready: &impl Fn() -> bool) -> bool {
    let start = Instant::now();
    let mut turns = 0u32;
    loop {
        if ready() {
            return true;
        }
        if start.elapsed() >= LOOK {
            return false;
        }
        turns = turns.wrapping_add(1);
        if turns.is_multiple_of(16) {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

/// The median time from waking a parked thread to that thread running, or
/// `None` when no thread can start to time.
fn measure_cold_hop() -> Option<Duration> {
    let base = Instant::now();
    let woke_ns = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let (for_woke, for_stop) = (Arc::clone(&woke_ns), Arc::clone(&stop));
    let sleeper = std::thread::Builder::new().name("flynnel-wgpu-hop".into()).spawn(move || {
        while !for_stop.load(Ordering::Acquire) {
            std::thread::park();
            for_woke.store(base.elapsed().as_nanos() as u64, Ordering::Release);
        }
    });
    let sleeper = match sleeper {
        Ok(sleeper) => sleeper,
        Err(error) => {
            notice!("[flynnel::wgpu] no thread started to time a hop ({error}), so launches submit inline");
            return None;
        }
    };
    let mut samples = Vec::with_capacity(HOP_SAMPLES);
    for _sample in 0..HOP_SAMPLES {
        std::thread::sleep(HOP_PARKED);
        let before = woke_ns.load(Ordering::Acquire);
        let sent = base.elapsed();
        sleeper.thread().unpark();
        loop {
            let woke = woke_ns.load(Ordering::Acquire);
            if woke != before {
                samples.push(Duration::from_nanos(woke).saturating_sub(sent));
                break;
            }
            std::thread::yield_now();
        }
    }
    stop.store(true, Ordering::Release);
    sleeper.thread().unpark();
    if let Err(panic) = sleeper.join() {
        notice!("[flynnel::wgpu] the hop's thread panicked: {panic:?}");
    }
    Some(median(&mut samples))
}

/// The mode a device's measured submit cost and cold hop choose.
fn mode_for(submit: Duration, hop: Option<Duration>) -> SubmitMode {
    match hop {
        Some(hop) if submit > hop => SubmitMode::Thread,
        _inline => SubmitMode::Inline,
    }
}

/// The wgpu reference backend: one adapter opened as a device.
pub struct WgpuBackend {
    device_id: u32,
    owner: u64,
    info: ::wgpu::AdapterInfo,
    limits: ::wgpu::Limits,
    device: ::wgpu::Device,
    queue: ::wgpu::Queue,
    gl: bool,
    health: Arc<Health>,
    caps: BackendCapabilities,
    next_handle: AtomicU64,
    /// Registered kernels indexed by their handle. Entries are never
    /// replaced or removed, and they are freed in `Drop`, which cannot run
    /// while a caller holds `&self`.
    kernels: Box<[AtomicPtr<Program>; MAX_KERNELS]>,
    /// Whether launches that do not wait go through `submitter`.
    hands_over: AtomicBool,
    submit_ns: u64,
    hop_ns: Option<u64>,
    /// `None` inside when its thread could not start.
    submitter: ClaimOnce<Option<SubmitThread>>,
    /// Last, so WARP is released after `device`, `queue` and the submission
    /// thread have closed.
    _warp: Option<WarpHold>,
}

impl std::fmt::Debug for WgpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuBackend")
            .field("device_id", &self.device_id)
            .field("adapter", &self.info.name)
            .field("api", &self.info.backend)
            .finish()
    }
}

impl WgpuBackend {
    /// Opens the adapter at `device_id` in [`adapters`] with every feature
    /// it has, wgpu's experimental ones aside, and every limit at its
    /// maximum, then measures its launch latency and upload rate for
    /// [`DispatchBackend::capabilities`].
    pub fn open(device_id: u32) -> Result<Self, BackendError> {
        let id = Backend::Wgpu { device_id };
        let unavailable = |why: String| {
            notice!("[flynnel::wgpu] adapter {device_id}: {why}");
            BackendError::DeviceUnavailable(id)
        };
        let list = adapters()?;
        let adapter = list
            .get(device_id as usize)
            .ok_or_else(|| unavailable(format!("the process lists {} adapters", list.len())))?;
        let info = adapter.get_info();
        let warp = if is_warp(&info) {
            let refused = || unavailable("a live backend holds WARP, which takes one device at a time; share that backend".into());
            Some(WarpHold::take().ok_or_else(refused)?)
        } else {
            None
        };
        let features = adapter.features() - ::wgpu::Features::all_experimental_mask();
        let limits = adapter.limits();
        let (device, queue) = block_on(adapter.request_device(&::wgpu::DeviceDescriptor {
            label: Some("flynnel"),
            required_features: features,
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| unavailable(format!("{} would not open: {e}", info.name)))?;
        let health = Arc::new(Health::default());
        let for_errors = Arc::clone(&health);
        device.on_uncaptured_error(Arc::new(move |error: ::wgpu::Error| {
            for_errors.raised.push(error.to_string());
        }));
        let for_loss = Arc::clone(&health);
        let name = info.name.clone();
        device.set_device_lost_callback(move |reason, message| {
            for_loss.lost.store(true, Ordering::Release);
            notice!("[flynnel::wgpu] {name} was lost ({reason:?}): {message}");
        });
        let gl = info.backend == ::wgpu::Backend::Gl;
        let caps = BackendCapabilities {
            simt_width: info.subgroup_min_size.max(1),
            max_threads_in_flight: limits
                .max_compute_invocations_per_workgroup
                .saturating_mul(limits.max_compute_workgroups_per_dimension),
            launch_latency_ns: 0,
            h2d_bw_bytes_per_sec: 0,
        };
        let mut backend = WgpuBackend {
            device_id,
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
            info,
            limits,
            device,
            queue,
            gl,
            health,
            caps,
            next_handle: AtomicU64::new(0),
            kernels: Box::new(std::array::from_fn(|_slot| AtomicPtr::new(std::ptr::null_mut()))),
            hands_over: AtomicBool::new(false),
            submit_ns: 0,
            hop_ns: None,
            submitter: ClaimOnce::new(),
            _warp: warp,
        };
        backend.measure_capabilities()?;
        Ok(backend)
    }

    /// The adapter this backend opened.
    pub fn adapter_info(&self) -> &::wgpu::AdapterInfo {
        &self.info
    }

    /// The limits the device was opened with: every limit of its adapter.
    pub fn limits(&self) -> &::wgpu::Limits {
        &self.limits
    }

    /// How launches that do not wait reach the queue: [`SubmitMode::Thread`]
    /// after [`Self::open`] when [`Self::measured_submit_ns`] is above
    /// [`Self::measured_hop_ns`], until [`Self::set_submit_mode`] says
    /// otherwise.
    pub fn submit_mode(&self) -> SubmitMode {
        if self.hands_over.load(Ordering::Acquire) { SubmitMode::Thread } else { SubmitMode::Inline }
    }

    /// Sets how launches that do not wait reach the queue, in place of what
    /// [`Self::open`] measured. Launches already handed over are submitted
    /// first. [`SubmitMode::Thread`] stays [`SubmitMode::Inline`] when the
    /// thread cannot start.
    pub fn set_submit_mode(&self, mode: SubmitMode) {
        let hands_over = mode == SubmitMode::Thread && self.submit_thread().is_some();
        self.hands_over.store(hands_over, Ordering::Release);
    }

    /// The median nanoseconds [`Self::open`] measured for one empty
    /// dispatch's submit on the calling thread.
    pub fn measured_submit_ns(&self) -> u64 {
        self.submit_ns
    }

    /// The median nanoseconds [`Self::open`] measured from waking a parked
    /// thread to that thread running, `None` when no thread could start.
    pub fn measured_hop_ns(&self) -> Option<u64> {
        self.hop_ns
    }

    /// The submission thread, started by the first caller that needs it, or
    /// `None` when it cannot start.
    fn submit_thread(&self) -> Option<&SubmitThread> {
        loop {
            match self.submitter.get_or_claim(|| SubmitThread::start(&self.queue, &self.health)) {
                Some(thread) => return thread.as_ref(),
                None => std::thread::yield_now(),
            }
        }
    }

    /// Waits, with no timeout, until every launch handed to the submission
    /// thread before this call is on the queue, which direct use of the queue
    /// must follow.
    fn drain(&self) {
        if let Some(Some(thread)) = self.submitter.get() {
            thread.shared.wait_submitted();
        }
    }

    /// A buffer of `bytes` bytes on the device, a nonzero multiple of 4,
    /// which binds as storage or as a uniform.
    pub fn alloc(&self, bytes: u64) -> Result<WgpuBuffer, BackendError> {
        self.make_buffer(bytes, ::wgpu::BufferUsages::empty())
    }

    /// A buffer as [`Self::alloc`] makes it that can also hold the counts of
    /// an indirect launch ([`LaunchSize::Indirect`]).
    pub fn alloc_indirect(&self, bytes: u64) -> Result<WgpuBuffer, BackendError> {
        self.make_buffer(bytes, ::wgpu::BufferUsages::INDIRECT)
    }

    fn make_buffer(&self, bytes: u64, extra: ::wgpu::BufferUsages) -> Result<WgpuBuffer, BackendError> {
        self.check()?;
        if bytes == 0 || !bytes.is_multiple_of(4) {
            return Err(BackendError::Memory(format!(
                "a buffer's size is a nonzero multiple of 4 bytes, not {bytes}"
            )));
        }
        let indirect = extra.contains(::wgpu::BufferUsages::INDIRECT);
        if self.gl {
            let (buffer, name) = gl_buffer(&self.device, bytes, extra)?;
            return Ok(WgpuBuffer { buffer, bytes, gl_name: Some(name), owner: self.owner, indirect });
        }
        let scope = self.device.push_error_scope(::wgpu::ErrorFilter::Validation);
        let buffer = self.device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some("flynnel"),
            size: bytes,
            usage: buffer_usages() | extra,
            mapped_at_creation: false,
        });
        // Cleared on the device before it is returned, so the whole buffer is
        // initialized and no later submit zero-fills it over a write another
        // thread queued meanwhile.
        let mut encoder =
            self.device.create_command_encoder(&::wgpu::CommandEncoderDescriptor { label: Some("flynnel clear") });
        encoder.clear_buffer(&buffer, 0, None);
        self.queue.submit(Some(encoder.finish()));
        if let Some(error) = block_on(scope.pop()) {
            return Err(BackendError::Memory(format!("a buffer of {bytes} bytes: {error}")));
        }
        Ok(WgpuBuffer { buffer, bytes, gl_name: None, owner: self.owner, indirect })
    }

    /// What `handle`'s kernel declares for each binding its entry point
    /// uses, in group, then binding order.
    pub fn binding_info(&self, handle: KernelHandle) -> Result<Vec<BindingInfo>, BackendError> {
        Ok(self.program(handle)?.bindings.clone())
    }

    /// Invocations per workgroup of `handle`'s kernel in x, y and z.
    pub fn workgroup_size(&self, handle: KernelHandle) -> Result<[u32; 3], BackendError> {
        Ok(self.program(handle)?.workgroup_size)
    }

    /// Binds `launch`'s resources by name and submits one dispatch of
    /// `handle`'s kernel on the calling thread, without waiting for it.
    /// Returns the workgroups in x, y and z, all 0 for an indirect dispatch.
    /// A timed launch is refused, since reading its times waits for it.
    pub fn launch(&self, handle: KernelHandle, launch: &Launch<'_>) -> Result<[u32; 3], BackendError> {
        if launch.timed {
            return Err(BackendError::Launch(
                "reading a launch's times waits for it, so a timed launch goes through launch_sync".into(),
            ));
        }
        let program = self.program(handle)?;
        let resources = named_resources(&program.bindings, launch.bindings)?;
        let immediates = padded_immediates(program, launch.immediates)?;
        self.submit(program, &resources, &immediates, launch.size, None, false)
    }

    /// As [`Self::launch`], submitting on the calling thread, then waits, with
    /// no timeout, for the work to finish, and reads how long the device spent
    /// when the launch asked.
    pub fn launch_sync(&self, handle: KernelHandle, launch: &Launch<'_>) -> Result<LaunchReport, BackendError> {
        let program = self.program(handle)?;
        let resources = named_resources(&program.bindings, launch.bindings)?;
        let immediates = padded_immediates(program, launch.immediates)?;
        let timing = if launch.timed && self.device.features().contains(::wgpu::Features::TIMESTAMP_QUERY) {
            Some(self.make_timing()?)
        } else {
            None
        };
        let workgroups = self.submit(program, &resources, &immediates, launch.size, timing.as_ref(), true)?;
        self.wait_done()?;
        self.check()?;
        let device_ns = match &timing {
            Some(timing) => {
                let mut bytes = [0u8; 16];
                self.read(&timing.resolve, 0, &mut bytes)?;
                let (ticks, _rest) = bytes.as_chunks::<8>();
                let elapsed = u64::from_le_bytes(ticks[1]).wrapping_sub(u64::from_le_bytes(ticks[0]));
                Some(elapsed as f64 * f64::from(self.queue.get_timestamp_period()))
            }
            None => None,
        };
        Ok(LaunchReport { workgroups, device_ns })
    }

    fn make_timing(&self) -> Result<Timing, BackendError> {
        let resolve = self.make_buffer(16, ::wgpu::BufferUsages::QUERY_RESOLVE)?;
        let scope = self.device.push_error_scope(::wgpu::ErrorFilter::Validation);
        let set = self.device.create_query_set(&::wgpu::QuerySetDescriptor {
            label: Some("flynnel timing"),
            ty: ::wgpu::QueryType::Timestamp,
            count: 2,
        });
        if let Some(error) = block_on(scope.pop()) {
            return Err(BackendError::Launch(format!("the timestamp queries: {error}")));
        }
        Ok(Timing { set, resolve })
    }

    /// A buffer that holds a copy of `numbers`, whose size is a nonzero
    /// multiple of 4 bytes.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use flynnel::backend::wgpu::WgpuBackend;
    /// use flynnel::{BackendError, DispatchBackend, KernelArg};
    ///
    /// // A WGSL module whose `squares` squares every f32 of its buffer.
    /// fn squares(module: &str, numbers: &mut [f32]) -> Result<(), BackendError> {
    ///     let card = WgpuBackend::open(0)?;
    ///     let squares = card.register_kernel("squares", module.as_bytes())?;
    ///     let buffer = card.upload(numbers)?;
    ///     card.dispatch_kernel_sync(squares, numbers.len() as u32, &[KernelArg::Buffer(&buffer)])?;
    ///     card.copy_out(&buffer, numbers)
    /// }
    /// ```
    pub fn upload<T: Number>(&self, numbers: &[T]) -> Result<WgpuBuffer, BackendError> {
        let bytes = bytes_of(numbers);
        let buffer = self.alloc(bytes.len() as u64)?;
        self.write(&buffer, 0, &bytes)?;
        Ok(buffer)
    }

    /// Copies all of `buffer` into `numbers`, whose size in bytes must be
    /// the buffer's, once the work submitted so far has written it.
    pub fn copy_out<T: Number>(&self, buffer: &WgpuBuffer, numbers: &mut [T]) -> Result<(), BackendError> {
        let room = size_of_val(numbers) as u64;
        if room != buffer.bytes {
            return Err(BackendError::Memory(format!(
                "a buffer of {} bytes does not fit {} numbers of {} bytes",
                buffer.bytes,
                numbers.len(),
                size_of::<T>()
            )));
        }
        fill(numbers, |out| self.read(buffer, 0, out))
    }

    /// Writes `data` into `buffer` at `offset`, both multiples of 4. The
    /// bytes land before any work submitted after this call.
    pub fn write(&self, buffer: &WgpuBuffer, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.check()?;
        self.own(buffer)?;
        in_range(buffer, offset, data.len())?;
        self.drain();
        self.queue.write_buffer(&buffer.buffer, offset, data);
        self.queue.submit(std::iter::empty());
        Ok(())
    }

    /// Reads `out.len()` bytes of `buffer` from `offset`, both multiples of
    /// 4, once the work submitted so far has written them.
    pub fn read(&self, buffer: &WgpuBuffer, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.check()?;
        self.own(buffer)?;
        in_range(buffer, offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        self.drain();
        if let Some(name) = buffer.gl_name {
            return gl_map_read(&self.device, name, offset, out);
        }
        let size = out.len() as u64;
        let staging = self.device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some("flynnel read"),
            size,
            usage: ::wgpu::BufferUsages::MAP_READ | ::wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder =
            self.device.create_command_encoder(&::wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&buffer.buffer, offset, &staging, 0, Some(size));
        self.queue.submit([encoder.finish()]);
        let outcome = Arc::new(MapOutcome::default());
        let for_callback = Arc::clone(&outcome);
        staging.map_async(::wgpu::MapMode::Read, .., move |mapped| match mapped {
            Ok(()) => for_callback.state.store(MAP_DONE, Ordering::Release),
            Err(error) => {
                let message = Box::into_raw(Box::new(error.to_string()));
                for_callback.message.store(message, Ordering::Release);
                for_callback.state.store(MAP_FAILED, Ordering::Release);
            }
        });
        // A wait can return while another thread's poll runs this map's
        // callback, so the callback's own word decides when the map is done.
        loop {
            self.wait_done()?;
            match outcome.state.load(Ordering::Acquire) {
                MAP_DONE => break,
                MAP_FAILED => {
                    let message = outcome.message.load(Ordering::Acquire);
                    // SAFETY: the callback stored a live box before it set FAILED.
                    let why = if message.is_null() { String::new() } else { unsafe { (*message).clone() } };
                    return Err(BackendError::Memory(format!("reading {size} bytes: {why}")));
                }
                _pending => {
                    if self.health.lost.load(Ordering::Acquire) {
                        return Err(BackendError::DeviceUnavailable(self.id()));
                    }
                    std::thread::yield_now();
                }
            }
        }
        let view = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| BackendError::Memory(format!("reading {size} bytes: {e}")))?;
        out.copy_from_slice(&view);
        drop(view);
        staging.unmap();
        Ok(())
    }

    /// Waits, with no timeout, until the work submitted so far has finished,
    /// launches handed to the submission thread included, then fails with
    /// anything the device raised meanwhile.
    pub fn wait(&self) -> Result<(), BackendError> {
        self.wait_done()?;
        self.check()
    }

    /// Waits, with no timeout, until the work submitted so far has
    /// finished: glFinish on an OpenGL ES device, whose own wait can return
    /// early, and wgpu's wait elsewhere. The backend's only wait on the device.
    fn wait_done(&self) -> Result<(), BackendError> {
        self.drain();
        if self.gl {
            gl_finish(&self.device)?;
            self.device
                .poll(::wgpu::PollType::Poll)
                .map_err(|e| BackendError::Launch(format!("retiring finished work: {e}")))?;
            return Ok(());
        }
        self.device
            .poll(::wgpu::PollType::wait_indefinitely())
            .map_err(|e| BackendError::Launch(format!("waiting for the device: {e}")))?;
        Ok(())
    }

    /// Fails with the device's loss, or with the errors it raised outside
    /// any call since the last call.
    fn check(&self) -> Result<(), BackendError> {
        if self.health.lost.load(Ordering::Acquire) {
            return Err(BackendError::DeviceUnavailable(self.id()));
        }
        let raised = self.health.raised.take();
        if raised.is_empty() {
            Ok(())
        } else {
            Err(BackendError::Launch(format!(
                "the device raised outside a call: {}",
                raised.join("; ")
            )))
        }
    }

    /// Refuses a buffer another backend allocated.
    fn own(&self, buffer: &WgpuBuffer) -> Result<(), BackendError> {
        if buffer.owner == self.owner { Ok(()) } else { Err(BackendError::NotSupported) }
    }

    fn program(&self, handle: KernelHandle) -> Result<&Program, BackendError> {
        let missing = || BackendError::Launch(format!("no kernel has handle {}", handle.0));
        let slot = self.kernels.get(handle.0 as usize).ok_or_else(missing)?;
        let program = slot.load(Ordering::Acquire);
        if program.is_null() {
            return Err(missing());
        }
        // SAFETY: entries are never replaced or removed, and Drop, which
        // frees them, cannot run while `&self` is held.
        Ok(unsafe { &*program })
    }

    /// One launch of `count` work items from positional arguments.
    fn launch_by_position(
        &self,
        handle: KernelHandle,
        count: u32,
        args: &[KernelArg<'_>],
        waits: bool,
    ) -> Result<(), BackendError> {
        let program = self.program(handle)?;
        let (resources, immediates) = positional_resources(program, args)?;
        let size = LaunchSize::Invocations([u64::from(count), 1, 1]);
        self.submit(program, &resources, &immediates, size, None, waits)?;
        Ok(())
    }

    /// Encodes and submits one launch under a validation scope, answering
    /// its workgroups. `resources` holds one resource per binding in the
    /// program's order, and `immediates` the program's whole immediate data.
    /// A launch that `waits` submits here, after any handed over before it;
    /// one that does not goes by the backend's [`SubmitMode`].
    fn submit(
        &self,
        program: &Program,
        resources: &[Binding<'_>],
        immediates: &[u8],
        size: LaunchSize<'_>,
        timing: Option<&Timing>,
        waits: bool,
    ) -> Result<[u32; 3], BackendError> {
        self.check()?;
        let scope = self.device.push_error_scope(::wgpu::ErrorFilter::Validation);
        let submitted = match self.encode(program, resources, immediates, size, timing) {
            Ok(Encoded { commands, host_copies, workgroups }) => {
                let through = if !waits && self.hands_over.load(Ordering::Acquire) {
                    self.submitter.get().and_then(Option::as_ref)
                } else {
                    None
                };
                match through {
                    Some(thread) => thread.hand_over(commands, host_copies),
                    None => {
                        self.drain();
                        self.queue.submit([commands]);
                        drop(host_copies);
                    }
                }
                Ok(workgroups)
            }
            Err(error) => Err(error),
        };
        if let Some(error) = block_on(scope.pop()) {
            return Err(BackendError::Launch(error.to_string()));
        }
        submitted
    }

    /// Records one launch: a bind group per group of the program, with every
    /// buffer bound at an explicit size so `arrayLength` counts what was
    /// given, then one dispatch, and the timing's queries when it has them.
    fn encode(
        &self,
        program: &Program,
        resources: &[Binding<'_>],
        immediates: &[u8],
        size: LaunchSize<'_>,
        timing: Option<&Timing>,
    ) -> Result<Encoded, BackendError> {
        enum Slot<'a> {
            Host { index: usize, bytes: u64 },
            Buffer { buffer: &'a ::wgpu::Buffer, offset: u64, bytes: u64 },
        }
        let workgroups = self.workgroups_of(program, size)?;
        let mut slots = Vec::with_capacity(resources.len());
        let mut host_copies = Vec::new();
        for (info, resource) in program.bindings.iter().zip(resources) {
            match *resource {
                Binding::Buffer(buffer) => {
                    self.own(buffer)?;
                    holds_min_bytes(info, buffer.bytes)?;
                    slots.push(Slot::Buffer { buffer: &buffer.buffer, offset: 0, bytes: buffer.bytes });
                }
                Binding::Range { buffer, offset, size: bytes } => {
                    self.own(buffer)?;
                    self.check_bound_range(info, buffer, offset, bytes)?;
                    holds_min_bytes(info, bytes)?;
                    slots.push(Slot::Buffer { buffer: &buffer.buffer, offset, bytes });
                }
                Binding::Host(data) => {
                    let bytes = host_copy_bytes(info, data.len() as u64);
                    let copy = self.device.create_buffer(&::wgpu::BufferDescriptor {
                        label: Some("flynnel host bytes"),
                        size: bytes,
                        usage: ::wgpu::BufferUsages::STORAGE
                            | ::wgpu::BufferUsages::UNIFORM
                            | ::wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let mut padded = data.to_vec();
                    padded.resize(bytes as usize, 0);
                    self.queue.write_buffer(&copy, 0, &padded);
                    slots.push(Slot::Host { index: host_copies.len(), bytes });
                    host_copies.push(copy);
                }
            }
        }
        let bind_groups: Vec<::wgpu::BindGroup> = program
            .groups
            .iter()
            .enumerate()
            .map(|(group, layout)| {
                let entries: Vec<::wgpu::BindGroupEntry<'_>> = program
                    .bindings
                    .iter()
                    .zip(&slots)
                    .filter(|(info, _slot)| info.group as usize == group)
                    .map(|(info, slot)| {
                        let (buffer, offset, bytes) = match *slot {
                            Slot::Host { index, bytes } => (&host_copies[index], 0, bytes),
                            Slot::Buffer { buffer, offset, bytes } => (buffer, offset, bytes),
                        };
                        ::wgpu::BindGroupEntry {
                            binding: info.binding,
                            resource: ::wgpu::BindingResource::Buffer(::wgpu::BufferBinding {
                                buffer,
                                offset,
                                size: NonZeroU64::new(bytes),
                            }),
                        }
                    })
                    .collect();
                self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
                    label: None,
                    layout,
                    entries: &entries,
                })
            })
            .collect();
        let mut encoder =
            self.device.create_command_encoder(&::wgpu::CommandEncoderDescriptor { label: None });
        {
            let timestamp_writes = timing.map(|timing| ::wgpu::ComputePassTimestampWrites {
                query_set: &timing.set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
            let mut pass = encoder
                .begin_compute_pass(&::wgpu::ComputePassDescriptor { label: None, timestamp_writes });
            pass.set_pipeline(&program.pipeline);
            for (group, bind_group) in bind_groups.iter().enumerate() {
                pass.set_bind_group(group as u32, bind_group, &[]);
            }
            if !immediates.is_empty() {
                pass.set_immediates(0, immediates);
            }
            if let LaunchSize::Indirect { buffer, offset } = size {
                pass.dispatch_workgroups_indirect(&buffer.buffer, offset);
            } else if workgroups.iter().all(|&count| count > 0) {
                pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
            }
        }
        if let Some(timing) = timing {
            encoder.resolve_query_set(&timing.set, 0..2, &timing.resolve.buffer, 0);
        }
        Ok(Encoded { commands: encoder.finish(), host_copies, workgroups })
    }

    /// The workgroups `size` dispatches, all 0 for an indirect dispatch.
    /// Refuses a count past the device's limit and an indirect buffer that
    /// cannot hold counts.
    fn workgroups_of(&self, program: &Program, size: LaunchSize<'_>) -> Result<[u32; 3], BackendError> {
        let limit = u64::from(self.limits.max_compute_workgroups_per_dimension);
        let fit = |count: u64, axis: &str| {
            if count > limit {
                Err(BackendError::Launch(format!(
                    "{count} workgroups in {axis} is past the device's {limit} per dimension"
                )))
            } else {
                Ok(count as u32)
            }
        };
        match size {
            LaunchSize::Workgroups([x, y, z]) => {
                Ok([fit(u64::from(x), "x")?, fit(u64::from(y), "y")?, fit(u64::from(z), "z")?])
            }
            LaunchSize::Invocations([x, y, z]) => {
                let [size_x, size_y, size_z] = program.workgroup_size.map(u64::from);
                Ok([
                    fit(x.div_ceil(size_x), "x")?,
                    fit(y.div_ceil(size_y), "y")?,
                    fit(z.div_ceil(size_z), "z")?,
                ])
            }
            LaunchSize::Indirect { buffer, offset } => {
                self.own(buffer)?;
                if !buffer.indirect {
                    return Err(BackendError::Launch(
                        "an indirect launch reads its counts from a buffer alloc_indirect made".into(),
                    ));
                }
                in_range(buffer, offset, 12)?;
                Ok([0; 3])
            }
        }
    }

    /// Refuses a [`Binding::Range`] off the device's offset alignment for
    /// its binding's kind, of a size that cannot bind, or past its buffer.
    fn check_bound_range(
        &self,
        info: &BindingInfo,
        buffer: &WgpuBuffer,
        offset: u64,
        size: u64,
    ) -> Result<(), BackendError> {
        let alignment = u64::from(if info.uniform {
            self.limits.min_uniform_buffer_offset_alignment
        } else {
            self.limits.min_storage_buffer_offset_alignment
        });
        if !offset.is_multiple_of(alignment) {
            return Err(BackendError::Launch(format!(
                "{} is bound from byte {offset}, and this device binds it at multiples of {alignment}",
                info.label()
            )));
        }
        if size == 0 || !size.is_multiple_of(4) {
            return Err(BackendError::Launch(format!(
                "{} is bound over {size} bytes, and a range is a nonzero multiple of 4",
                info.label()
            )));
        }
        match offset.checked_add(size) {
            Some(end) if end <= buffer.bytes => Ok(()),
            _past => Err(BackendError::Launch(format!(
                "{} is bound over bytes {offset}..{}, past a buffer of {}",
                info.label(),
                offset.saturating_add(size),
                buffer.bytes
            ))),
        }
    }

    /// Times the empty dispatch and the upload [`DispatchBackend::capabilities`]
    /// reports.
    fn measure_capabilities(&mut self) -> Result<(), BackendError> {
        let noop = self.register_kernel(
            "flynnel_noop",
            b"@compute @workgroup_size(1) fn flynnel_noop() {}",
        )?;
        let mut samples = Vec::with_capacity(LATENCY_SAMPLES + 1);
        for _sample in 0..=LATENCY_SAMPLES {
            let start = Instant::now();
            self.dispatch_kernel_sync(noop, 1, &[])?;
            samples.push(start.elapsed());
        }
        samples.remove(0);
        let latency = median(&mut samples);
        let mut submits = Vec::with_capacity(LATENCY_SAMPLES);
        for _sample in 0..LATENCY_SAMPLES {
            let program = self.program(noop)?;
            let encoded = self.encode(program, &[], &[], LaunchSize::Workgroups([1, 1, 1]), None)?;
            let start = Instant::now();
            self.queue.submit([encoded.commands]);
            submits.push(start.elapsed());
            self.wait_done()?;
        }
        let submit = median(&mut submits);
        let hop = measure_cold_hop();
        self.submit_ns = submit.as_nanos() as u64;
        self.hop_ns = hop.map(|hop| hop.as_nanos() as u64);
        self.set_submit_mode(mode_for(submit, hop));
        let probe = self.alloc(UPLOAD_PROBE_BYTES as u64)?;
        let bytes = vec![0u8; UPLOAD_PROBE_BYTES];
        let mut uploads = Vec::with_capacity(3);
        for _sample in 0..3 {
            let start = Instant::now();
            self.write(&probe, 0, &bytes)?;
            self.wait_done()?;
            uploads.push(start.elapsed());
        }
        let upload = median(&mut uploads);
        self.caps.launch_latency_ns = latency.as_nanos().min(u128::from(u32::MAX)) as u32;
        self.caps.h2d_bw_bytes_per_sec = if upload.is_zero() {
            u64::MAX
        } else {
            (UPLOAD_PROBE_BYTES as f64 / upload.as_secs_f64()) as u64
        };
        Ok(())
    }
}

impl Drop for WgpuBackend {
    fn drop(&mut self) {
        for slot in self.kernels.iter_mut() {
            let program = *slot.get_mut();
            if !program.is_null() {
                // SAFETY: each slot holds a box `register_kernel` published once.
                drop(unsafe { Box::from_raw(program) });
            }
        }
    }
}

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

/// Appends a scalar at its own alignment, which is its size.
fn push_scalar(immediates: &mut Vec<u8>, bytes: &[u8]) {
    let aligned = immediates.len().next_multiple_of(bytes.len());
    immediates.resize(aligned, 0);
    immediates.extend_from_slice(bytes);
}

/// The usages of every buffer the backend allocates.
fn buffer_usages() -> ::wgpu::BufferUsages {
    ::wgpu::BufferUsages::STORAGE
        | ::wgpu::BufferUsages::UNIFORM
        | ::wgpu::BufferUsages::COPY_SRC
        | ::wgpu::BufferUsages::COPY_DST
}

impl BindingInfo {
    /// The binding as a refusal names it.
    fn label(&self) -> String {
        format!("{} ({}:{})", self.name, self.group, self.binding)
    }
}

fn binding_list(bindings: &[BindingInfo]) -> String {
    bindings.iter().map(BindingInfo::label).collect::<Vec<_>>().join(", ")
}

/// The position of the binding `key` names: its variable name, or
/// `group:binding`.
fn find_binding(bindings: &[BindingInfo], key: &str) -> Result<usize, BackendError> {
    let refused = |what: String| {
        BackendError::Launch(format!("{what}; it uses {}", binding_list(bindings)))
    };
    if let Some((group, binding)) = key.split_once(':') {
        let number = |part: &str| {
            part.trim().parse::<u32>().map_err(|e| {
                BackendError::Launch(format!("{key} is neither a binding's name nor group:binding: {e}"))
            })
        };
        let (group, binding) = (number(group)?, number(binding)?);
        return bindings
            .iter()
            .position(|info| info.group == group && info.binding == binding)
            .ok_or_else(|| refused(format!("the kernel uses no binding {group}:{binding}")));
    }
    bindings
        .iter()
        .position(|info| !key.is_empty() && info.name == key)
        .ok_or_else(|| refused(format!("the kernel uses no binding named {key}")))
}

/// One resource per binding, in `bindings`' order, from resources given by
/// key. Every binding takes exactly one.
fn named_resources<'a>(
    bindings: &[BindingInfo],
    given: &[(&str, Binding<'a>)],
) -> Result<Vec<Binding<'a>>, BackendError> {
    let mut slots: Vec<Option<Binding<'a>>> = vec![None; bindings.len()];
    for (key, resource) in given {
        let index = find_binding(bindings, key)?;
        if slots[index].is_some() {
            return Err(BackendError::Launch(format!(
                "{key} names {}, which another resource already binds",
                bindings[index].label()
            )));
        }
        slots[index] = Some(*resource);
    }
    let missing: Vec<String> = bindings
        .iter()
        .zip(&slots)
        .filter(|(_info, slot)| slot.is_none())
        .map(|(info, _slot)| info.label())
        .collect();
    if !missing.is_empty() {
        return Err(BackendError::Launch(format!("no resource was given for {}", missing.join(", "))));
    }
    Ok(slots.into_iter().flatten().collect())
}

/// One resource per binding, in the program's order, and its whole immediate
/// data, from a launch's positional arguments.
fn positional_resources<'a>(
    program: &Program,
    args: &[KernelArg<'a>],
) -> Result<(Vec<Binding<'a>>, Vec<u8>), BackendError> {
    let mut resources = Vec::with_capacity(program.bindings.len());
    let mut immediates = Vec::new();
    for arg in args {
        match *arg {
            KernelArg::Buffer(device_arg) => {
                let buffer = device_arg
                    .as_any()
                    .downcast_ref::<WgpuBuffer>()
                    .ok_or(BackendError::NotSupported)?;
                resources.push(Binding::Buffer(buffer));
            }
            KernelArg::HostSlice(bytes) => resources.push(Binding::Host(bytes)),
            KernelArg::I32(v) => push_scalar(&mut immediates, &v.to_le_bytes()),
            KernelArg::U32(v) => push_scalar(&mut immediates, &v.to_le_bytes()),
            KernelArg::F32(v) => push_scalar(&mut immediates, &v.to_le_bytes()),
            KernelArg::I64(v) => push_scalar(&mut immediates, &v.to_le_bytes()),
            KernelArg::U64(v) => push_scalar(&mut immediates, &v.to_le_bytes()),
            KernelArg::F64(v) => push_scalar(&mut immediates, &v.to_le_bytes()),
            KernelArg::DevicePtr(_) => return Err(BackendError::NotSupported),
        }
    }
    if resources.len() != program.bindings.len() {
        return Err(BackendError::Launch(format!(
            "the kernel binds {} buffers ({}) and was given {}",
            program.bindings.len(),
            binding_list(&program.bindings),
            resources.len()
        )));
    }
    let immediates = padded_immediates(program, &immediates)?;
    Ok((resources, immediates))
}

/// `given` filled with zeros to the program's immediate data, refusing more
/// than it declares.
fn padded_immediates(program: &Program, given: &[u8]) -> Result<Vec<u8>, BackendError> {
    if given.len() > program.immediate_bytes as usize {
        return Err(BackendError::Launch(format!(
            "the kernel's immediate data holds {} bytes and {} were given",
            program.immediate_bytes,
            given.len()
        )));
    }
    let mut padded = given.to_vec();
    padded.resize(program.immediate_bytes as usize, 0);
    Ok(padded)
}

/// Refuses a buffer too small for its binding.
fn holds_min_bytes(info: &BindingInfo, bytes: u64) -> Result<(), BackendError> {
    if bytes < info.min_bytes {
        return Err(BackendError::Launch(format!(
            "{} takes at least {} bytes and was given {bytes}",
            info.label(),
            info.min_bytes
        )));
    }
    Ok(())
}

/// The size of a device copy of `given` host bytes for a binding: at least
/// the binding's own minimum, a multiple of 4, and of 16 for a uniform.
fn host_copy_bytes(info: &BindingInfo, given: u64) -> u64 {
    let bytes = given.max(info.min_bytes).max(4).next_multiple_of(4);
    if info.uniform { bytes.next_multiple_of(16) } else { bytes }
}

/// Refuses a copy that is not 4-byte aligned or that runs past `buffer`.
fn in_range(buffer: &WgpuBuffer, offset: u64, len: usize) -> Result<(), BackendError> {
    let len = len as u64;
    if !offset.is_multiple_of(4) || !len.is_multiple_of(4) {
        return Err(BackendError::Memory(format!(
            "a copy's offset and length are multiples of 4 bytes, not {offset} and {len}"
        )));
    }
    match offset.checked_add(len) {
        Some(end) if end <= buffer.bytes => Ok(()),
        _past => Err(BackendError::Memory(format!(
            "bytes {offset}..{} run past a buffer of {}",
            offset.saturating_add(len),
            buffer.bytes
        ))),
    }
}

/// Reads `source` as SPIR-V when it starts with SPIR-V's magic number and
/// as WGSL text otherwise.
fn parse<'a>(name: &str, source: &'a [u8]) -> Result<(naga::Module, Source<'a>), BackendError> {
    let compile = |why: String| BackendError::KernelCompile(format!("kernel `{name}`: {why}"));
    if source.len() >= 4
        && source.len().is_multiple_of(4)
        && source[..4] == SPIRV_MAGIC.to_le_bytes()
    {
        let module = naga::front::spv::parse_u8_slice(source, &naga::front::spv::Options::default())
            .map_err(|e| compile(format!("the SPIR-V does not parse: {e}")))?;
        let words = source.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
        return Ok((module, Source::SpirV(words)));
    }
    let text = std::str::from_utf8(source)
        .map_err(|e| compile(format!("WGSL is UTF-8 text: {e}")))?;
    let module = naga::front::wgsl::parse_str(text).map_err(|e| compile(e.emit_to_string(text)))?;
    Ok((module, Source::Wgsl(text)))
}

impl DispatchBackend for WgpuBackend {
    fn id(&self) -> Backend {
        Backend::Wgpu { device_id: self.device_id }
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.caps
    }

    fn dispatch_parallel_for(&self, count: u32, work: &(dyn Fn(u32) + Send + Sync)) {
        // A closure is host code, so it runs on this computer's
        // processors. Work for the device goes through `register_kernel`
        // and `dispatch_kernel`.
        spare_threads::for_each_index(count, work);
    }

    fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
        spare_threads::run(work);
    }

    fn register_kernel(&self, name: &str, source: &[u8]) -> Result<KernelHandle, BackendError> {
        self.check()?;
        let compile = |why: String| BackendError::KernelCompile(format!("kernel `{name}`: {why}"));
        let (module, text) = parse(name, source)?;
        let index = module
            .entry_points
            .iter()
            .position(|entry| entry.name == name && entry.stage == naga::ShaderStage::Compute)
            .ok_or_else(|| compile(format!("the module has no compute entry point named `{name}`")))?;
        let validated = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map_err(|e| {
                compile(match &text {
                    Source::Wgsl(text) => e.emit_to_string(text),
                    Source::SpirV(_words) => e.as_inner().to_string(),
                })
            })?;
        let entry = &module.entry_points[index];
        if entry.workgroup_size_overrides.is_some() {
            return Err(compile("an override sets its workgroup size, and a kernel's is fixed in its source".into()));
        }
        let uses = validated.get_entry_point(index);
        let mut bindings = Vec::new();
        let mut immediate_bytes = 0u32;
        for (handle, var) in module.global_variables.iter() {
            if uses[handle].is_empty() {
                continue;
            }
            let min_bytes = module.types[var.ty].inner.size(module.to_ctx());
            let (writable, uniform) = match var.space {
                naga::AddressSpace::Storage { access } => (access.contains(naga::StorageAccess::STORE), false),
                naga::AddressSpace::Uniform => (false, true),
                naga::AddressSpace::Immediate => {
                    immediate_bytes = immediate_bytes.max(min_bytes);
                    continue;
                }
                naga::AddressSpace::Handle if var.binding.is_some() => {
                    return Err(compile("it binds a texture or sampler, and kernels take buffers".into()));
                }
                _unbound => continue,
            };
            let binding = var.binding.as_ref().ok_or_else(|| compile("a buffer variable has no binding".into()))?;
            if matches!(module.types[var.ty].inner, naga::TypeInner::BindingArray { .. }) {
                return Err(compile(format!(
                    "binding {}:{} is an array of buffers, and kernels take one buffer per binding",
                    binding.group, binding.binding
                )));
            }
            bindings.push(BindingInfo {
                name: var.name.as_deref().map_or_else(String::new, str::to_owned),
                group: binding.group,
                binding: binding.binding,
                writable,
                uniform,
                min_bytes: u64::from(min_bytes),
            });
        }
        bindings.sort_by_key(|info| (info.group, info.binding));
        let immediate_bytes = immediate_bytes.next_multiple_of(4);
        let scope = self.device.push_error_scope(::wgpu::ErrorFilter::Validation);
        let shader = self.device.create_shader_module(::wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: match text {
                Source::Wgsl(text) => ::wgpu::ShaderSource::Wgsl(Cow::Borrowed(text)),
                Source::SpirV(words) => ::wgpu::ShaderSource::SpirV(Cow::Owned(words)),
            },
        });
        let group_count = bindings.last().map_or(0, |info| info.group + 1);
        let groups: Vec<::wgpu::BindGroupLayout> = (0..group_count)
            .map(|group| {
                let entries: Vec<::wgpu::BindGroupLayoutEntry> = bindings
                    .iter()
                    .filter(|info| info.group == group)
                    .map(|info| ::wgpu::BindGroupLayoutEntry {
                        binding: info.binding,
                        visibility: ::wgpu::ShaderStages::COMPUTE,
                        ty: ::wgpu::BindingType::Buffer {
                            ty: if info.uniform {
                                ::wgpu::BufferBindingType::Uniform
                            } else {
                                ::wgpu::BufferBindingType::Storage { read_only: !info.writable }
                            },
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(info.min_bytes),
                        },
                        count: None,
                    })
                    .collect();
                self.device.create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
                    label: Some(name),
                    entries: &entries,
                })
            })
            .collect();
        let layouts: Vec<Option<&::wgpu::BindGroupLayout>> = groups.iter().map(Some).collect();
        let pipeline_layout = self.device.create_pipeline_layout(&::wgpu::PipelineLayoutDescriptor {
            label: Some(name),
            bind_group_layouts: &layouts,
            immediate_size: immediate_bytes,
        });
        let pipeline = self.device.create_compute_pipeline(&::wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(name),
            compilation_options: ::wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        if let Some(error) = block_on(scope.pop()) {
            return Err(compile(error.to_string()));
        }
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let slot = self
            .kernels
            .get(handle as usize)
            .ok_or_else(|| compile(format!("the backend holds its {MAX_KERNELS} kernels already")))?;
        let program = Program {
            pipeline,
            workgroup_size: entry.workgroup_size,
            groups,
            bindings,
            immediate_bytes,
        };
        slot.store(Box::into_raw(Box::new(program)), Ordering::Release);
        Ok(KernelHandle(handle))
    }

    fn dispatch_kernel(
        &self,
        handle: KernelHandle,
        count: u32,
        args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        self.launch_by_position(handle, count, args, false)
    }

    fn dispatch_kernel_sync(
        &self,
        handle: KernelHandle,
        count: u32,
        args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        self.launch_by_position(handle, count, args, true)?;
        self.wait_done()?;
        self.check()
    }
}

/// A GL buffer of `bytes` bytes made on `device`'s own GL context and
/// handed to wgpu with the backend's usages and `extra`, which binds it like
/// any other buffer; its name is what [`gl_map_read`] maps.
fn gl_buffer(
    device: &::wgpu::Device,
    bytes: u64,
    extra: ::wgpu::BufferUsages,
) -> Result<(::wgpu::Buffer, NonZeroU32), BackendError> {
    let memory = |why: String| BackendError::Memory(format!("a GL buffer of {bytes} bytes: {why}"));
    // SAFETY: the hal device outlives its uses here, and the context lock
    // makes the GL context current on this thread for each GL call.
    let hal_device = unsafe { device.as_hal::<::wgpu::hal::api::Gles>() }
        .ok_or_else(|| memory("the device is not OpenGL ES".into()))?;
    let length = i32::try_from(bytes).map_err(|e| memory(e.to_string()))?;
    let name = {
        let gl = hal_device.context().lock();
        let raw = unsafe { gl.create_buffer() }.map_err(memory)?;
        unsafe {
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, Some(raw));
            gl.buffer_data_size(glow::SHADER_STORAGE_BUFFER, length, glow::DYNAMIC_COPY);
            gl.bind_buffer(glow::SHADER_STORAGE_BUFFER, None);
        }
        raw.0
    };
    let mut usage = ::wgpu::wgt::BufferUses::STORAGE_READ_WRITE
        | ::wgpu::wgt::BufferUses::UNIFORM
        | ::wgpu::wgt::BufferUses::COPY_SRC
        | ::wgpu::wgt::BufferUses::COPY_DST;
    if extra.contains(::wgpu::BufferUsages::INDIRECT) {
        usage |= ::wgpu::wgt::BufferUses::INDIRECT;
    }
    if extra.contains(::wgpu::BufferUsages::QUERY_RESOLVE) {
        usage |= ::wgpu::wgt::BufferUses::QUERY_RESOLVE;
    }
    let descriptor = ::wgpu::hal::BufferDescriptor {
        label: Some("flynnel gl"),
        size: bytes,
        usage,
        memory_flags: ::wgpu::hal::MemoryFlags::empty(),
    };
    // SAFETY: `name` is a live GL buffer of `bytes` bytes on this device's
    // context, and wgpu-hal takes it over, deleting it when wgpu drops it.
    let hal_buffer = unsafe { hal_device.buffer_from_raw(name, &descriptor, None) };
    drop(hal_device);
    // SAFETY: `hal_buffer` was made on this device and is not empty.
    let buffer = unsafe {
        device.create_buffer_from_hal::<::wgpu::hal::api::Gles>(
            hal_buffer,
            &::wgpu::BufferDescriptor {
                label: Some("flynnel gl"),
                size: bytes,
                usage: buffer_usages() | extra,
                mapped_at_creation: false,
            },
        )
    };
    Ok((buffer, name))
}

/// Copies `out.len()` bytes of the GL buffer `name` from `offset` with the
/// driver's glMapBufferRange. The barrier makes shader writes visible to
/// the map, and the map returns once they have landed.
fn gl_map_read(device: &::wgpu::Device, name: NonZeroU32, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
    let bytes = out.len();
    let memory = |why: String| BackendError::Memory(format!("reading {bytes} bytes of a GL buffer: {why}"));
    // SAFETY: as in `gl_buffer`; the mapping is read only by the copy and is
    // unmapped before the context lock is released.
    let hal_device = unsafe { device.as_hal::<::wgpu::hal::api::Gles>() }
        .ok_or_else(|| memory("the device is not OpenGL ES".into()))?;
    let start = i32::try_from(offset).map_err(|e| memory(e.to_string()))?;
    let length = i32::try_from(out.len()).map_err(|e| memory(e.to_string()))?;
    let gl = hal_device.context().lock();
    unsafe {
        gl.memory_barrier(glow::BUFFER_UPDATE_BARRIER_BIT);
        gl.bind_buffer(glow::COPY_READ_BUFFER, Some(glow::NativeBuffer(name)));
        let mapped = gl.map_buffer_range(glow::COPY_READ_BUFFER, start, length, glow::MAP_READ_BIT);
        if mapped.is_null() {
            let code = gl.get_error();
            gl.bind_buffer(glow::COPY_READ_BUFFER, None);
            return Err(memory(format!("glMapBufferRange gave no mapping, GL error {code:#x}")));
        }
        std::ptr::copy_nonoverlapping(mapped, out.as_mut_ptr(), out.len());
        gl.unmap_buffer(glow::COPY_READ_BUFFER);
        let code = gl.get_error();
        gl.bind_buffer(glow::COPY_READ_BUFFER, None);
        if code != glow::NO_ERROR {
            return Err(memory(format!("glUnmapBuffer left GL error {code:#x}")));
        }
    }
    Ok(())
}

/// glFinish on `device`'s GL context: returns once every GL command issued
/// so far has completed.
fn gl_finish(device: &::wgpu::Device) -> Result<(), BackendError> {
    // SAFETY: as in `gl_buffer`.
    let hal_device = unsafe { device.as_hal::<::wgpu::hal::api::Gles>() }
        .ok_or_else(|| BackendError::Launch("glFinish on a device that is not OpenGL ES".into()))?;
    let gl = hal_device.context().lock();
    unsafe { gl.finish() };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched::JobPlan;

    const HASH: &str = r#"
struct Args { n: u32, rounds: u32 }
var<immediate> args: Args;
@group(0) @binding(0) var<storage, read_write> words: array<u32>;

@compute @workgroup_size(64)
fn hash(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= args.n) { return; }
    var x = words[id.x];
    for (var r = 0u; r < args.rounds; r = r + 1u) {
        x = x * 1664525u + 1013904223u;
        x = x ^ (x >> 16u);
    }
    words[id.x] = x;
}
"#;

    /// The adapter list, once whichever test claimed it has published it:
    /// the tests run on parallel threads, and while one lists, the others
    /// are answered `DeviceUnavailable` at once.
    fn listed() -> &'static [::wgpu::Adapter] {
        match adapters() {
            Ok(list) => list,
            Err(BackendError::DeviceUnavailable(backend)) => {
                assert_eq!(backend, Backend::Wgpu { device_id: 0 });
                loop {
                    if let Some(list) = ADAPTERS.get() {
                        return &list.adapters;
                    }
                    std::thread::yield_now();
                }
            }
            Err(other) => panic!("listing the adapters: {other}"),
        }
    }

    /// The first CPU-type adapter, such as WARP on Windows or lavapipe on
    /// Linux, so the tests touch no GPU; `None` where the host has none.
    fn software_backend() -> Option<&'static WgpuBackend> {
        shared_software_backend().as_deref()
    }

    fn shared_software_backend() -> &'static Option<Arc<WgpuBackend>> {
        static SOFTWARE: ClaimOnce<Option<Arc<WgpuBackend>>> = ClaimOnce::new();
        loop {
            match SOFTWARE.get_or_claim(open_software_backend) {
                Some(backend) => return backend,
                None => std::thread::yield_now(),
            }
        }
    }

    fn open_software_backend() -> Option<Arc<WgpuBackend>> {
        let list = listed();
        let position = list
            .iter()
            .position(|adapter| adapter.get_info().device_type == ::wgpu::DeviceType::Cpu);
        match position {
            Some(position) => {
                let backend = WgpuBackend::open(position as u32).expect("the software adapter opens");
                eprintln!("wgpu tests on {} via {:?}", backend.info.name, backend.info.backend);
                Some(Arc::new(backend))
            }
            None => {
                eprintln!("wgpu tests: this host lists no CPU-type adapter among {} adapters, so they do not run", list.len());
                None
            }
        }
    }

    fn hash_cpu(words: &mut [u32], rounds: u32) {
        for word in words.iter_mut() {
            for _round in 0..rounds {
                let mixed = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *word = mixed ^ (mixed >> 16);
            }
        }
    }

    fn bytes_of(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    fn words_of(bytes: &[u8]) -> Vec<u32> {
        bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect()
    }

    #[test]
    fn a_wgsl_kernel_with_immediates_gives_the_cpus_bits() {
        let Some(backend) = software_backend() else { return };
        let n = 4096u32;
        let seeds: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let buffer = backend.alloc(u64::from(n) * 4).expect("alloc");
        backend.write(&buffer, 0, &bytes_of(&seeds)).expect("write");
        let kernel = backend.register_kernel("hash", HASH.as_bytes()).expect("the kernel compiles");
        backend
            .dispatch_kernel_sync(kernel, n, &[KernelArg::Buffer(&buffer), KernelArg::U32(n), KernelArg::U32(16)])
            .expect("the dispatch completes");
        let mut out = vec![0u8; n as usize * 4];
        backend.read(&buffer, 0, &mut out).expect("read");
        let mut expected = seeds;
        hash_cpu(&mut expected, 16);
        assert_eq!(words_of(&out), expected);
        let caps = backend.capabilities();
        assert!(caps.launch_latency_ns > 0, "a measured launch latency");
        assert!(caps.h2d_bw_bytes_per_sec > 0, "a measured upload rate");
    }

    #[test]
    fn numbers_are_uploaded_and_copied_out_as_the_type_they_are() {
        let Some(backend) = software_backend() else { return };
        let halve = r#"
@group(0) @binding(0) var<storage, read_write> numbers: array<f32>;
@compute @workgroup_size(16)
fn halve(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&numbers)) { numbers[id.x] = numbers[id.x] * 0.5; }
}
"#;
        let kernel = backend.register_kernel("halve", halve.as_bytes()).expect("compiles");
        let mut numbers: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let expected: Vec<f32> = numbers.iter().map(|n| n * 0.5).collect();
        let buffer = backend.upload(&numbers).expect("upload");
        assert_eq!(buffer.bytes(), 400);
        backend.dispatch_kernel_sync(kernel, 100, &[KernelArg::Buffer(&buffer)]).expect("dispatch");
        backend.copy_out(&buffer, &mut numbers).expect("copy out");
        assert_eq!(numbers, expected);

        let short = backend.copy_out(&buffer, &mut [0_u16; 100]).expect_err("200 bytes of 400");
        let why = short.to_string();
        assert!(why.contains("400 bytes does not fit 100 numbers of 2 bytes"), "{why}");
        assert!(matches!(backend.upload(&[1_u8, 2, 3]), Err(BackendError::Memory(_))));
        assert!(matches!(backend.upload::<f32>(&[]), Err(BackendError::Memory(_))));
    }

    #[test]
    fn a_host_slice_binds_as_a_read_only_buffer() {
        let Some(backend) = software_backend() else { return };
        let copy = r#"
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> dest: array<u32>;
@compute @workgroup_size(32)
fn copy(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&dest)) { dest[id.x] = source[id.x] + 1u; }
}
"#;
        let words: Vec<u32> = (0..100).collect();
        let to = backend.alloc(400).expect("alloc");
        let kernel = backend.register_kernel("copy", copy.as_bytes()).expect("compiles");
        backend
            .dispatch_kernel_sync(kernel, 100, &[KernelArg::HostSlice(&bytes_of(&words)), KernelArg::Buffer(&to)])
            .expect("dispatch");
        let mut out = vec![0u8; 400];
        backend.read(&to, 0, &mut out).expect("read");
        assert_eq!(words_of(&out), words.iter().map(|w| w + 1).collect::<Vec<_>>());
    }

    #[test]
    fn a_write_on_one_thread_survives_another_threads_first_launch_on_the_buffer() {
        let Some(backend) = software_backend() else { return };
        let touch = r#"
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> sink: array<u32>;
@compute @workgroup_size(64)
fn touch(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&sink)) { sink[id.x] = source[id.x]; }
}
"#;
        let kernel = backend.register_kernel("touch", touch.as_bytes()).expect("compiles");
        let n = 256u32;
        let words: Vec<u32> = (1..=n).collect();
        let data = bytes_of(&words);
        let sink = backend.alloc(u64::from(n) * 4).expect("alloc");
        let rounds = 1000;
        let mut lost = 0;
        for _round in 0..rounds {
            let buffer = backend.alloc(u64::from(n) * 4).expect("alloc");
            let arrived = std::sync::atomic::AtomicU32::new(0);
            let meet = || {
                arrived.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                while arrived.load(std::sync::atomic::Ordering::Acquire) < 2 {
                    std::hint::spin_loop();
                }
            };
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    meet();
                    backend.write(&buffer, 0, &data).expect("write");
                });
                meet();
                backend
                    .dispatch_kernel_sync(kernel, n, &[KernelArg::Buffer(&buffer), KernelArg::Buffer(&sink)])
                    .expect("dispatch");
            });
            let mut out = vec![0u8; data.len()];
            backend.read(&buffer, 0, &mut out).expect("read");
            if out != data {
                lost += 1;
            }
        }
        assert_eq!(lost, 0, "{lost} of {rounds} writes made beside another thread's first launch on the buffer were lost");
    }

    #[test]
    fn refusals_name_what_was_wrong() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("hash", HASH.as_bytes()).expect("compiles");
        let buffer = backend.alloc(64).expect("alloc");
        match backend.dispatch_kernel_sync(kernel, 16, &[KernelArg::U32(16), KernelArg::U32(1)]) {
            Err(BackendError::Launch(message)) => assert!(message.contains("binds 1 buffers (words (0:0)) and was given 0"), "{message}"),
            other => panic!("a launch with no buffer: {other:?}"),
        }
        assert!(matches!(
            backend.dispatch_kernel_sync(kernel, 16, &[KernelArg::DevicePtr(0)]),
            Err(BackendError::NotSupported)
        ));
        assert!(matches!(
            backend.dispatch_kernel(KernelHandle(999), 1, &[KernelArg::Buffer(&buffer)]),
            Err(BackendError::Launch(_))
        ));
        match backend.register_kernel("broken", b"@compute fn broken( {") {
            Err(BackendError::KernelCompile(message)) => assert!(message.contains("broken"), "{message}"),
            other => panic!("a kernel that does not parse: {other:?}"),
        }
        match backend.register_kernel("missing", HASH.as_bytes()) {
            Err(BackendError::KernelCompile(message)) => assert!(message.contains("no compute entry point named `missing`"), "{message}"),
            other => panic!("a missing entry point: {other:?}"),
        }
        let mut odd = [0u8; 6];
        assert!(matches!(backend.read(&buffer, 0, &mut odd), Err(BackendError::Memory(_))));
        assert!(matches!(backend.alloc(10), Err(BackendError::Memory(_))));
    }

    #[test]
    fn a_buffer_of_another_backend_is_refused() {
        let Some(backend) = software_backend() else { return };
        let mut theirs = backend.alloc(64).expect("alloc");
        theirs.owner = 0;
        let mut out = [0u8; 4];
        assert!(matches!(backend.read(&theirs, 0, &mut out), Err(BackendError::NotSupported)));
        let kernel = backend.register_kernel("hash", HASH.as_bytes()).expect("compiles");
        assert!(matches!(
            backend.dispatch_kernel(kernel, 1, &[KernelArg::Buffer(&theirs), KernelArg::U32(1), KernelArg::U32(1)]),
            Err(BackendError::NotSupported)
        ));
    }

    #[test]
    fn warp_takes_one_device_at_a_time() {
        let Some(backend) = software_backend() else { return };
        if !is_warp(&backend.info) {
            return;
        }
        assert!(matches!(
            WgpuBackend::open(backend.device_id),
            Err(BackendError::DeviceUnavailable(Backend::Wgpu { .. }))
        ));
    }

    #[cfg(not(target_vendor = "apple"))]
    #[test]
    fn a_spirv_kernel_gives_what_its_wgsl_gives() {
        let Some(backend) = software_backend() else { return };
        let module = naga::front::wgsl::parse_str(HASH).expect("parses");
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .expect("validates");
        let words = naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .expect("writes SPIR-V");
        let spirv: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let kernel = backend.register_kernel("hash", &spirv).expect("the SPIR-V compiles");
        let seeds: Vec<u32> = (0..256).map(|i| i * 7 + 1).collect();
        let buffer = backend.alloc(1024).expect("alloc");
        backend.write(&buffer, 0, &bytes_of(&seeds)).expect("write");
        backend
            .dispatch_kernel_sync(kernel, 256, &[KernelArg::Buffer(&buffer), KernelArg::U32(256), KernelArg::U32(3)])
            .expect("dispatch");
        let mut out = vec![0u8; 1024];
        backend.read(&buffer, 0, &mut out).expect("read");
        let mut expected = seeds;
        hash_cpu(&mut expected, 3);
        assert_eq!(words_of(&out), expected);
    }

    const MAPPED: &str = r#"
struct Params { add: u32, scale: u32, unused_a: u32, unused_b: u32 }
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(1) @binding(2) var<storage, read_write> dest: array<u32>;
@group(1) @binding(0) var<uniform> params: Params;

@compute @workgroup_size(16)
fn mapped(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&dest)) { dest[id.x] = source[id.x] * params.scale + params.add; }
}
"#;

    const CELLS: &str = r#"
struct Args { width: u32 }
var<immediate> args: Args;
@group(0) @binding(0) var<storage, read_write> cells: array<u32>;

@compute @workgroup_size(4, 2)
fn fill_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    cells[id.y * args.width + id.x] += 1u;
}
"#;

    fn read_words(backend: &WgpuBackend, buffer: &WgpuBuffer) -> Vec<u32> {
        let mut out = vec![0u8; buffer.bytes() as usize];
        backend.read(buffer, 0, &mut out).expect("read");
        words_of(&out)
    }

    /// What a launch's refusal says.
    fn refusal(backend: &WgpuBackend, kernel: KernelHandle, launch: &Launch<'_>) -> String {
        match backend.launch_sync(kernel, launch) {
            Err(BackendError::Launch(message)) => message,
            other => panic!("expected a refused launch: {other:?}"),
        }
    }

    #[test]
    fn a_launch_binds_by_name_and_by_group_and_binding() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("mapped", MAPPED.as_bytes()).expect("compiles");
        let info = backend.binding_info(kernel).expect("info");
        let shape: Vec<_> = info.iter().map(|b| (b.name.as_str(), b.group, b.binding, b.writable, b.uniform)).collect();
        assert_eq!(
            shape,
            [("source", 0, 0, false, false), ("params", 1, 0, false, true), ("dest", 1, 2, true, false)]
        );
        assert_eq!(info[0].min_bytes, 4, "a runtime-sized array counts as one element");
        assert_eq!(info[1].min_bytes, 16);
        assert_eq!(backend.workgroup_size(kernel).expect("size"), [16, 1, 1]);
        let words: Vec<u32> = (0..100).collect();
        let source = backend.alloc(400).expect("alloc");
        backend.write(&source, 0, &bytes_of(&words)).expect("write");
        let dest = backend.alloc(400).expect("alloc");
        let params = bytes_of(&[5, 3]);
        let report = backend
            .launch_sync(
                kernel,
                &Launch {
                    bindings: &[
                        ("source", Binding::Buffer(&source)),
                        ("1:2", Binding::Buffer(&dest)),
                        ("params", Binding::Host(&params)),
                    ],
                    size: LaunchSize::Invocations([100, 1, 1]),
                    immediates: &[],
                    timed: false,
                },
            )
            .expect("the launch completes");
        assert_eq!(report.workgroups, [7, 1, 1]);
        assert_eq!(report.device_ns, None);
        let expected: Vec<u32> = words.iter().map(|w| w * 3 + 5).collect();
        assert_eq!(read_words(backend,&dest), expected);

        let by_position = backend.alloc(400).expect("alloc");
        backend
            .dispatch_kernel_sync(
                kernel,
                100,
                &[KernelArg::Buffer(&source), KernelArg::HostSlice(&params), KernelArg::Buffer(&by_position)],
            )
            .expect("positional arguments fill group, then binding order");
        assert_eq!(read_words(backend,&by_position), expected);
    }

    #[test]
    fn a_kernel_binds_only_what_its_entry_point_uses() {
        let Some(backend) = software_backend() else { return };
        let module = r#"
@group(0) @binding(0) var<storage, read_write> first: array<u32>;
@group(0) @binding(1) var<storage, read_write> second: array<u32>;
@compute @workgroup_size(4)
fn fill_first(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&first)) { first[id.x] = 7u; }
}
@compute @workgroup_size(8)
fn fill_second(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&second)) { second[id.x] = 9u; }
}
"#;
        let fill_first = backend.register_kernel("fill_first", module.as_bytes()).expect("compiles");
        let fill_second = backend.register_kernel("fill_second", module.as_bytes()).expect("compiles");
        let names = |kernel| -> Vec<String> {
            backend.binding_info(kernel).expect("info").into_iter().map(|info| info.name).collect()
        };
        assert_eq!(names(fill_first), ["first"]);
        assert_eq!(names(fill_second), ["second"]);
        assert_eq!(backend.workgroup_size(fill_second).expect("size"), [8, 1, 1]);
        let a = backend.alloc(64).expect("alloc");
        let b = backend.alloc(64).expect("alloc");
        backend.dispatch_kernel_sync(fill_first, 16, &[KernelArg::Buffer(&a)]).expect("one buffer");
        backend.dispatch_kernel_sync(fill_second, 16, &[KernelArg::Buffer(&b)]).expect("one buffer");
        assert_eq!(read_words(backend,&a), [7u32; 16]);
        assert_eq!(read_words(backend,&b), [9u32; 16]);
    }

    #[test]
    fn array_length_counts_what_a_launch_binds() {
        let Some(backend) = software_backend() else { return };
        let module = r#"
@group(0) @binding(0) var<storage, read_write> measured: array<u32>;
@group(0) @binding(1) var<storage, read_write> lengths: array<u32>;
@compute @workgroup_size(1)
fn measure() { lengths[0] = arrayLength(&measured); }
"#;
        let kernel = backend.register_kernel("measure", module.as_bytes()).expect("compiles");
        let lengths = backend.alloc(4).expect("alloc");
        let length_of = |resource: Binding<'_>| {
            backend
                .launch_sync(
                    kernel,
                    &Launch {
                        bindings: &[("measured", resource), ("lengths", Binding::Buffer(&lengths))],
                        size: LaunchSize::Workgroups([1, 1, 1]),
                        immediates: &[],
                        timed: false,
                    },
                )
                .expect("the launch completes");
            read_words(backend,&lengths)[0]
        };
        let whole = backend.alloc(64).expect("alloc");
        assert_eq!(length_of(Binding::Buffer(&whole)), 16);
        let alignment = u64::from(backend.limits().min_storage_buffer_offset_alignment);
        let wide = backend.alloc(alignment + 64).expect("alloc");
        assert_eq!(length_of(Binding::Range { buffer: &wide, offset: alignment, size: 32 }), 8);
        assert_eq!(length_of(Binding::Host(&[1, 2, 3, 4, 5, 6])), 2, "6 bytes pad to 2 words");
    }

    #[test]
    fn a_launch_dispatches_in_three_dimensions() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("fill_cells", CELLS.as_bytes()).expect("compiles");
        assert_eq!(backend.workgroup_size(kernel).expect("size"), [4, 2, 1]);
        let width = bytes_of(&[8]);
        for size in [LaunchSize::Workgroups([2, 3, 1]), LaunchSize::Invocations([7, 5, 1])] {
            let cells = backend.alloc(4 * 8 * 6).expect("alloc");
            let report = backend
                .launch_sync(
                    kernel,
                    &Launch {
                        bindings: &[("cells", Binding::Buffer(&cells))],
                        size,
                        immediates: &width,
                        timed: false,
                    },
                )
                .expect("the launch completes");
            assert_eq!(report.workgroups, [2, 3, 1], "{size:?}");
            assert_eq!(read_words(backend,&cells), [1u32; 48], "{size:?}");
        }
    }

    #[test]
    fn an_indirect_launch_reads_its_counts_from_a_buffer() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("fill_cells", CELLS.as_bytes()).expect("compiles");
        let counts = backend.alloc_indirect(16).expect("alloc");
        backend.write(&counts, 0, &bytes_of(&[0, 2, 3, 1])).expect("write");
        let cells = backend.alloc(4 * 8 * 6).expect("alloc");
        let width = bytes_of(&[8]);
        let bindings = [("cells", Binding::Buffer(&cells))];
        let plain = backend.alloc(16).expect("alloc");
        let launch = |buffer, offset| Launch {
            bindings: &bindings,
            size: LaunchSize::Indirect { buffer, offset },
            immediates: &width,
            timed: false,
        };
        let report = backend.launch_sync(kernel, &launch(&counts, 4)).expect("the launch completes");
        assert_eq!(report.workgroups, [0, 0, 0]);
        assert_eq!(read_words(backend,&cells), [1u32; 48]);
        let message = refusal(backend,kernel, &launch(&plain, 0));
        assert!(message.contains("alloc_indirect"), "{message}");
        assert!(matches!(backend.launch_sync(kernel, &launch(&counts, 8)), Err(BackendError::Memory(_))));
    }

    #[test]
    fn a_timed_launch_reports_the_device_time_where_it_can() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("hash", HASH.as_bytes()).expect("compiles");
        let n = 4096u32;
        let buffer = backend.alloc(u64::from(n) * 4).expect("alloc");
        let args = bytes_of(&[n, 64]);
        let bindings = [("words", Binding::Buffer(&buffer))];
        let launch = Launch {
            bindings: &bindings,
            size: LaunchSize::Invocations([u64::from(n), 1, 1]),
            immediates: &args,
            timed: true,
        };
        let report = backend.launch_sync(kernel, &launch).expect("the launch completes");
        if backend.device.features().contains(::wgpu::Features::TIMESTAMP_QUERY) {
            let device_ns = report.device_ns.expect("a device with timestamps gives a time");
            assert!(device_ns.is_finite() && device_ns > 0.0, "{device_ns}");
        } else {
            assert_eq!(report.device_ns, None);
        }
        match backend.launch(kernel, &launch) {
            Err(BackendError::Launch(message)) => assert!(message.contains("launch_sync"), "{message}"),
            other => panic!("launch took a timed launch: {other:?}"),
        }
    }

    #[test]
    fn named_launches_refuse_with_the_names_involved() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("mapped", MAPPED.as_bytes()).expect("compiles");
        let source = backend.alloc(64).expect("alloc");
        let dest = backend.alloc(64).expect("alloc");
        let small = backend.alloc(4).expect("alloc");
        let params = backend.alloc(16).expect("alloc");
        fn launch<'a>(bindings: &'a [(&'a str, Binding<'a>)]) -> Launch<'a> {
            Launch { bindings, size: LaunchSize::Workgroups([1, 1, 1]), immediates: &[], timed: false }
        }
        fn whole<'a>(name: &'a str, buffer: &'a WgpuBuffer) -> (&'a str, Binding<'a>) {
            (name, Binding::Buffer(buffer))
        }
        let source_bound = whole("source", &source);
        let dest_bound = whole("dest", &dest);
        let params_bound = whole("params", &params);
        for (bindings, expected) in [
            (vec![whole("nope", &source)], "no binding named nope; it uses source (0:0), params (1:0), dest (1:2)"),
            (vec![whole("9:9", &source)], "no binding 9:9; it uses source (0:0)"),
            (vec![whole("x:1", &source)], "x:1 is neither a binding's name nor group:binding"),
            (vec![source_bound, whole("0:0", &source)], "0:0 names source (0:0), which another resource already binds"),
            (vec![source_bound], "no resource was given for params (1:0), dest (1:2)"),
            (vec![source_bound, dest_bound, whole("params", &small)], "params (1:0) takes at least 16 bytes and was given 4"),
        ] {
            let message = refusal(backend,kernel, &launch(&bindings));
            assert!(message.contains(expected), "{message}, expected {expected}");
        }
        let alignment = u64::from(backend.limits().min_storage_buffer_offset_alignment);
        if alignment > 1 {
            let off_alignment = [
                source_bound,
                params_bound,
                ("dest", Binding::Range { buffer: &dest, offset: alignment + 1, size: 4 }),
            ];
            let message = refusal(backend,kernel, &launch(&off_alignment));
            assert!(message.contains(&format!("at multiples of {alignment}")), "{message}");
        }
        let odd = [source_bound, params_bound, ("dest", Binding::Range { buffer: &dest, offset: 0, size: 6 })];
        let message = refusal(backend,kernel, &launch(&odd));
        assert!(message.contains("a nonzero multiple of 4"), "{message}");
        let past = [source_bound, params_bound, ("dest", Binding::Range { buffer: &dest, offset: 0, size: 68 })];
        let message = refusal(backend,kernel, &launch(&past));
        assert!(message.contains("past a buffer of 64"), "{message}");
        let every = [source_bound, params_bound, dest_bound];
        let too_many = backend.limits().max_compute_workgroups_per_dimension + 1;
        let message = refusal(
            backend,
            kernel,
            &Launch { size: LaunchSize::Workgroups([too_many, 1, 1]), ..launch(&every) },
        );
        assert!(message.contains("past the device's"), "{message}");
        let message = refusal(backend,kernel, &Launch { immediates: &[0; 4], ..launch(&every) });
        assert!(message.contains("holds 0 bytes and 4 were given"), "{message}");
        let mut theirs = backend.alloc(64).expect("alloc");
        theirs.owner = 0;
        let foreign = [source_bound, params_bound, whole("dest", &theirs)];
        assert!(matches!(backend.launch_sync(kernel, &launch(&foreign)), Err(BackendError::NotSupported)));
    }

    #[test]
    fn kernels_a_launch_cannot_size_or_bind_are_refused_by_entry_point() {
        let Some(backend) = software_backend() else { return };
        let overridden = "override across: u32 = 4;\n@compute @workgroup_size(across) fn sized() {}";
        match backend.register_kernel("sized", overridden.as_bytes()) {
            Err(BackendError::KernelCompile(message)) => assert!(message.contains("an override sets its workgroup size"), "{message}"),
            other => panic!("an override-sized kernel: {other:?}"),
        }
        let module = r#"
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn reads_picture() {
    out[0] = u32(textureLoad(picture, vec2<u32>(0u, 0u), 0).x);
}
@compute @workgroup_size(1) fn writes_only() { out[0] = 1u; }
"#;
        match backend.register_kernel("reads_picture", module.as_bytes()) {
            Err(BackendError::KernelCompile(message)) => assert!(message.contains("texture or sampler"), "{message}"),
            other => panic!("a kernel that reads a texture: {other:?}"),
        }
        let kernel = backend.register_kernel("writes_only", module.as_bytes()).expect("its entry point uses no texture");
        let out = backend.alloc(4).expect("alloc");
        backend.dispatch_kernel_sync(kernel, 1, &[KernelArg::Buffer(&out)]).expect("dispatch");
        assert_eq!(read_words(backend,&out), [1]);
    }

    const FOLD: &str = r#"
struct Args { value: u32 }
var<immediate> args: Args;
@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@compute @workgroup_size(1)
fn fold() { state[0] = state[0] * 31u + args.value; }
"#;

    /// Folds `values` into a new buffer by launches a result can tell apart
    /// only in their order, some waiting, some not, with a write that replaces
    /// the state among them, some after the submission thread has gone to
    /// sleep, and reads it back against the same fold on the CPU.
    fn fold_in_order(backend: &WgpuBackend, kernel: KernelHandle, values: std::ops::Range<u32>) {
        let state = backend.alloc(4).expect("alloc");
        let mut expected = 0u32;
        for value in values {
            let args = [KernelArg::Buffer(&state), KernelArg::U32(value)];
            if value.is_multiple_of(50) {
                backend.dispatch_kernel_sync(kernel, 1, &args).expect("a launch that waits");
            } else {
                backend.dispatch_kernel(kernel, 1, &args).expect("a launch that does not");
            }
            expected = expected.wrapping_mul(31).wrapping_add(value);
            if value.is_multiple_of(64) {
                backend.write(&state, 0, &bytes_of(&[value])).expect("write");
                expected = value;
            }
            if value.is_multiple_of(40) {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        assert_eq!(read_words(backend, &state), [expected]);
    }

    #[test]
    fn launches_reach_the_queue_in_order_in_either_mode() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("fold", FOLD.as_bytes()).expect("compiles");
        for mode in [SubmitMode::Thread, SubmitMode::Inline, SubmitMode::Thread] {
            backend.set_submit_mode(mode);
            fold_in_order(backend, kernel, 1..200);
        }
    }

    #[test]
    fn a_refused_take_of_warp_leaves_it_held() {
        // Opened first, so a WARP device is the shared one and this test's own
        // take cannot refuse its open.
        let shared = shared_software_backend();
        let held = WarpHold::take();
        assert!(held.is_some() || shared.is_some(), "only a live hold can refuse the first take");
        assert!(WarpHold::take().is_none(), "something holds WARP, so a take is refused");
        assert!(WarpHold::take().is_none(), "and the refusal left it held");
    }

    #[test]
    fn a_wait_finishes_what_a_launch_that_does_not_wait_submitted() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("fold", FOLD.as_bytes()).expect("compiles");
        let state = backend.alloc(4).expect("alloc");
        backend
            .dispatch_kernel(kernel, 1, &[KernelArg::Buffer(&state), KernelArg::U32(7)])
            .expect("a launch that does not wait");
        let done = Arc::new(AtomicBool::new(false));
        let for_callback = Arc::clone(&done);
        backend.queue.on_submitted_work_done(move || for_callback.store(true, Ordering::Release));
        backend.wait().expect("the wait");
        assert!(done.load(Ordering::Acquire), "the work submitted before the wait has finished");
    }

    #[test]
    fn threads_launching_at_once_each_keep_their_own_order() {
        let Some(backend) = software_backend() else { return };
        let kernel = backend.register_kernel("fold", FOLD.as_bytes()).expect("compiles");
        backend.set_submit_mode(SubmitMode::Thread);
        std::thread::scope(|scope| {
            for thread in 0..4u32 {
                scope.spawn(move || {
                    fold_in_order(backend, kernel, (1 + thread * 1000)..(150 + thread * 1000));
                });
            }
        });
    }

    #[test]
    fn open_measures_what_it_chooses_the_mode_from() {
        let Some(backend) = software_backend() else { return };
        assert!(backend.measured_submit_ns() > 0, "a measured submit");
        assert!(matches!(backend.measured_hop_ns(), Some(hop) if hop > 0), "a measured hop");
        let micros = Duration::from_micros;
        assert_eq!(mode_for(micros(30), Some(micros(12))), SubmitMode::Thread);
        assert_eq!(mode_for(micros(12), Some(micros(12))), SubmitMode::Inline);
        assert_eq!(mode_for(micros(5), Some(micros(12))), SubmitMode::Inline);
        assert_eq!(mode_for(micros(30), None), SubmitMode::Inline);
    }

    /// The CPU side of `placement_races_the_device_against_the_cpu`: the
    /// kernel's hash over host words given as `[U64 address, U32 words, U32
    /// rounds]`.
    fn hash_host_words(_count: u32, args: &[KernelArg<'_>]) {
        let [KernelArg::U64(address), KernelArg::U32(words), KernelArg::U32(rounds)] = *args else {
            panic!("the CPU side's arguments: {args:?}");
        };
        // SAFETY: the test passes a live Vec it does not touch while
        // dispatch_accel, which blocks on this call, runs.
        let host = unsafe { std::slice::from_raw_parts_mut(address as *mut u32, words as usize) };
        hash_cpu(host, rounds);
    }

    #[test]
    fn placement_races_the_device_against_the_cpu() {
        use crate::backend::accel_op::{bind_accel_kernel, dispatch_accel, register_accel_op, unregister_accel_op};
        use crate::backend::BackendRef;
        use crate::backend::registry::{register_backend, unregister_backend};
        use crate::sched::call_site::Placement;
        let Some(backend) = shared_software_backend() else { return };
        let registered: BackendRef = Arc::clone(backend) as BackendRef;
        register_backend(Arc::clone(&registered));
        let id = backend.id();
        let n = 4096u32;
        let rounds = 8u32;
        let seeds: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let mut expected = seeds.clone();
        hash_cpu(&mut expected, rounds);
        let op = register_accel_op("flynnel.test.wgpu.hash", 4, hash_host_words);
        bind_accel_kernel(op, id, "hash", HASH.as_bytes()).expect("the kernel binds");
        let plan = JobPlan::bare(0, n).with_backend(id);
        let mut raced = 0;
        let mut kept_to_one = 0;
        for round in 0..12 {
            let mut host = seeds.clone();
            let device = backend.alloc(u64::from(n) * 4).expect("alloc");
            backend.write(&device, 0, &bytes_of(&seeds)).expect("write");
            let report = dispatch_accel(
                &plan,
                op,
                n,
                &[KernelArg::U64(host.as_mut_ptr() as u64), KernelArg::U32(n), KernelArg::U32(rounds)],
                &[KernelArg::Buffer(&device), KernelArg::U32(n), KernelArg::U32(rounds)],
            );
            assert!(!report.fell_back, "round {round}: {:?}", report.fallback_error);
            assert_eq!(report.backend, Some(id));
            if report.cpu_ns.is_some() {
                assert_eq!(host, expected, "round {round}: the CPU side's words");
            }
            if report.backend_ns.is_some() {
                assert_eq!(read_words(backend, &device), expected, "round {round}: the device's words");
            }
            match report.placement {
                Placement::Race => raced += 1,
                Placement::Cpu | Placement::Backend => kept_to_one += 1,
            }
        }
        assert!(raced > 0, "a cold site races both sides");
        assert!(kept_to_one > 0, "a warm site keeps to the side that won");
        assert!(unregister_accel_op(op));
        assert!(unregister_backend(&registered));
    }

    #[test]
    fn the_backend_never_waits_with_a_timeout() {
        let source = include_str!("wgpu.rs");
        let timed = ["timeout", ": Some"].concat();
        assert!(!source.contains(&timed), "a wait in the backend carries a timeout");
        let waits = source.matches(&["PollType::", "wait_indefinitely"].concat()).count();
        assert_eq!(waits, 1, "wait_done is the backend's only wait");
    }
}
