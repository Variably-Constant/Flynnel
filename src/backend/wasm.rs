//! Reference WebAssembly backend built on wasmtime. Compiled only
//! when the `wasm-reference` Cargo feature is enabled.
//!
//! One wasmtime `Engine` is shared across kernels; each
//! `register_kernel` compiles the `.wasm` bytes, instantiates a
//! fresh per-kernel `Store<()>` with empty host imports, and looks
//! up the named typed export. [`WasmBackend::call`] runs it and
//! returns what it returns, as a Rust number. `dispatch_kernel` runs it
//! and drops the result, since the trait has no place for one; its `count`
//! parameter is ignored (WASM kernels are single-threaded scalar).
//! `dispatch_one` uses the same persistent-worker-thread shape as the
//! CUDA backend. `dispatch_parallel_for` is host-side fan-out through
//! [`crate::sched::par_iter::for_each_chunk`] over a Rust closure,
//! not a WASM kernel. [`WasmBackend::call_many`] runs a WASM kernel many
//! times on the workers, each of them with a copy of the module.
//!
//! Arrays go through a module's memory. [`WasmBackend::instance`]
//! makes a copy of the module with a memory of its own, whose
//! [`WasmInstance::write`] and [`WasmInstance::read`] copy numbers in
//! and out around a call.
//!
//! Use for sandboxed portable kernels (plugins, user-supplied
//! transforms, browser / WASI targets). Compilation (cranelift
//! JIT) is paid once at `register_kernel`; per-launch cost is a
//! sandboxed function call.
//!
//! Wire types: `I32` / `I64` / `F32` / `F64` pass as scalars,
//! `U32` / `U64` as their signed bit patterns, `DevicePtr` as an
//! unvalidated `i32` linear-memory offset. `HostSlice` returns
//! [`BackendError::NotSupported`].

#![allow(clippy::missing_errors_doc)]

use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::panic::Location;
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use wasmtime::{Engine, Instance, Memory, Module, Store, ValRaw, ValType};

use crate::backend::number::{bytes_of, fill};
use crate::backend::{
    Backend, BackendCapabilities, BackendError, DispatchBackend, KernelArg, KernelHandle, Number,
};
use crate::sched::call_site::site_for_location;
use crate::sched::kernel_jobs::timed_by_block;
use crate::sched::notify_ring::{NotifyHub, NotifySender};
use crate::sched::par_iter::{for_each_chunk_indexed_min_leaf, last_background_stopped};
use crate::sched::plan::JobPlan;
use returned::Returned;

mod arrays;
mod engine;

pub use arrays::WasmArray;

/// Boxed closure shape the persistent worker thread consumes from
/// the `dispatch_one` channel.
type WorkItem = Box<dyn FnOnce() + Send + 'static>;

/// Stored per registered kernel.
///
/// `shared` is the store every thread dispatches through, and the lock
/// on it is what a wasmtime store requires rather than a choice: a
/// store is not `Sync` and the call takes a mutable one, so two
/// dispatches of one kernel take turns. `module` and `export` are what
/// a thread needs to build a store of its own instead, which is what
/// [`crate::sched::levers::wasm_local_store`] turns on.
struct KernelEntry {
    shared: Mutex<SharedInstance>,
    module: Module,
    export: String,
}

/// A store and the function resolved in it. The store keeps the
/// module's memory alive while the wrapper holds the function.
struct SharedInstance {
    store: Store<()>,
    function: Function,
}

impl SharedInstance {
    /// `func` in `store`, with its signature read from its type once.
    fn new(store: Store<()>, func: wasmtime::Func) -> Self {
        let function = Function::new(&store, func);
        Self { store, function }
    }
}

/// A function of a module, with its signature as a call checks it.
struct Function {
    func: wasmtime::Func,
    /// Each parameter's type, read once from the function's type; a
    /// parameter no [`KernelArg`] can supply reads `None`.
    params: Box<[Option<WasmType>]>,
    /// Each result's type, or `None` when one of them is a type no
    /// [`WasmValue`] can hold.
    results: Option<Arc<[WasmType]>>,
    /// The slots a call needs: one per parameter or result, whichever
    /// is more.
    slots: usize,
}

/// The text of the [`BackendError::Launch`] that [`WasmBackend::call_many`] and
/// [`WasmBackend::call_arrays`] return when their plan is
/// [in the background](JobPlan::in_background) and the dispatch stopped before
/// every call had run.
pub const BACKGROUND_STOPPED: &str =
    "the plan is in the background and stopped before every call had run";

/// One of WebAssembly's four types of numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmType {
    /// A 32-bit integer, signed or unsigned.
    I32,
    /// A 64-bit integer, signed or unsigned.
    I64,
    /// A 32-bit float.
    F32,
    /// A 64-bit float.
    F64,
}

/// What a WebAssembly function takes and what it returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmSignature {
    /// The type of each parameter, in order.
    pub parameters: Vec<WasmType>,
    /// The type of each value that the function returns, in order.
    pub results: Vec<WasmType>,
}

impl WasmType {
    /// The parameter type `ty` as a scalar, or `None` for one no
    /// argument can supply, such as a vector or a reference.
    fn of(ty: &ValType) -> Option<Self> {
        match ty {
            ValType::I32 => Some(Self::I32),
            ValType::I64 => Some(Self::I64),
            ValType::F32 => Some(Self::F32),
            ValType::F64 => Some(Self::F64),
            _ => None,
        }
    }

    /// `arg` as the scalar it contains and its raw slot, or `None` for an
    /// argument a wasm kernel cannot take.
    fn raw(arg: &KernelArg<'_>) -> Option<(Self, ValRaw)> {
        Some(match arg {
            KernelArg::I32(v) => (Self::I32, ValRaw::i32(*v)),
            KernelArg::I64(v) => (Self::I64, ValRaw::i64(*v)),
            KernelArg::U32(v) => (Self::I32, ValRaw::i32(*v as i32)),
            KernelArg::U64(v) => (Self::I64, ValRaw::i64(*v as i64)),
            KernelArg::F32(v) => (Self::F32, ValRaw::f32(v.to_bits())),
            KernelArg::F64(v) => (Self::F64, ValRaw::f64(v.to_bits())),
            KernelArg::DevicePtr(p) => (Self::I32, ValRaw::i32(*p as i32)),
            KernelArg::HostSlice(_) | KernelArg::Buffer(_) => return None,
        })
    }

    /// `types` as Rust writes what a function returns: `()`, `i32`,
    /// `(i64, f32)`.
    fn list(types: &[Self]) -> String {
        let names: Vec<&str> = types
            .iter()
            .map(|ty| match ty {
                Self::I32 => "i32",
                Self::I64 => "i64",
                Self::F32 => "f32",
                Self::F64 => "f64",
            })
            .collect();
        match names[..] {
            [one] => one.to_string(),
            _ => format!("({})", names.join(", ")),
        }
    }
}

mod returned {
    use super::WasmType;
    use wasmtime::ValRaw;

    /// How the values a function returns become `Self`.
    pub trait Returned: Default {
        /// Whether a function that returns `types` returns a `Self`.
        fn holds(types: &[WasmType]) -> bool;
        /// What a function that returns such `types` left in `slots`.
        fn read(types: &[WasmType], slots: &[ValRaw]) -> Self;
    }
}

/// What a call of a WebAssembly function returns in Rust.
///
/// | Type | What the function returns |
/// |---|---|
/// | `()` | Nothing. |
/// | `i32`, `u32`, `usize`, `bool` | One `i32`. |
/// | `i64`, `u64` | One `i64`. |
/// | `f32` | One `f32`. |
/// | `f64` | One `f64`. |
/// | `Vec<WasmValue>` | Any number of values, for a function with several or with a type known only when the program runs. |
///
/// WebAssembly has one type for signed and unsigned integers and none for
/// pointers and `bool`. A function that returns a `u32` in its own
/// language returns an `i32` with the same bits, one that returns a
/// pointer an `i32` with a position in the module's memory, and one that
/// returns a `bool` an `i32` that is 0 for `false`.
pub trait WasmReturn: Returned {}

macro_rules! returned_numbers {
    ($($number:ty: $ty:ident, $read:expr;)+) => {$(
        impl WasmReturn for $number {}

        impl Returned for $number {
            fn holds(types: &[WasmType]) -> bool {
                types == [WasmType::$ty]
            }

            fn read(_types: &[WasmType], slots: &[ValRaw]) -> Self {
                $read(slots[0])
            }
        }
    )+};
}

returned_numbers! {
    i32: I32, |raw: ValRaw| raw.get_i32();
    u32: I32, |raw: ValRaw| raw.get_u32();
    usize: I32, |raw: ValRaw| raw.get_u32() as usize;
    bool: I32, |raw: ValRaw| raw.get_i32() != 0;
    i64: I64, |raw: ValRaw| raw.get_i64();
    u64: I64, |raw: ValRaw| raw.get_u64();
    f32: F32, |raw: ValRaw| f32::from_bits(raw.get_f32());
    f64: F64, |raw: ValRaw| f64::from_bits(raw.get_f64());
}

impl WasmReturn for () {}

impl Returned for () {
    fn holds(types: &[WasmType]) -> bool {
        types.is_empty()
    }

    fn read(_types: &[WasmType], _slots: &[ValRaw]) -> Self {}
}

impl WasmReturn for Vec<WasmValue> {}

impl Returned for Vec<WasmValue> {
    fn holds(_types: &[WasmType]) -> bool {
        true
    }

    fn read(types: &[WasmType], slots: &[ValRaw]) -> Self {
        types.iter().zip(slots).map(|(ty, raw)| WasmValue::of(*ty, *raw)).collect()
    }
}

/// One of the values a WebAssembly function returned, for a call that
/// takes them as a `Vec` ([`WasmReturn`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WasmValue {
    /// A 32-bit integer.
    I32(i32),
    /// A 64-bit integer.
    I64(i64),
    /// A 32-bit float.
    F32(f32),
    /// A 64-bit float.
    F64(f64),
}

impl WasmValue {
    /// The value of type `ty` that a call left in `raw`.
    fn of(ty: WasmType, raw: ValRaw) -> Self {
        match ty {
            WasmType::I32 => Self::I32(raw.get_i32()),
            WasmType::I64 => Self::I64(raw.get_i64()),
            WasmType::F32 => Self::F32(f32::from_bits(raw.get_f32())),
            WasmType::F64 => Self::F64(f64::from_bits(raw.get_f64())),
        }
    }
}

/// Slots a dispatch holds on the stack, one per parameter or result,
/// whichever is more; a function needing more takes them from the heap.
const INLINE_SLOTS: usize = 16;

/// Distinguishes one backend's kernels from another's in the
/// thread-local table below. Handles come from a counter per backend
/// and every backend's first kernel is handle one, so the handle alone
/// does not say whose kernel it is.
static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// This thread's own store per kernel, indexed by handle, built on
    /// its first dispatch of that kernel. Nothing here is shared, so
    /// nothing here needs excluding; a `RefCell` is the whole of the
    /// discipline because only this thread can get to it.
    ///
    /// A slot stores the id of the backend whose kernel built it. The
    /// table belongs to the thread rather than to a backend, so two
    /// backends in one process both start at handle one and would
    /// otherwise share the slot: a dispatch through the second would
    /// run the first one's function, with no error anywhere because
    /// both are valid. Where the id does not match, the slot belongs to
    /// someone else and is rebuilt.
    static LOCAL_INSTANCES: RefCell<Vec<Option<(u64, SharedInstance)>>> =
        const { RefCell::new(Vec::new()) };
}

/// Run `call` on this thread's own instance for `handle`, building one
/// where the slot is empty or holds another backend's.
///
/// The slot is keyed by handle alone because that is what a dispatch
/// has, and stores the owning backend's id because a handle does not
/// say whose it is. A mismatch means another backend got to this
/// index first, and its instance is replaced rather than called.
fn with_local_instance<R>(
    owner: u64,
    handle: u64,
    build: impl FnOnce() -> Result<SharedInstance, BackendError>,
    call: impl FnOnce(&mut SharedInstance) -> Result<R, BackendError>,
) -> Result<R, BackendError> {
    let index = (handle - 1) as usize;
    LOCAL_INSTANCES.with(|cell| {
        let mut mine = cell.borrow_mut();
        if mine.len() <= index {
            mine.resize_with(index + 1, || None);
        }
        let mismatched = match &mine[index] {
            Some((held, _)) => *held != owner,
            None => true,
        };
        if mismatched {
            // This thread's first dispatch of this kernel pays the
            // instantiation. Registration paid it once for the shared
            // store; here every thread that runs the kernel pays it
            // once, which is the cost this arm is measured on.
            mine[index] = Some((owner, build()?));
        }
        let (_, instance) = mine[index]
            .as_mut()
            .expect("the slot was filled above or the call returned");
        call(instance)
    })
}

/// Which backend owns this thread's slot for `handle`, or `None` where
/// the slot is empty.
///
/// The collision this guards against is not observable from a
/// dispatch: two backends holding the same module at the same handle
/// return the same result either way, and a store with no memory has
/// no state to tell them apart. Building a second module to make it
/// observable would mean a second `.wasm` asset and a `wat` feature
/// this crate does not take, so the bookkeeping is what is checked.
#[cfg(test)]
fn local_slot_owner(handle: u64) -> Option<u64> {
    let index = (handle - 1) as usize;
    LOCAL_INSTANCES.with(|cell| {
        let mine = cell.borrow();
        mine.get(index)
            .and_then(|slot| slot.as_ref())
            .map(|(owner, _)| *owner)
    })
}

/// Entries one block of [`KernelTable`] holds.
const KERNEL_BLOCK: usize = 64;

/// Registered kernels, indexed by handle.
///
/// Handles are given out by one counter from one, so they are dense
/// and a table indexed by them needs no hashing and no probing. A
/// block is published once and never replaced or removed, so a reader
/// walks to its block and loads one pointer, and nothing has to be
/// reclaimed. Blocks form a chain rather than a fixed array, so
/// there is no count of kernels past which registering fails.
struct KernelTable {
    head: Block,
}

struct Block {
    entries: [AtomicPtr<Arc<KernelEntry>>; KERNEL_BLOCK],
    next: AtomicPtr<Block>,
}

impl Block {
    fn new() -> Self {
        Self {
            entries: [const { AtomicPtr::new(core::ptr::null_mut()) }; KERNEL_BLOCK],
            next: AtomicPtr::new(core::ptr::null_mut()),
        }
    }
}

impl KernelTable {
    fn new() -> Self {
        Self { head: Block::new() }
    }

    /// The block holding `index`, appending blocks until it exists.
    ///
    /// Two registrations racing on the same missing block both build
    /// one and one wins the exchange; the loser's is dropped before it
    /// is ever published, so no reader can have seen it.
    fn block_for(&self, index: usize) -> &Block {
        let mut block = &self.head;
        for _ in 0..(index / KERNEL_BLOCK) {
            let mut next = block.next.load(Ordering::Acquire);
            if next.is_null() {
                let fresh = Box::into_raw(Box::new(Block::new()));
                match block.next.compare_exchange(
                    core::ptr::null_mut(),
                    fresh,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => next = fresh,
                    Err(theirs) => {
                        // SAFETY: `fresh` was never published, so this
                        // thread holds the only pointer to it.
                        drop(unsafe { Box::from_raw(fresh) });
                        next = theirs;
                    }
                }
            }
            // SAFETY: a published block is never freed or replaced.
            block = unsafe { &*next };
        }
        block
    }

    /// Publish `entry` at `handle`. Handles are unique, so no slot is
    /// written twice.
    fn insert(&self, handle: u64, entry: Arc<KernelEntry>) {
        let index = (handle - 1) as usize;
        let block = self.block_for(index);
        let slot = &block.entries[index % KERNEL_BLOCK];
        slot.store(Box::into_raw(Box::new(entry)), Ordering::Release);
    }

    /// The entry at `handle`, or `None` where nothing was registered
    /// under it.
    fn get(&self, handle: u64) -> Option<Arc<KernelEntry>> {
        if handle == 0 {
            return None;
        }
        let index = (handle - 1) as usize;
        let mut block = &self.head;
        for _ in 0..(index / KERNEL_BLOCK) {
            let next = block.next.load(Ordering::Acquire);
            if next.is_null() {
                return None;
            }
            // SAFETY: a published block is never freed or replaced.
            block = unsafe { &*next };
        }
        let held = block.entries[index % KERNEL_BLOCK].load(Ordering::Acquire);
        if held.is_null() {
            return None;
        }
        // SAFETY: a published entry is never freed or replaced, and
        // the clone is of the Arc rather than of what it points at.
        Some(unsafe { (*held).clone() })
    }
}

/// wasmtime-backed reference WebAssembly backend.
pub struct WasmBackend {
    device_id: u32,
    engine: Engine,
    caps: BackendCapabilities,
    /// Tells this backend's kernels from another's in the per-thread
    /// store table, where handles alone do not, since every backend's
    /// first kernel is handle one.
    backend_id: u64,
    next_handle: AtomicU64,
    /// Registered kernels, indexed by handle. Each entry owns its
    /// own `Store`, so dispatches on different handles do not wait on
    /// each other; two on the same handle still do, because a
    /// wasmtime store is not Sync and its API takes `&mut Store`.
    kernels: KernelTable,
    /// Persistent worker thread for `dispatch_one`. Routed
    /// through a flynnel notify hub (FlynnelRing + Parker).
    worker_hub: NotifyHub<WorkItem>,
    /// Cached sender so `dispatch_one` avoids `Arc::clone` per call.
    worker_tx: NotifySender<WorkItem>,
    /// The dispatch worker, taken by `Drop`, which holds this
    /// exclusively and so needs nothing to guard it.
    worker_handle: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for WasmBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmBackend")
            .field("device_id", &self.device_id)
            .finish()
    }
}

impl WasmBackend {
    /// Initialize a new WASM backend on the primary device (id 0).
    ///
    /// Returns [`BackendError::DeviceUnavailable`] when the OS starts no
    /// thread for it, and [`BackendError::KernelCompile`] when wasmtime
    /// does not start on this computer.
    pub fn new() -> Result<Self, BackendError> {
        Self::with_device(0)
    }

    /// Initialize a new WASM backend with a specific `device_id`.
    /// The id is purely informational for WASM (no hardware-device
    /// notion in wasmtime); kept for symmetry with the GPU
    /// backends so [`crate::backend::Backend::Wasm`] can include it
    /// in dispatcher routing.
    pub fn with_device(device_id: u32) -> Result<Self, BackendError> {
        let engine = engine::new()?;

        // Spawn the persistent dispatch_one worker. Same shape as
        // the CUDA backend's worker (notify-hub-based, exits when
        // the hub is shut down).
        const WASM_WORKER_RING_CAPACITY: usize = 1024;
        let worker_hub = NotifyHub::<WorkItem>::new(WASM_WORKER_RING_CAPACITY, 1);
        let worker_tx = worker_hub.sender();
        let hub_for_worker = worker_hub.clone();
        let worker_handle = std::thread::Builder::new()
            .name(format!("flynnel-wasm-{device_id}"))
            .spawn(move || {
                let rx = hub_for_worker.register_consumer();
                while let Some(work) = rx.recv() {
                    work();
                }
            })
            .map_err(|error| {
                notice!("[flynnel::wasm] the backend's thread did not start: {error}");
                BackendError::DeviceUnavailable(Backend::Wasm { device_id })
            })?;

        Ok(Self {
            device_id,
            engine,
            caps: probe_capabilities(),
            backend_id: NEXT_BACKEND_ID.fetch_add(1, Ordering::Relaxed),
            next_handle: AtomicU64::new(1),
            kernels: KernelTable::new(),
            worker_hub,
            worker_tx,
            worker_handle: Some(worker_handle),
        })
    }

    /// Call the kernel's function and return what it returns.
    /// [`DispatchBackend::dispatch_kernel`] makes the same call and drops
    /// the result.
    ///
    /// `R` is the Rust type of the result ([`WasmReturn`]). When the
    /// function returns another type, the call is refused before the
    /// function runs.
    ///
    /// Calls of one kernel use one memory and run one after the other. To
    /// call the function many times on the workers, use [`Self::call_many`].
    /// To pass an array, make a copy of the module with [`Self::instance`].
    ///
    /// # Example
    ///
    /// ```no_run
    /// use flynnel::backend::wasm::WasmBackend;
    /// use flynnel::{BackendError, DispatchBackend, KernelArg};
    ///
    /// // A module whose `add` returns the sum of two i32 numbers.
    /// fn seven(module: &[u8]) -> Result<i32, BackendError> {
    ///     let wasm = WasmBackend::new()?;
    ///     let add = wasm.register_kernel("add", module)?;
    ///     wasm.call(add, &[KernelArg::I32(3), KernelArg::I32(4)])
    /// }
    /// ```
    pub fn call<R: WasmReturn>(
        &self,
        handle: KernelHandle,
        args: &[KernelArg<'_>],
    ) -> Result<R, BackendError> {
        self.with_kernel(handle, args, |kernel| kernel.function.returned(&mut kernel.store, args))
    }

    /// Call the kernel's function `count` times on the workers and return
    /// the results in the order of the calls.
    ///
    /// `args` makes the arguments of one call from the number of the call,
    /// which starts at 0. `R` is the Rust type of a result ([`WasmReturn`]).
    ///
    /// The calls are spread over several copies of the module, at most one
    /// for each thread that takes part, and the copies are new in every
    /// `call_many`. The function must not use what an earlier call left in
    /// the module's memory, since that call can have run on another copy.
    ///
    /// A time that the plan states with
    /// [`JobPlan::with_estimated_per_item_ns`] is the time for one call. The
    /// dispatch is measured at the caller's source line, unless the plan
    /// names a site.
    ///
    /// # Errors
    ///
    /// The error of the first call, in order, that failed. When the plan is
    /// [in the background](JobPlan::in_background) and the dispatch stops
    /// before every call has run, a [`BackendError::Launch`] with the text
    /// [`BACKGROUND_STOPPED`].
    ///
    /// # Example
    ///
    /// ```no_run
    /// use flynnel::backend::wasm::WasmBackend;
    /// use flynnel::{BackendError, DispatchBackend, JobPlan, KernelArg};
    ///
    /// // A module whose `add` returns the sum of two i32 numbers.
    /// fn doubles(module: &[u8]) -> Result<Vec<i32>, BackendError> {
    ///     let wasm = WasmBackend::new()?;
    ///     let add = wasm.register_kernel("add", module)?;
    ///     let plan = JobPlan::new(0, 1_000);
    ///     wasm.call_many(&plan, add, 1_000, |i| [KernelArg::I32(i as i32), KernelArg::I32(i as i32)])
    /// }
    /// ```
    #[track_caller]
    pub fn call_many<A, R>(
        &self,
        plan: &JobPlan,
        handle: KernelHandle,
        count: usize,
        args: impl Fn(usize) -> A + Sync,
    ) -> Result<Vec<R>, BackendError>
    where
        A: AsRef<[KernelArg<'static>]>,
        R: WasmReturn + Send,
    {
        let entry = self.entry(handle)?;
        let copies = Copies::new(&entry, self.caps.max_threads_in_flight as usize);
        let size = count.div_ceil(CALL_BLOCKS).max(1);
        let plan = plan.with_site_if_none(site_for_location(Location::caller()));
        let plan = timed_by_block(plan, size);

        let mut results: Vec<R> = Vec::new();
        results.resize_with(count, R::default);
        let mut blocks: Vec<CallBlock<'_, R>> = results
            .chunks_mut(size)
            .enumerate()
            .map(|(block, results)| CallBlock { first: block * size, results, failed: None })
            .collect();
        // The lowest call that failed so far. No block after it starts.
        let lowest = AtomicUsize::new(usize::MAX);
        for_each_chunk_indexed_min_leaf(&plan, &mut blocks, 1, |_first, some: &mut [_]| {
            for block in some {
                if block.first > lowest.load(Ordering::Relaxed) {
                    continue;
                }
                block.run(&copies, &args);
                if let Some((call, _error)) = &block.failed {
                    lowest.fetch_min(*call, Ordering::Relaxed);
                }
            }
        });
        if plan.background && last_background_stopped() {
            return Err(BackendError::Launch(BACKGROUND_STOPPED.into()));
        }
        let failed = blocks.into_iter().find_map(|block| block.failed);
        match failed {
            Some((call, BackendError::Launch(why))) => {
                Err(BackendError::Launch(format!("call {call}: {why}")))
            }
            Some((_call, error)) => Err(error),
            None => Ok(results),
        }
    }

    /// The types that the kernel's function takes and returns. A function
    /// with another type than [`WasmType`]'s four is an error.
    pub fn signature(&self, handle: KernelHandle) -> Result<WasmSignature, BackendError> {
        self.with_kernel(handle, &[], |kernel| kernel.function.signature())
    }

    /// A copy of the kernel's module with a memory of its own, for calls
    /// that pass arrays and for a thread that calls beside others. The
    /// module is not compiled again.
    pub fn instance(&self, handle: KernelHandle) -> Result<WasmInstance, BackendError> {
        let entry = self.entry(handle)?;
        let (mut store, instance) = new_instance(&entry)?;
        let memory = instance.get_memory(&mut store, "memory");
        Ok(WasmInstance {
            store,
            instance,
            memory,
            functions: Vec::new(),
        })
    }

    /// The key of the site where calls of `handle`'s kernel are measured
    /// when they come from a program that has no source line of its own.
    fn site_key(&self, handle: KernelHandle) -> u64 {
        let mut hasher = std::hash::DefaultHasher::new();
        ("wasm kernel", self.backend_id, handle.0).hash(&mut hasher);
        hasher.finish()
    }

    fn entry(&self, handle: KernelHandle) -> Result<Arc<KernelEntry>, BackendError> {
        self.kernels.get(handle.0).ok_or_else(|| {
            BackendError::Launch(format!("wasm kernel handle {} not registered", handle.0))
        })
    }

    /// Run `call` on the store and function `handle`'s kernel dispatches
    /// through: this thread's own under
    /// [`crate::sched::levers::wasm_local_store`], the shared one
    /// otherwise.
    fn with_kernel<R>(
        &self,
        handle: KernelHandle,
        args: &[KernelArg<'_>],
        call: impl FnOnce(&mut SharedInstance) -> Result<R, BackendError>,
    ) -> Result<R, BackendError> {
        // A wasm kernel takes scalars only; a slice or a buffer is refused
        // before the kernel is looked up.
        if args.iter().any(|a| WasmType::raw(a).is_none()) {
            return Err(BackendError::NotSupported);
        }
        let entry = self.entry(handle)?;
        if crate::sched::levers::wasm_local_store() {
            return with_local_instance(self.backend_id, handle.0, || instantiate(&entry), call);
        }
        let mut shared = entry
            .shared
            .lock()
            .map_err(|error| BackendError::Launch(format!("wasm kernel store: {error}")))?;
        call(&mut shared)
    }
}

/// The most blocks one [`WasmBackend::call_many`] cuts its calls into, as
/// many as a built-in operation has at most.
const CALL_BLOCKS: usize = 256;

/// The copies of a kernel's module that one [`WasmBackend::call_many`] has
/// made and that no thread is using.
struct Copies<'a> {
    entry: &'a KernelEntry,
    /// One slot for each thread that can take part: a boxed copy, or null.
    slots: Box<[AtomicPtr<SharedInstance>]>,
}

impl<'a> Copies<'a> {
    fn new(entry: &'a KernelEntry, threads: usize) -> Self {
        let slots = (0..threads).map(|_| AtomicPtr::new(ptr::null_mut())).collect();
        Self { entry, slots }
    }

    /// A copy for the calling thread: one that another block has finished
    /// with, or a new one.
    fn take(&self) -> Result<Box<SharedInstance>, BackendError> {
        for slot in &self.slots {
            if slot.load(Ordering::Relaxed).is_null() {
                continue;
            }
            let copy = slot.swap(ptr::null_mut(), Ordering::Acquire);
            if !copy.is_null() {
                // SAFETY: a pointer in a slot came from `Box::into_raw` in
                // `put_back`, and the swap has moved it to this call.
                return Ok(unsafe { Box::from_raw(copy) });
            }
        }
        instantiate(self.entry).map(Box::new)
    }

    /// Put `copy` in the first empty slot, for another block. It is dropped
    /// when every slot is taken.
    fn put_back(&self, copy: Box<SharedInstance>) {
        let mine = Box::into_raw(copy);
        let kept = self.slots.iter().any(|slot| {
            slot.compare_exchange(ptr::null_mut(), mine, Ordering::Release, Ordering::Relaxed)
                .is_ok()
        });
        if !kept {
            // SAFETY: no slot holds `mine`, so this call still owns it.
            drop(unsafe { Box::from_raw(mine) });
        }
    }
}

impl Drop for Copies<'_> {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            let copy = *slot.get_mut();
            if !copy.is_null() {
                // SAFETY: as in `take`; nothing else can use the slots now.
                drop(unsafe { Box::from_raw(copy) });
            }
        }
    }
}

/// Calls of one [`WasmBackend::call_many`] that one thread makes in a row.
struct CallBlock<'a, R> {
    /// The number of the block's first call.
    first: usize,
    results: &'a mut [R],
    /// The call that failed and its error. No later call of the block ran.
    failed: Option<(usize, BackendError)>,
}

impl<R: WasmReturn> CallBlock<'_, R> {
    /// Make the block's calls on a copy of the module, up to the first call
    /// that fails.
    fn run<A: AsRef<[KernelArg<'static>]>>(
        &mut self,
        copies: &Copies<'_>,
        args: &impl Fn(usize) -> A,
    ) {
        let mut copy = match copies.take() {
            Ok(copy) => copy,
            Err(error) => {
                self.failed = Some((self.first, error));
                return;
            }
        };
        let SharedInstance { store, function } = &mut *copy;
        for (call, result) in (self.first..).zip(self.results.iter_mut()) {
            match function.returned(store, args(call).as_ref()) {
                Ok(value) => *result = value,
                Err(error) => {
                    self.failed = Some((call, error));
                    break;
                }
            }
        }
        copies.put_back(copy);
    }
}

/// A fresh store holding an instance of `entry`'s module.
fn new_instance(entry: &KernelEntry) -> Result<(Store<()>, Instance), BackendError> {
    let mut store: Store<()> = Store::new(entry.module.engine(), ());
    let instance = Instance::new(&mut store, &entry.module, &[]).map_err(|e| {
        BackendError::Launch(format!(
            "wasm instance create failed for kernel `{}`: {e:#}",
            entry.export
        ))
    })?;
    Ok((store, instance))
}

/// Build a store of this thread's own for `entry`, resolving the same
/// export the shared one holds.
fn instantiate(entry: &KernelEntry) -> Result<SharedInstance, BackendError> {
    let (mut store, instance) = new_instance(entry)?;
    let func = instance
        .get_func(&mut store, &entry.export)
        .ok_or_else(|| {
            BackendError::Launch(format!(
                "wasm export `{}` not found in module",
                entry.export
            ))
        })?;
    Ok(SharedInstance::new(store, func))
}

impl Function {
    /// `func` of `store`, with its signature read from its type once.
    fn new(store: &Store<()>, func: wasmtime::Func) -> Self {
        let ty = func.ty(store);
        let params: Box<[Option<WasmType>]> = ty.params().map(|p| WasmType::of(&p)).collect();
        let slots = params.len().max(ty.results().len());
        let results = ty.results().map(|r| WasmType::of(&r)).collect();
        Self {
            func,
            params,
            results,
            slots,
        }
    }

    /// The signature with every type as a [`WasmType`], or an error for a
    /// function that has another type.
    fn signature(&self) -> Result<WasmSignature, BackendError> {
        let parameters: Option<Vec<WasmType>> = self.params.iter().copied().collect();
        match (parameters, self.results.as_deref()) {
            (Some(parameters), Some(results)) => {
                Ok(WasmSignature { parameters, results: results.to_vec() })
            }
            (None, _) | (_, None) => Err(BackendError::Launch(
                "the wasm function takes or returns a type other than i32, i64, f32 and f64".into(),
            )),
        }
    }

    /// Call the function with `args` through wasmtime's unchecked call,
    /// after checking them against the signature read when the function
    /// was resolved, and pass the slots its results are in to `read`.
    /// `store` is the store the function was resolved in.
    ///
    /// wasmtime's checked call rebuilds the function's type from the
    /// engine's shared type registry on every call. The count and each
    /// argument's type are checked here instead, against a signature read
    /// once, and return the errors the checked call would; the slots are on
    /// the stack for a function of up to [`INLINE_SLOTS`] parameters and
    /// results.
    fn call<R>(
        &self,
        store: &mut Store<()>,
        args: &[KernelArg<'_>],
        read: impl FnOnce(&[ValRaw]) -> R,
    ) -> Result<R, BackendError> {
        let expected_params = self.params.len();
        if expected_params != args.len() {
            return Err(BackendError::Launch(format!(
                "wasm kernel arg count mismatch: function expects {} params, caller provided {}",
                expected_params,
                args.len(),
            )));
        }
        let mut inline = [ValRaw::i32(0); INLINE_SLOTS];
        let mut spilled: Vec<ValRaw> = Vec::new();
        let buf: &mut [ValRaw] = if self.slots <= INLINE_SLOTS {
            &mut inline[..self.slots]
        } else {
            spilled.resize(self.slots, ValRaw::i32(0));
            &mut spilled[..]
        };
        for (i, (arg, want)) in args.iter().zip(self.params.iter()).enumerate() {
            let (got, raw) = WasmType::raw(arg).ok_or(BackendError::NotSupported)?;
            if Some(got) != *want {
                return Err(BackendError::Launch(match want {
                    Some(want) => format!(
                        "wasm kernel call failed: argument type mismatch: argument {i} is {got:?}, parameter {i} is {want:?}"
                    ),
                    None => format!(
                        "wasm kernel call failed: argument type mismatch: parameter {i} is a type no argument can supply"
                    ),
                }));
            }
            buf[i] = raw;
        }
        // SAFETY: `buf` holds a slot for every parameter and every result;
        // the arguments' count matched the function's and each argument's
        // type matched its parameter's in the loop above, against the type
        // read from this function when it was resolved; every argument
        // is a scalar, so none is a reference needing a root; and the
        // function belongs to `store`.
        unsafe { self.func.call_unchecked(store, &mut *buf as *mut [ValRaw]) }
            .map_err(|e| BackendError::Launch(format!("wasm kernel call failed: {e:#}")))?;
        Ok(read(buf))
    }

    /// Call the function with `args` and return what it returns. One that
    /// returns another type than `R` is refused before it runs.
    fn returned<R: WasmReturn>(
        &self,
        store: &mut Store<()>,
        args: &[KernelArg<'_>],
    ) -> Result<R, BackendError> {
        let types = self.results.as_deref().ok_or_else(|| {
            BackendError::Launch(
                "the wasm function returns a type other than i32, i64, f32 and f64".into(),
            )
        })?;
        if !R::holds(types) {
            return Err(BackendError::Launch(format!(
                "the wasm function returns {}, not {}",
                WasmType::list(types),
                std::any::type_name::<R>()
            )));
        }
        self.call(store, args, |slots| R::read(types, slots))
    }
}

/// A copy of a kernel's module with a memory of its own, made by
/// [`WasmBackend::instance`].
///
/// A WebAssembly function can use only the memory of its module. To give
/// it an array, copy the array into that memory with [`Self::write`],
/// call the function with the array's position, and copy the result out
/// with [`Self::read`]. Only the owner of this copy uses its memory, so
/// nothing changes it between those steps. Threads that call at the same
/// time each make a copy.
///
/// # Example
///
/// ```no_run
/// use flynnel::backend::wasm::WasmBackend;
/// use flynnel::{BackendError, DispatchBackend, KernelArg};
///
/// // A module whose `scale(position, count, factor)` multiplies `count`
/// // f64 numbers, starting at byte `position` of its memory.
/// fn scale(module: &[u8], numbers: &mut [f64]) -> Result<(), BackendError> {
///     let wasm = WasmBackend::new()?;
///     let mut copy = wasm.instance(wasm.register_kernel("scale", module)?)?;
///
///     copy.write(0, numbers)?;
///     let count = KernelArg::U32(numbers.len() as u32);
///     copy.call::<()>("scale", &[KernelArg::U32(0), count, KernelArg::F64(2.5)])?;
///     copy.read(0, numbers)
/// }
/// ```
pub struct WasmInstance {
    store: Store<()>,
    instance: Instance,
    /// What the module exports as `memory`.
    memory: Option<Memory>,
    /// The functions called so far, by the name each is exported under.
    functions: Vec<(String, Function)>,
}

impl std::fmt::Debug for WasmInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmInstance")
            .field("memory_bytes", &self.memory_bytes())
            .finish()
    }
}

impl WasmInstance {
    /// Call the function the module exports as `name` and return what it
    /// returns, as [`WasmBackend::call`] does. Any exported function can be
    /// called, not only the one the kernel was registered with.
    pub fn call<R: WasmReturn>(
        &mut self,
        name: &str,
        args: &[KernelArg<'_>],
    ) -> Result<R, BackendError> {
        let index = self.position_of(name)?;
        self.functions[index].1.returned(&mut self.store, args)
    }

    /// The types that the function the module exports as `name` takes and
    /// returns, as [`WasmBackend::signature`] gives them.
    pub fn signature(&mut self, name: &str) -> Result<WasmSignature, BackendError> {
        let index = self.position_of(name)?;
        self.functions[index].1.signature()
    }

    /// Where in `functions` the function is that the module exports as
    /// `name`. The first use of a name looks it up in the module.
    fn position_of(&mut self, name: &str) -> Result<usize, BackendError> {
        if let Some(index) = self.functions.iter().position(|(known, _)| known == name) {
            return Ok(index);
        }
        let func = self.instance.get_func(&mut self.store, name).ok_or_else(|| {
            BackendError::Launch(format!("wasm export `{name}` not found in module"))
        })?;
        self.functions.push((name.to_string(), Function::new(&self.store, func)));
        Ok(self.functions.len() - 1)
    }

    /// The size of the module's memory in bytes, 0 for a module that
    /// exports none. A function can make the memory larger.
    pub fn memory_bytes(&self) -> usize {
        self.memory.map_or(0, |memory| memory.data_size(&self.store))
    }

    /// Copy `numbers` into the module's memory, starting at byte
    /// `position`.
    pub fn write<T: Number>(&mut self, position: usize, numbers: &[T]) -> Result<(), BackendError> {
        let bytes = bytes_of(numbers);
        self.memory()?
            .write(&mut self.store, position, &bytes)
            .map_err(|error| self.refused(&error, position, bytes.len()))
    }

    /// Fill `numbers` from the module's memory, starting at byte
    /// `position`.
    pub fn read<T: Number>(&self, position: usize, numbers: &mut [T]) -> Result<(), BackendError> {
        let memory = self.memory()?;
        let bytes = size_of_val(numbers);
        fill(numbers, |out| memory.read(&self.store, position, out))
            .map_err(|error| self.refused(&error, position, bytes))
    }

    fn memory(&self) -> Result<Memory, BackendError> {
        self.memory.ok_or_else(|| {
            BackendError::Memory("the wasm module exports no memory named `memory`".into())
        })
    }

    /// A copy that goes past the memory, as an error with both sizes.
    fn refused(
        &self,
        error: &wasmtime::MemoryAccessError,
        position: usize,
        bytes: usize,
    ) -> BackendError {
        BackendError::Memory(format!(
            "{error}: {bytes} bytes from byte {position} of a memory of {} bytes",
            self.memory_bytes()
        ))
    }
}

fn probe_capabilities() -> BackendCapabilities {
    // WASM execution is scalar single-threaded. Conservative
    // numbers: 1-wide, host-thread-count for max in-flight (host-
    // side fan-out via dispatch_parallel_for), ~5us per launch
    // (cranelift call setup + sandbox entry).
    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1) as u32;
    BackendCapabilities {
        simt_width: 1,
        max_threads_in_flight: threads,
        launch_latency_ns: 5_000,
        h2d_bw_bytes_per_sec: 0,
    }
}

impl DispatchBackend for WasmBackend {
    fn id(&self) -> Backend {
        Backend::Wasm {
            device_id: self.device_id,
        }
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.caps
    }

    fn dispatch_parallel_for(&self, count: u32, work: &(dyn Fn(u32) + Send + Sync)) {
        // Host-side fan-out via the global flynnel scheduler arena.
        // The closure body is a CPU-runnable Rust closure (not a
        // WASM kernel); for WASM kernel parallel fan-out, call
        // dispatch_kernel inside a host-side parallel loop.
        let plan = crate::sched::JobPlan::new(0, count);
        let mut indices: Vec<u32> = (0..count).collect();
        crate::sched::par_iter::for_each_chunk(
            &plan,
            indices.as_mut_slice(),
            move |slice: &mut [u32]| {
                for i in slice.iter() {
                    work(*i);
                }
            },
        );
    }

    fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
        // Best-effort send. If the worker has already exited
        // (during Drop) the hub is shut down and `send` returns
        // Closed; drop the work item silently to match the CUDA
        // backend's behavior.
        drop(self.worker_tx.send(work));
    }

    fn register_kernel(&self, name: &str, source: &[u8]) -> Result<KernelHandle, BackendError> {
        // Compile the .wasm module via the engine's cranelift JIT.
        let module = Module::new(&self.engine, source)
            .map_err(|e| BackendError::KernelCompile(format!("wasm module compile failed: {e}")))?;
        // Each kernel owns its own Store. Empty host imports (no
        // host functions exported to the kernel; the kernel is
        // pure compute over its arguments and linear memory).
        let mut store: Store<()> = Store::new(&self.engine, ());
        let instance = Instance::new(&mut store, &module, &[]).map_err(|e| {
            BackendError::KernelCompile(format!(
                "wasm instance create failed for kernel `{name}`: {e}"
            ))
        })?;
        // Look up the named export and confirm it is a function.
        let func = instance.get_func(&mut store, name).ok_or_else(|| {
            BackendError::KernelCompile(format!("wasm export `{name}` not found in module"))
        })?;
        let handle_id = self.next_handle.fetch_add(1, Ordering::SeqCst);
        // The module and the export name are kept beside the shared
        // store, because a thread building a store of its own needs
        // both and neither can be recovered from the store.
        let entry = KernelEntry {
            shared: Mutex::new(SharedInstance::new(store, func)),
            module,
            export: name.to_string(),
        };
        self.kernels.insert(handle_id, Arc::new(entry));
        Ok(KernelHandle(handle_id))
    }

    fn dispatch_kernel(
        &self,
        handle: KernelHandle,
        _count: u32,
        args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        self.with_kernel(handle, args, |kernel| {
            kernel.function.call(&mut kernel.store, args, |_results| ())
        })
    }
}

impl Drop for WasmBackend {
    fn drop(&mut self) {
        // Shut down the notify hub so the worker's recv() returns
        // None and it exits cleanly after draining queued work.
        self.worker_hub.shutdown();
        if let Some(handle) = self.worker_handle.take() {
            match handle.join() {
                Ok(()) => {}
                // The worker panicked. Drop cannot recover, and
                // reporting it here would replace whatever is already
                // unwinding.
                Err(panicked) => drop(panicked),
            }
        }
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    /// A placeholder entry, so the table's own behavior is tested
    /// without building a wasmtime store for every slot.
    fn table_entry(engine: &Engine) -> Arc<KernelEntry> {
        let module = Module::new(engine, ADD_WASM).expect("the add module builds");
        let mut store: Store<()> = Store::new(engine, ());
        let instance = Instance::new(&mut store, &module, &[]).expect("it instantiates");
        let func = instance
            .get_func(&mut store, "add")
            .expect("add is exported");
        Arc::new(KernelEntry {
            shared: Mutex::new(SharedInstance::new(store, func)),
            module,
            export: "add".to_string(),
        })
    }

    #[test]
    fn a_second_backend_does_not_inherit_the_first_ones_slot() {
        let engine = Engine::default();
        // Two backends both start their handles at one, and the
        // per-thread table is keyed by handle, so without the owner id
        // the second one's dispatch would run the first one's
        // function. Both hold the same module here, so the result
        // would be right either way and only the bookkeeping shows it.
        let entry = table_entry(&engine);
        let build = || instantiate(&entry);

        with_local_instance(101, 1, build, |_| Ok(())).expect("the first backend builds its slot");
        assert_eq!(
            local_slot_owner(1),
            Some(101),
            "the slot belongs to whichever backend built it"
        );

        with_local_instance(202, 1, build, |_| Ok(())).expect("the second backend builds its own");
        assert_eq!(
            local_slot_owner(1),
            Some(202),
            "a slot another backend holds is rebuilt rather than reused"
        );

        with_local_instance(101, 1, build, |_| Ok(())).expect("the first backend builds again");
        assert_eq!(
            local_slot_owner(1),
            Some(101),
            "and back again, because the slot follows whichever backend dispatched last"
        );
    }

    #[test]
    fn the_kernel_table_holds_every_handle_across_blocks() {
        let engine = Engine::default();
        let table = KernelTable::new();
        // Past two block boundaries, so the walk and the appending are
        // both exercised rather than only the head block.
        let count = (KERNEL_BLOCK * 2 + 3) as u64;
        for handle in 1..=count {
            table.insert(handle, table_entry(&engine));
        }
        for handle in 1..=count {
            assert!(
                table.get(handle).is_some(),
                "handle {handle} was registered and must be found"
            );
        }
        assert!(table.get(0).is_none(), "zero is never a handle");
        assert!(
            table.get(count + 1).is_none(),
            "a handle nothing registered under reads as absent"
        );
        assert!(
            table.get(count + KERNEL_BLOCK as u64 * 4).is_none(),
            "so does one whose block was never appended"
        );
    }

    #[test]
    fn two_registrations_racing_on_one_missing_block_both_land() {
        let engine = Engine::default();
        let table = Arc::new(KernelTable::new());
        // Handles chosen so both need the same block appended, which
        // is the case the exchange in block_for exists for.
        let first = KERNEL_BLOCK as u64 * 3 + 1;
        let second = first + 1;
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut threads = Vec::new();
        for handle in [first, second] {
            let table = Arc::clone(&table);
            let barrier = Arc::clone(&barrier);
            let engine = engine.clone();
            threads.push(std::thread::spawn(move || {
                let entry = table_entry(&engine);
                barrier.wait();
                table.insert(handle, entry);
            }));
        }
        for t in threads {
            t.join().expect("a registering thread must not panic");
        }
        assert!(table.get(first).is_some(), "the first handle is present");
        assert!(table.get(second).is_some(), "and so is the second");
    }

    /// Tiny WASM module exporting a function `add` that takes two
    /// i32 parameters and returns their sum. Hand-assembled binary
    /// from the WAT source:
    ///   (module
    ///     (func (export "add") (param i32 i32) (result i32)
    ///       local.get 0
    ///       local.get 1
    ///       i32.add))
    /// Self-contained byte literal so the test does not pull in
    /// `wat` or `wabt` as a dev-dependency.
    const ADD_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, // magic
        0x01, 0x00, 0x00, 0x00, // version
        // type section: 1 type, (i32, i32) -> (i32)
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f,
        // function section: 1 function, type 0
        0x03, 0x02, 0x01, 0x00, // export section: 1 export, "add" func 0
        0x07, 0x07, 0x01, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00, // code section: 1 body
        0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
    ];

    #[test]
    fn wasm_backend_constructs() {
        WasmBackend::new().expect("wasm backend should init");
    }

    #[test]
    fn wasm_backend_reports_correct_id_and_caps() {
        let b = WasmBackend::with_device(7).expect("init");
        assert_eq!(b.id(), Backend::Wasm { device_id: 7 });
        let caps = b.capabilities();
        assert_eq!(caps.simt_width, 1);
        assert!(caps.max_threads_in_flight >= 1);
    }

    #[test]
    fn wasm_backend_dispatches_kernel_with_add_module() {
        let b = WasmBackend::new().expect("init");
        let handle = b
            .register_kernel("add", ADD_WASM)
            .expect("register `add` export");
        // (i32, i32) -> i32 with values (3, 4). dispatch_kernel drops
        // the value, so the call succeeding (no error) is the test
        // contract.
        b.dispatch_kernel(handle, 1, &[KernelArg::I32(3), KernelArg::I32(4)])
            .expect("dispatch_kernel should succeed on valid args");
    }

    #[test]
    fn wasm_backend_rejects_arity_mismatch() {
        let b = WasmBackend::new().expect("init");
        let handle = b.register_kernel("add", ADD_WASM).expect("register");
        // `add` expects 2 args; pass 1. dispatch_kernel must
        // surface a Launch error rather than panicking inside
        // wasmtime.
        let err = b
            .dispatch_kernel(handle, 1, &[KernelArg::I32(3)])
            .expect_err("arity mismatch must error");
        assert!(matches!(err, BackendError::Launch(_)));
    }

    /// A module exporting `add` over two f64 parameters, returning their
    /// sum, from the WAT source:
    ///   (module
    ///     (func (export "add") (param f64 f64) (result f64)
    ///       local.get 0
    ///       local.get 1
    ///       f64.add))
    const F64_ADD_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, // magic
        0x01, 0x00, 0x00, 0x00, // version
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7c, 0x7c, 0x01, 0x7c, // type: (f64, f64) -> (f64)
        0x03, 0x02, 0x01, 0x00, // function: type 0
        0x07, 0x07, 0x01, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00, // export: "add", function 0
        0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0xa0, 0x0b, // code: f64.add
    ];

    /// A module exporting `seven`, which takes nothing and returns 7: a
    /// function with more results than parameters, from the WAT source:
    ///   (module (func (export "seven") (result i32) i32.const 7))
    const SEVEN_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, // magic
        0x01, 0x00, 0x00, 0x00, // version
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, // type: () -> (i32)
        0x03, 0x02, 0x01, 0x00, // function: type 0
        0x07, 0x09, 0x01, 0x05, 0x73, 0x65, 0x76, 0x65, 0x6e, 0x00, 0x00, // export: "seven"
        0x0a, 0x06, 0x01, 0x04, 0x00, 0x41, 0x07, 0x0b, // code: i32.const 7
    ];

    #[test]
    fn wasm_backend_rejects_an_argument_of_the_wrong_type() {
        let b = WasmBackend::new().expect("init");
        let handle = b.register_kernel("add", ADD_WASM).expect("register");
        // `add` takes two i32; an i64 in the first place is refused as a
        // Launch error before the unchecked call, never passed to it.
        let err = b
            .dispatch_kernel(handle, 1, &[KernelArg::I64(3), KernelArg::I32(4)])
            .expect_err("a mistyped argument must error");
        assert!(matches!(err, BackendError::Launch(_)), "{err:?}");
    }

    #[test]
    fn wasm_backend_runs_a_float_kernel_and_refuses_the_other_float() {
        let b = WasmBackend::new().expect("init");
        let handle = b.register_kernel("add", F64_ADD_WASM).expect("register");
        b.dispatch_kernel(handle, 1, &[KernelArg::F64(1.5), KernelArg::F64(2.25)])
            .expect("two f64 arguments go to an (f64, f64) kernel");
        let err = b
            .dispatch_kernel(handle, 1, &[KernelArg::F32(1.5), KernelArg::F64(2.25)])
            .expect_err("an f32 where the kernel takes an f64 must error");
        assert!(matches!(err, BackendError::Launch(_)), "{err:?}");
    }

    #[test]
    fn wasm_backend_runs_a_kernel_returning_more_than_it_takes() {
        let b = WasmBackend::new().expect("init");
        let handle = b.register_kernel("seven", SEVEN_WASM).expect("register");
        // No arguments and one result, so the call's slots are sized by
        // the result rather than by the arguments.
        b.dispatch_kernel(handle, 1, &[])
            .expect("a kernel taking nothing runs");
    }

    /// A module exporting its memory and `scale`, which multiplies `count`
    /// f64 numbers from byte `at` by a factor, from the WAT source:
    ///   (module
    ///     (memory (export "memory") 1)
    ///     (func (export "scale") (param i32 i32 f64)
    ///       block loop
    ///         local.get 1 i32.eqz br_if 1
    ///         local.get 0 local.get 0 f64.load local.get 2 f64.mul f64.store
    ///         local.get 0 i32.const 8 i32.add local.set 0
    ///         local.get 1 i32.const 1 i32.sub local.set 1
    ///         br 0
    ///       end end))
    const SCALE_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01, 0x60, 0x03, 0x7f, 0x7f, 0x7c,
        0x00, 0x03, 0x02, 0x01, 0x00, 0x05, 0x03, 0x01, 0x00, 0x01, 0x07, 0x12, 0x02, 0x06, 0x6d, 0x65,
        0x6d, 0x6f, 0x72, 0x79, 0x02, 0x00, 0x05, 0x73, 0x63, 0x61, 0x6c, 0x65, 0x00, 0x00, 0x0a, 0x2c,
        0x01, 0x2a, 0x00, 0x02, 0x40, 0x03, 0x40, 0x20, 0x01, 0x45, 0x0d, 0x01, 0x20, 0x00, 0x20, 0x00,
        0x2b, 0x03, 0x00, 0x20, 0x02, 0xa2, 0x39, 0x03, 0x00, 0x20, 0x00, 0x41, 0x08, 0x6a, 0x21, 0x00,
        0x20, 0x01, 0x41, 0x01, 0x6b, 0x21, 0x01, 0x0c, 0x00, 0x0b, 0x0b, 0x0b,
    ];

    /// A module exporting `divide` over two i32, `both`, which returns its
    /// i64 and its f32, and `wide`, which returns a v128.
    const MIXED_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x12, 0x03, 0x60, 0x02, 0x7f, 0x7f, 0x01,
        0x7f, 0x60, 0x02, 0x7e, 0x7d, 0x02, 0x7e, 0x7d, 0x60, 0x00, 0x01, 0x7b, 0x03, 0x04, 0x03, 0x00,
        0x01, 0x02, 0x07, 0x18, 0x03, 0x06, 0x64, 0x69, 0x76, 0x69, 0x64, 0x65, 0x00, 0x00, 0x04, 0x62,
        0x6f, 0x74, 0x68, 0x00, 0x01, 0x04, 0x77, 0x69, 0x64, 0x65, 0x00, 0x02, 0x0a, 0x25, 0x03, 0x07,
        0x00, 0x20, 0x00, 0x20, 0x01, 0x6d, 0x0b, 0x06, 0x00, 0x20, 0x00, 0x20, 0x01, 0x0b, 0x14, 0x00,
        0xfd, 0x0c, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x0b,
    ];

    #[test]
    fn a_call_returns_what_the_function_returns() {
        let b = WasmBackend::new().expect("init");
        let add = b.register_kernel("add", ADD_WASM).expect("register");
        let sum: i32 = b.call(add, &[KernelArg::I32(3), KernelArg::I32(4)]).expect("a call");
        assert_eq!(sum, 7);
        let floats = b.register_kernel("add", F64_ADD_WASM).expect("register");
        let args = [KernelArg::F64(1.5), KernelArg::F64(2.25)];
        assert_eq!(b.call::<f64>(floats, &args).expect("a call"), 3.75);
        let seven = b.register_kernel("seven", SEVEN_WASM).expect("register");
        assert_eq!(b.call::<Vec<WasmValue>>(seven, &[]).expect("a call"), [WasmValue::I32(7)]);
        // Two results of different types, in the order the function
        // declares them.
        let both = b.register_kernel("both", MIXED_WASM).expect("register");
        let args = [KernelArg::I64(-9), KernelArg::F32(0.5)];
        let values: Vec<WasmValue> = b.call(both, &args).expect("a call");
        assert_eq!(values, [WasmValue::I64(-9), WasmValue::F32(0.5)]);
    }

    #[test]
    fn a_returned_integer_has_the_sign_of_the_type_asked_for() {
        let b = WasmBackend::new().expect("init");
        let add = b.register_kernel("add", ADD_WASM).expect("register");
        let args = [KernelArg::I32(-3), KernelArg::I32(1)];
        assert_eq!(b.call::<i32>(add, &args).expect("a call"), -2);
        assert_eq!(b.call::<u32>(add, &args).expect("a call"), 0xFFFF_FFFE);
        assert_eq!(b.call::<usize>(add, &args).expect("a call"), 0xFFFF_FFFE);
        assert!(b.call::<bool>(add, &args).expect("a call"));
        assert!(!b.call::<bool>(add, &[KernelArg::I32(-1), KernelArg::I32(1)]).expect("a call"));
    }

    #[test]
    fn a_call_for_another_type_than_the_function_returns_is_refused_before_it_runs() {
        let b = WasmBackend::new().expect("init");
        let refused = |why: BackendError, expected: &str| {
            let why = why.to_string();
            assert!(why.contains(expected), "{why}");
        };
        // This division stops with an error of its own when it runs.
        let divide = b.register_kernel("divide", MIXED_WASM).expect("register");
        let by_zero = [KernelArg::I32(1), KernelArg::I32(0)];
        refused(b.call::<f64>(divide, &by_zero).expect_err("an i32"), "returns i32, not f64");
        let both = b.register_kernel("both", MIXED_WASM).expect("register");
        let args = [KernelArg::I64(-9), KernelArg::F32(0.5)];
        refused(b.call::<()>(both, &args).expect_err("two values"), "returns (i64, f32), not ()");
        let scale = b.register_kernel("scale", SCALE_WASM).expect("register");
        let mut copy = b.instance(scale).expect("a copy");
        let args = [KernelArg::U32(0), KernelArg::U32(0), KernelArg::F64(1.0)];
        refused(copy.call::<u32>("scale", &args).expect_err("nothing"), "returns (), not u32");
    }

    #[test]
    fn a_function_that_stops_with_an_error_reports_its_cause() {
        let b = WasmBackend::new().expect("init");
        let divide = b.register_kernel("divide", MIXED_WASM).expect("register");
        let by = |divisor: i32| b.call::<i32>(divide, &[KernelArg::I32(42), KernelArg::I32(divisor)]);
        assert_eq!(by(7).expect("a call"), 6);
        match by(0) {
            Err(BackendError::Launch(why)) => assert!(why.contains("divide by zero"), "{why}"),
            other => panic!("a division by zero gave {other:?}"),
        }
        // The kernel runs again after a call that failed.
        assert_eq!(by(7).expect("a call"), 6);
    }

    #[test]
    fn many_calls_return_their_results_in_the_order_of_the_calls() {
        let b = WasmBackend::new().expect("init");
        let add = b.register_kernel("add", ADD_WASM).expect("register");
        for count in [0, 1, 255, 257, 100_000] {
            let plan = JobPlan::new(0, count as u32);
            let args = |call: usize| [KernelArg::I32(call as i32), KernelArg::I32(-7)];
            let sums: Vec<i32> = b.call_many(&plan, add, count, args).expect("the calls");
            let expected: Vec<i32> = (0..count as i32).map(|call| call - 7).collect();
            assert_eq!(sums, expected, "{count} calls");
        }
        // A slow function gets a chunk for each few calls: every call here
        // states a millisecond, so no two of them have to share a thread.
        let plan = JobPlan::new(0, 3).with_estimated_per_item_ns(1_000_000);
        let args = |call: usize| vec![KernelArg::I32(call as i32); 2];
        assert_eq!(b.call_many::<_, i32>(&plan, add, 3, args).expect("the calls"), [0, 2, 4]);
    }

    #[test]
    fn calls_in_the_background_stop_for_a_foreground_dispatch() {
        let b = WasmBackend::new().expect("wasmtime constructs");
        let add = b.register_kernel("add", ADD_WASM).expect("register");
        let release = AtomicBool::new(false);
        let holding = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // The plan has the siblings on, so no item runs before the
                // dispatch counts as foreground work.
                let mut items = [(); 2];
                let plan = JobPlan::new(0, 2).with_smt();
                for_each_chunk_indexed_min_leaf(&plan, &mut items, 1, |_, _: &mut [()]| {
                    holding.store(true, Ordering::Release);
                    while !release.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                });
            });
            while !holding.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            let plan = JobPlan::new(0, 100_000).in_background();
            let args = |i: usize| [KernelArg::I32(i as i32), KernelArg::I32(1)];
            let called = b.call_many::<_, i32>(&plan, add, 100_000, args);
            release.store(true, Ordering::Release);
            match called {
                Err(BackendError::Launch(why)) => assert_eq!(why, BACKGROUND_STOPPED),
                other => panic!("calls beside a foreground dispatch gave {other:?}"),
            }
        });
    }

    #[test]
    fn many_calls_report_the_first_call_that_failed() {
        let b = WasmBackend::new().expect("init");
        let divide = b.register_kernel("divide", MIXED_WASM).expect("register");
        let plan = JobPlan::new(0, 10_000);
        // The divisor is 0 in every call from 4,321 on.
        let args = |call: usize| [KernelArg::I32(84), KernelArg::I32(i32::from(call < 4_321))];
        for _run in 0..20 {
            match b.call_many::<_, i32>(&plan, divide, 10_000, args) {
                Err(BackendError::Launch(why)) => {
                    assert!(why.starts_with("call 4321: "), "{why}");
                    assert!(why.contains("divide by zero"), "{why}");
                }
                other => panic!("a division by zero gave {other:?}"),
            }
        }
        let halves = |_call: usize| [KernelArg::I32(84), KernelArg::I32(2)];
        let results: Vec<i32> = b.call_many(&plan, divide, 10_000, halves).expect("the calls");
        assert_eq!(results, vec![42; 10_000]);
        let refused = b.call_many::<_, f64>(&plan, divide, 10, halves).expect_err("an i32");
        assert!(refused.to_string().contains("call 0: the wasm function returns i32, not f64"), "{refused}");
    }

    #[test]
    fn calls_with_arrays_take_one_number_from_each_array() {
        let b = WasmBackend::new().expect("init");
        let add = b.register_kernel("add", F64_ADD_WASM).expect("register");
        let plan = JobPlan::new(0, 10_000);
        let left: Vec<f64> = (0..10_000).map(f64::from).collect();
        let halves = WasmArray::F64(left.iter().map(|number| number / 2.0).collect());
        let left = WasmArray::F64(left);
        let sums = b.call_arrays(&plan, add, &[left.clone(), halves]).expect("the calls");
        let expected = |factor: f64, addend: f64| {
            WasmArray::F64((0..10_000).map(|call| f64::from(call) * factor + addend).collect())
        };
        assert_eq!(sums, expected(1.5, 0.0));
        // An array with one number gives it to every call.
        let same = WasmArray::F64(vec![0.25]);
        assert_eq!(b.call_arrays(&plan, add, &[left, same.clone()]).expect("the calls"), expected(1.0, 0.25));
        let one = b.call_arrays(&plan, add, &[same.clone(), same.clone()]).expect("one call");
        assert_eq!(one, WasmArray::F64(vec![0.5]));
        let none = b.call_arrays(&plan, add, &[same, WasmArray::F64(vec![])]).expect("no call");
        assert!(none.is_empty());

        let seven = b.register_kernel("seven", SEVEN_WASM).expect("register");
        assert_eq!(b.call_arrays(&plan, seven, &[]).expect("one call"), WasmArray::I32(vec![7]));
    }

    #[test]
    fn calls_with_arrays_that_do_not_fit_the_function_are_refused() {
        let b = WasmBackend::new().expect("init");
        let plan = JobPlan::new(0, 3);
        let refused = |kernel: &str, module: &[u8], arguments: &[WasmArray], expected: &str| {
            let handle = b.register_kernel(kernel, module).expect("register");
            match b.call_arrays(&plan, handle, arguments) {
                Err(BackendError::Launch(why)) => assert!(why.contains(expected), "{why}"),
                other => panic!("{kernel} gave {other:?}"),
            }
        };
        let integers = |length: i32| WasmArray::I32((0..length).collect());
        refused("add", ADD_WASM, &[integers(3), integers(2)], "different lengths, 3 and 2");
        refused("add", ADD_WASM, &[integers(3)], "expects 2 params, caller provided 1");
        refused("add", F64_ADD_WASM, &[integers(3), integers(3)], "argument 0 is I32");
        refused("both", MIXED_WASM, &[integers(3)], "returns (i64, f32)");
        refused("scale", SCALE_WASM, &[integers(3)], "returns ()");
    }

    #[test]
    fn copies_of_a_module_are_used_again_and_at_most_one_waits_in_each_slot() {
        let entry = table_entry(&Engine::default());
        let copies = Copies::new(&entry, 2);
        let used: Vec<_> = (0..3).map(|_| copies.take().expect("a copy")).collect();
        let first: *const SharedInstance = &*used[0];
        used.into_iter().for_each(|copy| copies.put_back(copy));
        let again = copies.take().expect("a copy");
        assert!(ptr::eq(first, &*again), "the first slot has the first copy");
        let waiting = || copies.slots.iter().filter(|slot| !slot.load(Ordering::Relaxed).is_null()).count();
        assert_eq!(waiting(), 1, "the third copy found no empty slot");
        copies.put_back(again);
        assert_eq!(waiting(), 2);
    }

    #[test]
    fn a_signature_gives_the_types_of_a_function() {
        use WasmType::{F32, F64, I32, I64};
        let b = WasmBackend::new().expect("init");
        let both = b.register_kernel("both", MIXED_WASM).expect("register");
        let signature = b.signature(both).expect("four types of numbers");
        assert_eq!(signature, WasmSignature { parameters: vec![I64, F32], results: vec![I64, F32] });
        let wide = b.register_kernel("wide", MIXED_WASM).expect("register");
        assert!(matches!(b.signature(wide), Err(BackendError::Launch(_))), "a v128 result");
        let scale = b.register_kernel("scale", SCALE_WASM).expect("register");
        let mut copy = b.instance(scale).expect("a copy");
        let signature = copy.signature("scale").expect("four types of numbers");
        assert_eq!(signature, WasmSignature { parameters: vec![I32, I32, F64], results: vec![] });
        assert!(copy.signature("absent").is_err());
    }

    #[test]
    fn a_value_wasm_value_cannot_hold_is_refused_and_a_dispatch_still_runs() {
        let b = WasmBackend::new().expect("init");
        let wide = b.register_kernel("wide", MIXED_WASM).expect("register");
        match b.call::<Vec<WasmValue>>(wide, &[]) {
            Err(BackendError::Launch(why)) => assert!(why.contains("other than"), "{why}"),
            other => panic!("a v128 result gave {other:?}"),
        }
        b.dispatch_kernel(wide, 1, &[]).expect("a dispatch drops the result");
    }

    #[test]
    fn an_instance_passes_arrays_through_a_memory_of_its_own() {
        let b = WasmBackend::new().expect("init");
        let scale = b.register_kernel("scale", SCALE_WASM).expect("register");
        let mut first = b.instance(scale).expect("a copy");
        let mut second = b.instance(scale).expect("another copy");
        assert_eq!(first.memory_bytes(), 65_536);

        let scale_at_16 = |copy: &mut WasmInstance, factor: f64| {
            let args = [KernelArg::U32(16), KernelArg::U32(3), KernelArg::F64(factor)];
            copy.call::<()>("scale", &args).expect("a call");
        };
        first.write(16, &[1.0, 2.0, 3.0]).expect("a write");
        second.write(16, &[10.0, 20.0, 30.0]).expect("a write");
        scale_at_16(&mut first, 2.5);
        scale_at_16(&mut second, 0.5);
        let mut numbers = [0.0; 3];
        first.read(16, &mut numbers).expect("a read");
        assert_eq!(numbers, [2.5, 5.0, 7.5]);
        second.read(16, &mut numbers).expect("a read");
        assert_eq!(numbers, [5.0, 10.0, 15.0]);
        // Outside the array nothing changed.
        let mut before = [1_u8; 16];
        first.read(0, &mut before).expect("a read");
        assert_eq!(before, [0; 16]);
    }

    #[test]
    fn an_instance_refuses_what_its_module_does_not_have() {
        let b = WasmBackend::new().expect("init");
        let scale = b.register_kernel("scale", SCALE_WASM).expect("register");
        let mut copy = b.instance(scale).expect("a copy");
        let past = copy.write(65_530, &[0_u64]).expect_err("the last byte is 65535");
        let text = past.to_string();
        assert!(text.contains("8 bytes from byte 65530 of a memory of 65536 bytes"), "{text}");
        let past = copy.read(65_532, &mut [0_u32; 2]).expect_err("the last byte is 65535");
        let text = past.to_string();
        assert!(text.contains("8 bytes from byte 65532 of a memory of 65536 bytes"), "{text}");
        assert!(matches!(copy.read(usize::MAX, &mut [0_u8]), Err(BackendError::Memory(_))));
        copy.write(65_528, &[1_u64]).expect("the last 8 bytes");
        match copy.call::<()>("absent", &[]) {
            Err(BackendError::Launch(why)) => assert!(why.contains("`absent` not found"), "{why}"),
            other => panic!("a function the module lacks gave {other:?}"),
        }

        let add = b.register_kernel("add", ADD_WASM).expect("register");
        let mut without = b.instance(add).expect("a copy");
        assert_eq!(without.memory_bytes(), 0);
        assert!(matches!(without.write(0, &[1_u8]), Err(BackendError::Memory(_))));
        let args = [KernelArg::I32(3), KernelArg::I32(4)];
        assert_eq!(without.call::<i32>("add", &args).expect("a call"), 7);
        assert!(matches!(b.instance(KernelHandle(999)), Err(BackendError::Launch(_))));
    }

    #[test]
    fn wasm_backend_register_kernel_with_missing_export_errors() {
        let b = WasmBackend::new().expect("init");
        let err = b
            .register_kernel("does_not_exist", ADD_WASM)
            .expect_err("missing export must error");
        assert!(matches!(err, BackendError::KernelCompile(_)));
    }

    #[test]
    fn wasm_backend_register_invalid_module_errors() {
        let b = WasmBackend::new().expect("init");
        let err = b
            .register_kernel("x", b"not a wasm module")
            .expect_err("invalid bytes must error");
        assert!(matches!(err, BackendError::KernelCompile(_)));
    }

    #[test]
    fn wasm_backend_host_slice_arg_returns_not_supported() {
        let b = WasmBackend::new().expect("init");
        let handle = b.register_kernel("add", ADD_WASM).expect("register");
        let buf: [u8; 4] = [1, 2, 3, 4];
        let err = b
            .dispatch_kernel(handle, 1, &[KernelArg::HostSlice(&buf)])
            .expect_err("HostSlice must be unsupported in reference impl");
        assert!(matches!(err, BackendError::NotSupported));
    }
}
