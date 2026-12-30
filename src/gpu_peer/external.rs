//! Buffers and semaphores another graphics or compute API exported,
//! imported into a peer's CUDA context.
//!
//! A D3D12 heap or committed resource arrives as a shared NT handle,
//! Vulkan device memory as an opaque Win32 handle or file descriptor.
//! [`GpuPeer::import_external_buffer`] maps a range of it as device
//! memory and returns a [`ResidentHandle`] that user ops, wide kernels
//! and the bulk copies use the way they use a pinned span, that
//! [`GpuPeer::submit_copy`] fills from one, and that [`GpuPeer::unpin`]
//! releases. A D3D12 fence or a Vulkan timeline semaphore arrives the
//! same way, and [`GpuPeer::signal_external`] sets it to a value.
//!
//! A Windows handle stays the caller's, who may close it once the
//! import has returned. A file descriptor is duplicated for the import
//! and the caller's own stays open.
//!
//! The device is the one the exporter allocated on: [`device_for_luid`]
//! and [`device_for_uuid`] give its ordinal for
//! [`GpuPeerConfig::device_ordinal`].
//!
//! [`GpuPeer::import_external_buffer`]: super::GpuPeer::import_external_buffer
//! [`GpuPeer::submit_copy`]: super::GpuPeer::submit_copy
//! [`GpuPeer::unpin`]: super::GpuPeer::unpin
//! [`GpuPeer::signal_external`]: super::GpuPeer::signal_external
//! [`ResidentHandle`]: super::ResidentHandle
//! [`GpuPeerConfig::device_ordinal`]: super::GpuPeerConfig::device_ordinal

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use cudarc::driver::sys as cu;
use cudarc::driver::{CudaContext, CudaStream};

#[cfg(unix)]
use std::os::fd::{AsRawFd, BorrowedFd, IntoRawFd};
#[cfg(windows)]
use std::os::windows::io::{AsRawHandle, BorrowedHandle};

use super::{GpuPeerError, note_teardown};

/// `CUDA_EXTERNAL_MEMORY_DEDICATED` in cuda.h.
const DEDICATED: u32 = 0x1;

/// A memory object another API exported, as this process holds it.
#[derive(Debug, Clone, Copy)]
pub enum ExternalMemoryHandle<'a> {
    /// A D3D12 heap shared through an NT handle, from
    /// `ID3D12Device::CreateSharedHandle` on an `ID3D12Heap`.
    #[cfg(windows)]
    D3D12Heap(BorrowedHandle<'a>),
    /// A committed D3D12 resource shared through an NT handle, from
    /// `ID3D12Device::CreateSharedHandle` on an `ID3D12Resource`. It is
    /// imported as a dedicated allocation, which CUDA requires of it.
    #[cfg(windows)]
    D3D12Resource(BorrowedHandle<'a>),
    /// Vulkan device memory exported as an opaque Win32 handle, from
    /// `vkGetMemoryWin32HandleKHR`.
    #[cfg(windows)]
    OpaqueWin32(BorrowedHandle<'a>),
    /// Vulkan device memory exported as an opaque file descriptor, from
    /// `vkGetMemoryFdKHR`.
    #[cfg(unix)]
    OpaqueFd(BorrowedFd<'a>),
}

/// What [`GpuPeer::import_external_buffer`] maps.
///
/// [`GpuPeer::import_external_buffer`]: super::GpuPeer::import_external_buffer
#[derive(Debug, Clone, Copy)]
pub struct ExternalBufferDesc<'a> {
    /// The exported memory object.
    pub handle: ExternalMemoryHandle<'a>,
    /// Bytes of the whole memory object as the exporter allocated it: a
    /// heap's size, a committed resource's `SizeInBytes` from
    /// `ID3D12Device::GetResourceAllocationInfo`, or Vulkan's
    /// `VkMemoryAllocateInfo::allocationSize`.
    pub size: u64,
    /// Whether the object is a dedicated allocation, as Vulkan memory
    /// allocated with `VkMemoryDedicatedAllocateInfo` is. A committed
    /// D3D12 resource is imported as one whatever this says.
    pub dedicated: bool,
    /// Byte offset of the buffer in the object.
    pub offset: u64,
    /// Bytes of the buffer. A user op receives this as its 32-bit
    /// `count`, so a buffer a doorbell op uses is at most `u32::MAX`
    /// bytes; wide kernels and the bulk copies get to any length.
    pub len: u64,
    /// The lane every task on the buffer rides, taken modulo the lane
    /// count. `None` leaves it to the peer.
    pub lane: Option<u32>,
}

/// A semaphore another API exported, as this process holds it.
#[derive(Debug, Clone, Copy)]
pub enum ExternalSemaphoreHandle<'a> {
    /// A D3D12 fence created with `D3D12_FENCE_FLAG_SHARED` and shared
    /// through an NT handle, from `ID3D12Device::CreateSharedHandle`.
    #[cfg(windows)]
    D3D12Fence(BorrowedHandle<'a>),
    /// A Vulkan timeline semaphore exported as an opaque Win32 handle,
    /// from `vkGetSemaphoreWin32HandleKHR`.
    #[cfg(windows)]
    TimelineWin32(BorrowedHandle<'a>),
    /// A Vulkan timeline semaphore exported as an opaque file
    /// descriptor, from `vkGetSemaphoreFdKHR`.
    #[cfg(unix)]
    TimelineFd(BorrowedFd<'a>),
}

/// A semaphore imported into a peer's context, set to a value by
/// [`GpuPeer::signal_external`]. Dropping it waits for the signals
/// already queued on it, then destroys the import.
///
/// [`GpuPeer::signal_external`]: super::GpuPeer::signal_external
pub struct ExternalSemaphore {
    raw: cu::CUexternalSemaphore,
    /// The peer's wide stream, which every signal is queued on.
    stream: Arc<CudaStream>,
}

// SAFETY: the semaphore is a driver object, used only through driver
// calls made with its context bound; nothing about it is tied to the
// thread that imported it.
unsafe impl Send for ExternalSemaphore {}
// SAFETY: the only operation through a shared reference is a signal,
// one driver call queued on the stream, as the wide launches that take
// `&GpuPeer` already are.
unsafe impl Sync for ExternalSemaphore {}

impl core::fmt::Debug for ExternalSemaphore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExternalSemaphore").field("raw", &self.raw).finish_non_exhaustive()
    }
}

impl ExternalSemaphore {
    /// The stream this semaphore's signals are queued on.
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Queue a signal setting the semaphore to `value`, run once the work
    /// queued before it on the stream has finished. The caller binds the
    /// context first.
    pub(crate) fn signal(&self, value: u64) -> Result<(), GpuPeerError> {
        // SAFETY: every field is an integer, a pointer or a union of the
        // two, all valid as zero.
        let mut params: cu::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS = unsafe { core::mem::zeroed() };
        params.params.fence.value = value;
        // SAFETY: `raw` is this value's live import, `params` describes
        // one semaphore, and the stream is alive while `self` holds it.
        let r = unsafe {
            cu::cuSignalExternalSemaphoresAsync(&self.raw, &params, 1, self.stream.cu_stream())
        };
        check(r, "cuSignalExternalSemaphoresAsync")
    }
}

impl Drop for ExternalSemaphore {
    fn drop(&mut self) {
        if let Err(e) = self.stream.synchronize() {
            notice!(
                "flynnel gpu_peer: the stream of an external semaphore did not drain before \
                 its import was destroyed: {e:?}"
            );
        }
        if let Err(e) = self.stream.context().bind_to_thread() {
            notice!("flynnel gpu_peer: could not bind the context to destroy an external semaphore: {e:?}");
            return;
        }
        // SAFETY: imported once by this value, its only owner, and no
        // signal on it is still queued.
        let r = unsafe { cu::cuDestroyExternalSemaphore(self.raw) };
        if r != cu::CUresult::CUDA_SUCCESS {
            notice!("flynnel gpu_peer: cuDestroyExternalSemaphore: {r:?}");
        }
    }
}

fn check(r: cu::CUresult, call: &str) -> Result<(), GpuPeerError> {
    if r == cu::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(GpuPeerError::Driver(format!("{call}: {r:?}")))
    }
}

/// Import `desc`'s memory object and map its buffer, returning the
/// import and the buffer's device address. The caller binds the context
/// first.
pub(crate) fn import_memory(
    desc: &ExternalBufferDesc<'_>,
) -> Result<(cu::CUexternalMemory, u64), GpuPeerError> {
    if desc.len == 0 {
        return Err(GpuPeerError::Unavailable("an imported buffer is at least one byte"));
    }
    match desc.offset.checked_add(desc.len) {
        Some(end) if end <= desc.size => {}
        _ => {
            return Err(GpuPeerError::Unavailable(
                "the buffer runs past the end of the memory object",
            ));
        }
    }
    let flags = if desc.dedicated { DEDICATED } else { 0 };
    #[cfg(windows)]
    use cu::CUexternalMemoryHandleType as Kind;
    let memory = match desc.handle {
        #[cfg(windows)]
        ExternalMemoryHandle::D3D12Heap(h) => {
            import_memory_win32(Kind::CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP, h, desc.size, flags)?
        }
        #[cfg(windows)]
        ExternalMemoryHandle::D3D12Resource(h) => import_memory_win32(
            Kind::CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE,
            h,
            desc.size,
            flags | DEDICATED,
        )?,
        #[cfg(windows)]
        ExternalMemoryHandle::OpaqueWin32(h) => {
            import_memory_win32(Kind::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32, h, desc.size, flags)?
        }
        #[cfg(unix)]
        ExternalMemoryHandle::OpaqueFd(fd) => import_memory_fd(fd, desc.size, flags)?,
    };
    let buffer = cu::CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
        offset: desc.offset,
        size: desc.len,
        flags: 0,
        reserved: [0; 16],
    };
    let mut addr: cu::CUdeviceptr = 0;
    // SAFETY: `memory` was imported above and the range is inside the
    // object; the driver writes `addr` only on success.
    let r = unsafe { cu::cuExternalMemoryGetMappedBuffer(&mut addr, memory, &buffer) };
    if r != cu::CUresult::CUDA_SUCCESS {
        // SAFETY: imported above and mapped nowhere.
        note_teardown("cuDestroyExternalMemory", unsafe { cu::cuDestroyExternalMemory(memory) });
        return Err(GpuPeerError::Driver(format!("cuExternalMemoryGetMappedBuffer: {r:?}")));
    }
    Ok((memory, addr))
}

#[cfg(windows)]
fn import_memory_win32(
    kind: cu::CUexternalMemoryHandleType,
    handle: BorrowedHandle<'_>,
    size: u64,
    flags: u32,
) -> Result<cu::CUexternalMemory, GpuPeerError> {
    let desc = cu::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
        type_: kind,
        handle: cu::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_st__bindgen_ty_1 {
            win32: cu::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                handle: handle.as_raw_handle(),
                name: core::ptr::null(),
            },
        },
        size,
        flags,
        reserved: [0; 16],
    };
    let mut memory: cu::CUexternalMemory = core::ptr::null_mut();
    // SAFETY: the borrow keeps the handle open for the call, the driver
    // takes its own reference to the object, and it writes `memory`
    // only on success.
    let r = unsafe { cu::cuImportExternalMemory(&mut memory, &desc) };
    check(r, "cuImportExternalMemory")?;
    Ok(memory)
}

#[cfg(unix)]
fn import_memory_fd(
    fd: BorrowedFd<'_>,
    size: u64,
    flags: u32,
) -> Result<cu::CUexternalMemory, GpuPeerError> {
    // The driver takes over the descriptor it is given, so it gets a
    // duplicate and the caller's stays open.
    let owned = fd.try_clone_to_owned().map_err(GpuPeerError::Io)?;
    let desc = cu::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
        type_: cu::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
        handle: cu::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_st__bindgen_ty_1 { fd: owned.as_raw_fd() },
        size,
        flags,
        reserved: [0; 16],
    };
    let mut memory: cu::CUexternalMemory = core::ptr::null_mut();
    // SAFETY: `owned` is an open descriptor for the call; the driver
    // writes `memory` only on success.
    let r = unsafe { cu::cuImportExternalMemory(&mut memory, &desc) };
    // A failed import leaves the duplicate with `owned`, which closes it.
    check(r, "cuImportExternalMemory")?;
    // A successful one gave it to the driver.
    let _now_the_drivers = owned.into_raw_fd();
    Ok(memory)
}

/// Import a semaphore whose signals ride `stream`. The caller binds the
/// context first.
pub(crate) fn import_semaphore(
    handle: ExternalSemaphoreHandle<'_>,
    stream: &Arc<CudaStream>,
) -> Result<ExternalSemaphore, GpuPeerError> {
    #[cfg(windows)]
    use cu::CUexternalSemaphoreHandleType as Kind;
    let raw = match handle {
        #[cfg(windows)]
        ExternalSemaphoreHandle::D3D12Fence(h) => {
            import_semaphore_win32(Kind::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE, h)?
        }
        #[cfg(windows)]
        ExternalSemaphoreHandle::TimelineWin32(h) => import_semaphore_win32(
            Kind::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32,
            h,
        )?,
        #[cfg(unix)]
        ExternalSemaphoreHandle::TimelineFd(fd) => import_semaphore_fd(fd)?,
    };
    Ok(ExternalSemaphore { raw, stream: Arc::clone(stream) })
}

#[cfg(windows)]
fn import_semaphore_win32(
    kind: cu::CUexternalSemaphoreHandleType,
    handle: BorrowedHandle<'_>,
) -> Result<cu::CUexternalSemaphore, GpuPeerError> {
    let desc = cu::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC {
        type_: kind,
        handle: cu::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 {
            win32: cu::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                handle: handle.as_raw_handle(),
                name: core::ptr::null(),
            },
        },
        flags: 0,
        reserved: [0; 16],
    };
    let mut raw: cu::CUexternalSemaphore = core::ptr::null_mut();
    // SAFETY: as in `import_memory_win32`.
    let r = unsafe { cu::cuImportExternalSemaphore(&mut raw, &desc) };
    check(r, "cuImportExternalSemaphore")?;
    Ok(raw)
}

#[cfg(unix)]
fn import_semaphore_fd(fd: BorrowedFd<'_>) -> Result<cu::CUexternalSemaphore, GpuPeerError> {
    let owned = fd.try_clone_to_owned().map_err(GpuPeerError::Io)?;
    let desc = cu::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC {
        type_: cu::CUexternalSemaphoreHandleType::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD,
        handle: cu::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 { fd: owned.as_raw_fd() },
        flags: 0,
        reserved: [0; 16],
    };
    let mut raw: cu::CUexternalSemaphore = core::ptr::null_mut();
    // SAFETY: as in `import_memory_fd`.
    let r = unsafe { cu::cuImportExternalSemaphore(&mut raw, &desc) };
    check(r, "cuImportExternalSemaphore")?;
    let _now_the_drivers = owned.into_raw_fd();
    Ok(raw)
}

/// Ids of imports, unique in the process, so a handle from a released
/// import or from another peer names no live entry.
static NEXT_IMPORT_ID: AtomicU32 = AtomicU32::new(1);

fn next_import_id() -> u32 {
    loop {
        let id = NEXT_IMPORT_ID.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

/// One live import.
pub(crate) struct Import {
    memory: cu::CUexternalMemory,
    /// Device address of the mapped buffer.
    pub(crate) addr: u64,
    /// Bytes of the mapped buffer.
    pub(crate) len: u64,
    id: u32,
    /// The newest submission on each lane that gets to the buffer.
    newest: Vec<Option<u32>>,
}

impl Import {
    /// The newest submission on each lane that gets to the buffer, as
    /// `(lane, seq)`.
    pub(crate) fn newest(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.newest
            .iter()
            .enumerate()
            .filter_map(|(lane, seq)| seq.map(|seq| (lane as u32, seq)))
    }
}

/// The buffers a peer has imported, by entry. Released on drop.
pub(crate) struct Imports {
    entries: Vec<Option<Import>>,
    free: Vec<u32>,
    ctx: Arc<CudaContext>,
}

// SAFETY: the imports are driver objects, used only through driver calls
// made with their context bound, and the registry is changed only
// through `&mut`.
unsafe impl Send for Imports {}
// SAFETY: a shared reference only reads the entries.
unsafe impl Sync for Imports {}

impl Imports {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Self {
        Self { entries: Vec::new(), free: Vec::new(), ctx: Arc::clone(ctx) }
    }

    /// Keep an import, returning its entry and id.
    pub(crate) fn insert(
        &mut self,
        memory: cu::CUexternalMemory,
        addr: u64,
        len: u64,
        lanes: u32,
    ) -> (u32, u32) {
        let id = next_import_id();
        let import = Import { memory, addr, len, id, newest: vec![None; lanes as usize] };
        let entry = match self.free.pop() {
            Some(entry) => {
                self.entries[entry as usize] = Some(import);
                entry
            }
            None => {
                self.entries.push(Some(import));
                (self.entries.len() - 1) as u32
            }
        };
        (entry, id)
    }

    /// The live import at `entry` with `id`.
    pub(crate) fn get(&self, entry: u32, id: u32) -> Result<&Import, GpuPeerError> {
        match self.entries.get(entry as usize) {
            Some(Some(import)) if import.id == id => Ok(import),
            _ => Err(GpuPeerError::Unavailable(
                "the imported buffer was released, or was imported by another peer",
            )),
        }
    }

    /// Record `seq` on `lane` as the newest submission that uses `entry`.
    pub(crate) fn note_submission(&mut self, entry: u32, lane: u32, seq: u32) {
        if let Some(Some(import)) = self.entries.get_mut(entry as usize)
            && let Some(newest) = import.newest.get_mut(lane as usize)
        {
            *newest = Some(seq);
        }
    }

    /// Unmap and destroy the import at `entry` with `id`. The caller
    /// has made sure nothing still gets to it.
    pub(crate) fn release(&mut self, entry: u32, id: u32) -> Result<(), GpuPeerError> {
        self.get(entry, id)?;
        let import = self.entries[entry as usize].take().expect("checked live above");
        self.free.push(entry);
        self.ctx
            .bind_to_thread()
            .map_err(|e| GpuPeerError::Driver(format!("bind_to_thread: {e:?}")))?;
        free_import(&import)
    }
}

fn free_import(import: &Import) -> Result<(), GpuPeerError> {
    // SAFETY: the address is the import's one mapped buffer, freed once
    // here with the cuMemFree its mapping call names.
    let unmapped = unsafe { cu::cuMemFree_v2(import.addr) };
    // SAFETY: imported once, with its one buffer freed above.
    let destroyed = unsafe { cu::cuDestroyExternalMemory(import.memory) };
    check(unmapped, "cuMemFree")?;
    check(destroyed, "cuDestroyExternalMemory")
}

impl Drop for Imports {
    fn drop(&mut self) {
        if self.entries.iter().all(Option::is_none) {
            return;
        }
        if let Err(e) = self.ctx.bind_to_thread() {
            notice!("flynnel gpu_peer: could not bind the context to release imported buffers: {e:?}");
            return;
        }
        for import in self.entries.iter_mut().filter_map(Option::take) {
            if let Err(e) = free_import(&import) {
                notice!("flynnel gpu_peer: releasing an imported buffer at teardown: {e}");
            }
        }
    }
}

/// The CUDA device at `ordinal`, with the driver initialized, or `None`
/// where there is no driver or no such device.
fn device(ordinal: usize) -> Option<cu::CUdevice> {
    if !crate::backend::detect::cuda_available() {
        return None;
    }
    // SAFETY: only attempts to load the driver library and reports
    // whether one resolved.
    if !unsafe { cu::is_culib_present() } {
        return None;
    }
    cudarc::driver::result::init().ok()?;
    let ordinal = i32::try_from(ordinal).ok()?;
    let mut dev: cu::CUdevice = 0;
    // SAFETY: an out parameter and an ordinal the driver validates.
    let r = unsafe { cu::cuDeviceGet(&mut dev, ordinal) };
    (r == cu::CUresult::CUDA_SUCCESS).then_some(dev)
}

/// The LUID of CUDA device `ordinal`: the eight bytes of the Windows
/// `LUID` structure, `LowPart` first, as D3D12 and DXGI report an
/// adapter's. `None` outside Windows, where devices have none, and where
/// there is no such device.
pub fn device_luid(ordinal: usize) -> Option<[u8; 8]> {
    let dev = device(ordinal)?;
    let mut luid = [0 as core::ffi::c_char; 8];
    let mut node_mask: core::ffi::c_uint = 0;
    // SAFETY: an eight-byte out buffer and an out word, both written
    // only on success.
    let r = unsafe { cu::cuDeviceGetLuid(luid.as_mut_ptr(), &mut node_mask, dev) };
    (r == cu::CUresult::CUDA_SUCCESS).then(|| luid.map(|b| b as u8))
}

/// The UUID of CUDA device `ordinal`, as Vulkan reports a physical
/// device's `deviceUUID`. `None` where there is no such device.
pub fn device_uuid(ordinal: usize) -> Option<[u8; 16]> {
    let dev = device(ordinal)?;
    let mut uuid = cu::CUuuid { bytes: [0; 16] };
    // SAFETY: an out structure written only on success.
    let r = unsafe { cu::cuDeviceGetUuid_v2(&mut uuid, dev) };
    (r == cu::CUresult::CUDA_SUCCESS).then(|| uuid.bytes.map(|b| b as u8))
}

/// How many CUDA devices the driver reports, 0 without one.
fn device_count() -> usize {
    if device(0).is_none() {
        return 0;
    }
    let mut count: i32 = 0;
    // SAFETY: an out parameter, with the driver initialized by `device`.
    let r = unsafe { cu::cuDeviceGetCount(&mut count) };
    if r == cu::CUresult::CUDA_SUCCESS { count.max(0) as usize } else { 0 }
}

/// The ordinal of the CUDA device whose LUID is `luid`, in the byte
/// order [`device_luid`] gives.
pub fn device_for_luid(luid: [u8; 8]) -> Option<usize> {
    (0..device_count()).find(|&ordinal| device_luid(ordinal) == Some(luid))
}

/// The ordinal of the CUDA device whose UUID is `uuid`.
pub fn device_for_uuid(uuid: [u8; 16]) -> Option<usize> {
    (0..device_count()).find(|&ordinal| device_uuid(ordinal) == Some(uuid))
}
