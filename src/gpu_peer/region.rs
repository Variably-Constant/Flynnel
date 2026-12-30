//! The shared region: a memory-mapped file registered with the CUDA
//! driver so the same physical pages are addressable by this process,
//! by other processes mapping the same file, and by GPU kernels.
//!
//! Registration uses `cuMemHostRegister_v2(.., DEVICEMAP)` through
//! cudarc's dynamically loaded driver bindings - no CUDA toolkit is
//! involved at build time. The device observes the region at a
//! different virtual address (`cuMemHostGetDevicePointer_v2`), so all
//! cross-device state is exchanged as byte offsets and translated on
//! each side ([`PeerRegion::dev_base`] + offset for kernel arguments).
//!
//! Drop order is load-bearing: unregister before the mapping unmaps
//! and the file closes (mirrors the mmap-then-file teardown rule the
//! storage tier uses on Windows).

use std::cell::Cell;
use std::fs::OpenOptions;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use cudarc::driver::CudaContext;
use cudarc::driver::sys as cu;
use memmap2::MmapMut;

use super::{GpuPeerError, note_teardown};
use super::layout::{self, Geometry};

/// `CU_MEMHOSTREGISTER_DEVICEMAP`: map the registered range into the
/// device address space (cuda.h flag value).
const REGISTER_DEVICEMAP: u32 = 0x02;

/// A file-backed, page-locked, GPU-visible shared region. It is `Send` and
/// not `Sync`, because [`Self::write_bytes`] is right for one thread at a
/// time.
pub struct PeerRegion {
    _one_thread: PhantomData<Cell<()>>,
    ctx: Arc<CudaContext>,
    map: MmapMut,
    dev_base: u64,
    geometry: Geometry,
    path: PathBuf,
    remove_on_drop: bool,
    registered: bool,
}

impl PeerRegion {
    /// Create (or truncate) the backing file at `path`, size it for
    /// `geometry`, pre-fault every page (registration pins resident
    /// pages), zero the control state, and register the mapping with
    /// the CUDA driver.
    pub fn create(
        ctx: &Arc<CudaContext>,
        path: &Path,
        geometry: Geometry,
        remove_on_drop: bool,
    ) -> Result<Self, GpuPeerError> {
        let map = map_new_file(path, geometry.region_bytes(), remove_on_drop)
            .map_err(GpuPeerError::Io)?;
        Self::from_map(ctx, map, path.to_path_buf(), geometry, remove_on_drop)
    }

    /// Zero the control state of a mapping [`map_new_file`] made and
    /// register it with the CUDA driver. The region removes the file at
    /// `path` on drop when `remove_on_drop` is set.
    pub(super) fn from_map(
        ctx: &Arc<CudaContext>,
        map: MmapMut,
        path: PathBuf,
        geometry: Geometry,
        remove_on_drop: bool,
    ) -> Result<Self, GpuPeerError> {
        let mut region = Self {
            _one_thread: PhantomData,
            ctx: Arc::clone(ctx),
            map,
            dev_base: 0,
            geometry,
            path,
            remove_on_drop,
            registered: false,
        };
        region.write_header();
        region.register()?;
        Ok(region)
    }

    fn write_header(&mut self) {
        self.store_u64(layout::HDR_MAGIC_OFF, layout::MAGIC);
        self.store_u32(layout::HDR_VERSION_OFF, layout::VERSION);
        self.store_u32(layout::HDR_LANES_OFF, self.geometry.lanes);
        self.store_u32(layout::HDR_SLOT_BYTES_OFF, self.geometry.slot_bytes);
        self.store_u32(layout::HDR_SLOTS_PER_OFF, self.geometry.slots_per_lane);
    }

    fn register(&mut self) -> Result<(), GpuPeerError> {
        self.ctx
            .bind_to_thread()
            .map_err(|e| GpuPeerError::Driver(format!("bind_to_thread: {e:?}")))?;
        let base = self.map.as_mut_ptr() as *mut core::ffi::c_void;
        let bytes = self.geometry.region_bytes();
        // SAFETY: `base..base+bytes` is a valid private mapping owned by
        // `self.map`, which outlives the registration (drop unregisters
        // first). DEVICEMAP is the documented flag for device-visible
        // registration.
        let r = unsafe { cu::cuMemHostRegister_v2(base, bytes, REGISTER_DEVICEMAP) };
        if r != cu::CUresult::CUDA_SUCCESS {
            return Err(GpuPeerError::Driver(registration_refused(r, &self.path)));
        }
        self.registered = true;
        let mut dptr: cu::CUdeviceptr = 0;
        // SAFETY: `base` was successfully registered above.
        let r = unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dptr, base, 0) };
        if r != cu::CUresult::CUDA_SUCCESS {
            return Err(GpuPeerError::Driver(format!(
                "cuMemHostGetDevicePointer_v2: {r:?}"
            )));
        }
        self.dev_base = dptr as u64;
        Ok(())
    }

    /// Device-side base address for kernel arguments.
    #[inline]
    pub fn dev_base(&self) -> u64 {
        self.dev_base
    }

    /// Region geometry.
    #[inline]
    pub fn geometry(&self) -> Geometry {
        self.geometry
    }

    /// Backing file path (other processes open this to attach).
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The owning CUDA context.
    #[inline]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    #[inline]
    fn base_ptr(&self) -> *mut u8 {
        self.map.as_ptr() as *mut u8
    }

    /// The shared u32 word at a byte offset, as an atomic.
    #[inline]
    fn word_u32(&self, off: usize) -> &AtomicU32 {
        assert!(off.is_multiple_of(4), "offset {off} is not a u32 word's");
        // SAFETY: `at` checked the bounds, and the offset is 4-byte aligned
        // in a page-aligned mapping that lives as long as `self`; every host
        // access to a shared word is atomic, which is what the device's
        // concurrent accesses require.
        unsafe { AtomicU32::from_ptr(self.at(off, 4).cast::<u32>()) }
    }

    /// The address of `len` bytes at `off`.
    ///
    /// # Panics
    ///
    /// When they are not all inside the region.
    #[inline]
    fn at(&self, off: usize, len: usize) -> *mut u8 {
        let bytes = self.map.len();
        assert!(
            len <= bytes && off <= bytes - len,
            "{len} bytes at offset {off} are not inside the region of {bytes} bytes"
        );
        // SAFETY: the check above.
        unsafe { self.base_ptr().add(off) }
    }

    /// The shared u64 word at a byte offset, as an atomic.
    #[inline]
    fn word_u64(&self, off: usize) -> &AtomicU64 {
        assert!(off.is_multiple_of(8), "offset {off} is not a u64 word's");
        // SAFETY: as in `word_u32`, 8-byte aligned.
        unsafe { AtomicU64::from_ptr(self.at(off, 8).cast::<u64>()) }
    }

    /// Relaxed u32 load at a byte offset; the protocol's fences order it.
    #[inline]
    pub fn load_u32(&self, off: usize) -> u32 {
        self.word_u32(off).load(Ordering::Relaxed)
    }

    /// Relaxed u32 store at a byte offset; the protocol's fences order it.
    #[inline]
    pub fn store_u32(&self, off: usize, v: u32) {
        self.word_u32(off).store(v, Ordering::Relaxed)
    }

    /// Relaxed u64 load at a byte offset; the protocol's fences order it.
    #[inline]
    pub fn load_u64(&self, off: usize) -> u64 {
        self.word_u64(off).load(Ordering::Relaxed)
    }

    /// Relaxed u64 store at a byte offset; the protocol's fences order it.
    #[inline]
    pub fn store_u64(&self, off: usize, v: u64) {
        self.word_u64(off).store(v, Ordering::Relaxed)
    }

    /// Copy `src` into the region at `off` (payload writes; the
    /// release fence + index store come after this returns).
    #[inline]
    pub fn write_bytes(&self, off: usize, src: &[u8]) {
        let to = self.at(off, src.len());
        // SAFETY: `at` checked the bounds; one thread at a time uses the
        // region, and the slot is the producer's until the index store
        // publishes it.
        unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), to, src.len()) };
    }

    /// Copy `len` bytes from the region at `off` into `dst`.
    #[inline]
    pub fn read_bytes(&self, off: usize, dst: &mut [u8]) {
        let from = self.at(off, dst.len());
        // SAFETY: `at` checked the bounds; the source slot was released to
        // the producer by the consumer's index store (acquire observed).
        unsafe { core::ptr::copy_nonoverlapping(from, dst.as_mut_ptr(), dst.len()) };
    }

    /// Full store fence: payload writes drain before the index store
    /// that publishes them (x86: compiler barrier + sfence).
    #[inline]
    pub fn release_fence(&self) {
        core::sync::atomic::fence(Ordering::SeqCst);
    }
}

/// Creates (or truncates) the file at `path`, sizes it to `bytes`,
/// reserves its storage, maps it and writes every page, so the whole
/// range is resident when the driver pins it. When a step after the
/// file exists fails and `remove_on_failure` is set, the file is removed
/// before the error returns, and a removal that fails is noted.
pub(super) fn map_new_file(
    path: &Path,
    bytes: usize,
    remove_on_failure: bool,
) -> std::io::Result<MmapMut> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    let mapped = size_and_map(&file, bytes);
    drop(file);
    if mapped.is_err()
        && remove_on_failure
        && let Err(e) = std::fs::remove_file(path)
    {
        notice!(
            "flynnel gpu_peer: could not remove the region file {} after creating it failed: {e}",
            path.display()
        );
    }
    mapped
}

/// Sizes `file` to `bytes`, reserves its storage, maps it and writes
/// every page.
fn size_and_map(file: &std::fs::File, bytes: usize) -> std::io::Result<MmapMut> {
    file.set_len(bytes as u64)?;
    reserve(file, bytes)?;
    // SAFETY: the file was just sized to `bytes`; the mapping goes to one
    // region, which outlives every offset accessor and gets to a shared
    // word only as an atomic.
    let mut map = unsafe { MmapMut::map_mut(file)? };
    for off in (0..bytes).step_by(4096) {
        map[off] = 0;
    }
    Ok(map)
}

/// Reserves the file's storage on Linux, so a filesystem without room
/// for the region refuses here with an error, where writing the pages of
/// an unreserved file on a full tmpfs stops the process with SIGBUS.
/// Elsewhere `set_len` alone sizes the file.
#[cfg(target_os = "linux")]
fn reserve(file: &std::fs::File, bytes: usize) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let len = libc::off_t::try_from(bytes)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    // SAFETY: the descriptor belongs to `file`, which stays open for the
    // whole call.
    match unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, len) } {
        0 => Ok(()),
        code => Err(std::io::Error::from_raw_os_error(code)),
    }
}

#[cfg(not(target_os = "linux"))]
fn reserve(_file: &std::fs::File, _bytes: usize) -> std::io::Result<()> {
    Ok(())
}

/// The mapped file of a region whose config names no path, and the path
/// it is at. On Linux the file goes in /dev/shm when that is a tmpfs,
/// since the CUDA driver page-locks a shared file mapping there and
/// refuses one on an overlay or disk filesystem; when the file cannot be
/// made there it goes in the temp directory, with a note saying why.
/// Elsewhere it goes in the temp directory.
pub(super) fn default_backing(name: &str, bytes: usize) -> std::io::Result<(MmapMut, PathBuf)> {
    backing_in(shm_dir().as_deref(), &std::env::temp_dir(), name, bytes)
}

/// The file `name` in `first` when one is given and the file can be made
/// there, otherwise in `fallback`. A refusal in `first` is noted.
fn backing_in(
    first: Option<&Path>,
    fallback: &Path,
    name: &str,
    bytes: usize,
) -> std::io::Result<(MmapMut, PathBuf)> {
    if let Some(dir) = first {
        let path = dir.join(name);
        match map_new_file(&path, bytes, true) {
            Ok(map) => return Ok((map, path)),
            Err(e) => notice!(
                "flynnel gpu_peer: could not create the region file in {} ({e}), so it goes in {}",
                dir.display(),
                fallback.display()
            ),
        }
    }
    let path = fallback.join(name);
    let map = map_new_file(&path, bytes, true)?;
    Ok((map, path))
}

/// /dev/shm on Linux when it is a tmpfs; nothing elsewhere.
fn shm_dir() -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    if shm_is_tmpfs() {
        return Some(PathBuf::from("/dev/shm"));
    }
    None
}

/// Whether /dev/shm is a tmpfs, read with statfs. A host without
/// /dev/shm reads false; any other statfs failure also reads false and
/// is noted.
#[cfg(target_os = "linux")]
fn shm_is_tmpfs() -> bool {
    let mut st = core::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: the path is a NUL-terminated literal, and `st` has room for
    // the one record statfs writes when it returns 0.
    if unsafe { libc::statfs(c"/dev/shm".as_ptr(), st.as_mut_ptr()) } != 0 {
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::NotFound {
            notice!(
                "flynnel gpu_peer: could not read the filesystem of /dev/shm ({e}), so a region \
                 whose config names no path goes in the temp directory"
            );
        }
        return false;
    }
    // SAFETY: statfs returned 0, so it filled the record.
    let st = unsafe { st.assume_init() };
    i128::from(st.f_type) == i128::from(libc::TMPFS_MAGIC)
}

/// The error text for a registration the driver refused: its code, and
/// for CUDA_ERROR_INVALID_VALUE the region's path and that on Linux the
/// driver page-locks a file mapping only on a shared-memory filesystem.
#[cfg(target_os = "linux")]
fn registration_refused(r: cu::CUresult, path: &Path) -> String {
    if r == cu::CUresult::CUDA_ERROR_INVALID_VALUE {
        format!(
            "cuMemHostRegister_v2: {r:?} for the region file {}; on Linux the driver page-locks \
             a file mapping only on a shared-memory filesystem, such as /dev/shm",
            path.display()
        )
    } else {
        format!("cuMemHostRegister_v2: {r:?}")
    }
}

/// The error text for a registration the driver refused: its code.
#[cfg(not(target_os = "linux"))]
fn registration_refused(r: cu::CUresult, _path: &Path) -> String {
    format!("cuMemHostRegister_v2: {r:?}")
}

impl Drop for PeerRegion {
    fn drop(&mut self) {
        if self.registered {
            let base = self.map.as_mut_ptr() as *mut core::ffi::c_void;
            // SAFETY: registered in `register`; unregister must precede
            // the MmapMut drop (unmap) below, which happens also when this
            // fails.
            note_teardown("cuMemHostUnregister", unsafe { cu::cuMemHostUnregister(base) });
            self.registered = false;
        }
        if self.remove_on_drop {
            // Mapping drops with `self.map` after this body; file
            // removal is best-effort (another attached process keeps
            // the contents alive on its own handle).
            drop(std::fs::remove_file(&self.path));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory for one test, in the temp directory, named for
    /// the test and the process.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("flynnel-region-{name}-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("an earlier run's scratch directory can be removed");
        }
        std::fs::create_dir_all(&dir).expect("this test's scratch directory can be made");
        dir
    }

    #[test]
    fn a_region_file_the_first_directory_refuses_is_made_in_the_fallback() {
        let fallback = scratch("fallback");
        let refused = fallback.join("no-such-directory");
        let (map, path) = backing_in(Some(&refused), &fallback, "region.bin", 8192)
            .expect("the fallback directory takes the file");
        assert_eq!(path, fallback.join("region.bin"));
        assert_eq!(map.len(), 8192);
        assert!(!refused.exists(), "nothing was made where the file was refused");
        drop(map);
        std::fs::remove_dir_all(&fallback).expect("the scratch directory can be removed");
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_region_file_too_large_to_make_is_removed() {
        let dir = scratch("too-large");
        let path = dir.join("region.bin");
        // 1 PiB: more than any test host has free, more than ext4's
        // largest file, and more than a 64-bit process can map.
        let made = map_new_file(&path, 1 << 50, true);
        assert!(made.is_err(), "a 1 PiB region file was made");
        assert!(!path.exists(), "the file of a failed creation was left behind");
        std::fs::remove_dir_all(&dir).expect("the scratch directory can be removed");
    }

    #[test]
    fn a_default_region_file_goes_where_this_host_page_locks_one() {
        let expected = match shm_dir() {
            Some(dir) => dir,
            None => std::env::temp_dir(),
        };
        let name = format!("flynnel-region-default-{}.bin", std::process::id());
        let (map, path) =
            default_backing(&name, 8192).expect("the default region file can be made");
        assert_eq!(path, expected.join(&name));
        drop(map);
        std::fs::remove_file(&path).expect("the default region file can be removed");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dev_shm_reads_as_a_tmpfs_exactly_when_the_mount_table_shows_it() {
        let mounts = std::fs::read_to_string("/proc/mounts").expect("/proc/mounts can be read");
        let listed = mounts.lines().rev().find_map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            match (fields.get(1), fields.get(2)) {
                (Some(&"/dev/shm"), Some(&kind)) => Some(kind.to_owned()),
                _ => None,
            }
        });
        assert_eq!(
            shm_is_tmpfs(),
            listed.as_deref() == Some("tmpfs"),
            "/proc/mounts lists /dev/shm as {listed:?}"
        );
    }
}
