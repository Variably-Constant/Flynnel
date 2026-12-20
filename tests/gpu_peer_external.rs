//! A buffer another API exported, imported into a GPU peer: user ops, the
//! built-in copy, wide kernels and the bulk copies reach it, the bytes
//! land in the exporter's own memory, and a handle is refused once its
//! buffer is released.
//!
//! The exporter is CUDA's virtual memory management: an allocation made
//! shareable as an opaque Win32 handle or file descriptor, the handle
//! types Vulkan exports, imported back through the external-memory path.
//! What landed is read through a separate mapping of the allocation, so
//! a check sees the exporter's memory rather than the import.
//!
//! Requires a CUDA device; the user-op and wide-kernel tests also need
//! NVRTC.
#![cfg(feature = "gpu-peer")]

use std::sync::Arc;
use std::time::Duration;

use cudarc::driver::CudaContext;
use cudarc::driver::sys as cu;
use flynnel::gpu_peer::{
    ExternalBufferDesc, ExternalMemoryHandle, GpuPeer, GpuPeerConfig, GpuPeerError, OP_ADD1_F32_V,
    OP_V2X, STATUS_DONE, device_for_uuid, layout,
};

mod common;

/// Op 400 writes byte `i` of its buffer as `i * 7 + seed`, the seed in
/// argument word 0, spread over every thread of the team, and reports the
/// `count` it was given in word 1. Op 401 retires once the buffer's first
/// word is nonzero and yields until then.
const OPS: &str = r#"
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    volatile unsigned* args = (volatile unsigned*)payload;
    if (block == (unsigned char*)0) return 1u;
    if (op == 400u) {
        unsigned seed = args[0];
        unsigned stride = blockDim.x * team_size;
        for (unsigned i = team_rank * blockDim.x + threadIdx.x; i < count; i += stride)
            block[i] = (unsigned char)(i * 7u + seed);
        if (team_rank == 0u && threadIdx.x == 0) args[1] = count;
        return 0u;
    }
    if (op == 401u) {
        volatile unsigned* flag = (volatile unsigned*)block;
        return *flag != 0u ? 0u : FLYNNEL_USER_YIELD;
    }
    return 1u;
}
"#;

const OP_FILL: u32 = layout::OP_USER_BASE + 300;
const OP_WAIT_FOR_FLAG: u32 = layout::OP_USER_BASE + 301;
const PREFIX: usize = layout::RESIDENT_PARAMS_BYTES;

/// Bytes imported in each test: four times the default pool block, so a
/// fill crosses any boundary a block-sized assumption would stop at.
const LEN: usize = 256 * 1024;

/// A full kernel for the wide path: byte `i` of `p` becomes `i ^ 0x5A`.
const WIDE: &str = r#"
extern "C" __global__ void fill_xor(unsigned char* p, unsigned n)
{
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[i] = (unsigned char)(i ^ 0x5Au);
}
"#;

fn ok(r: cu::CUresult, call: &str) {
    assert_eq!(r, cu::CUresult::CUDA_SUCCESS, "{call}");
}

fn fill_expected(len: usize, seed: u32) -> Vec<u8> {
    (0..len as u32).map(|i| i.wrapping_mul(7).wrapping_add(seed) as u8).collect()
}

fn seed_args(seed: u32) -> [u8; 8] {
    let mut args = [0u8; 8];
    args[..4].copy_from_slice(&seed.to_le_bytes());
    args
}

/// `OBJECT_ATTRIBUTES` from ntdef.h, which CUDA takes as the Win32 export's
/// metadata; null fields give the default security.
#[cfg(windows)]
#[repr(C)]
struct ObjectAttributes {
    length: u32,
    root_directory: *mut core::ffi::c_void,
    object_name: *mut core::ffi::c_void,
    attributes: u32,
    security_descriptor: *mut core::ffi::c_void,
    security_quality_of_service: *mut core::ffi::c_void,
}

/// A device allocation exported as an opaque OS handle and mapped in
/// this process, so a test can read what landed in it without the import.
struct Exported {
    ctx: Arc<CudaContext>,
    allocation: cu::CUmemGenericAllocationHandle,
    va: cu::CUdeviceptr,
    size: usize,
    #[cfg(windows)]
    handle: std::os::windows::io::OwnedHandle,
    #[cfg(unix)]
    fd: std::os::fd::OwnedFd,
}

impl Exported {
    /// At least `bytes` of device memory on the peer's device, zeroed.
    fn new(peer: &GpuPeer, bytes: usize) -> Self {
        let ctx = Arc::clone(peer.context());
        ctx.bind_to_thread().expect("bind the peer's context");
        #[cfg(windows)]
        let handle_type = cu::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_WIN32;
        #[cfg(unix)]
        let handle_type = cu::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        #[cfg(windows)]
        let mut attributes = ObjectAttributes {
            length: core::mem::size_of::<ObjectAttributes>() as u32,
            root_directory: core::ptr::null_mut(),
            object_name: core::ptr::null_mut(),
            attributes: 0,
            security_descriptor: core::ptr::null_mut(),
            security_quality_of_service: core::ptr::null_mut(),
        };
        #[cfg(windows)]
        let metadata = (&raw mut attributes).cast::<core::ffi::c_void>();
        #[cfg(unix)]
        let metadata = core::ptr::null_mut();
        let location = cu::CUmemLocation {
            type_: cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        };
        let prop = cu::CUmemAllocationProp {
            type_: cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
            requestedHandleTypes: handle_type,
            location,
            win32HandleMetaData: metadata,
            allocFlags: cu::CUmemAllocationProp_st__bindgen_ty_1 {
                compressionType: 0,
                gpuDirectRDMACapable: 0,
                usage: 0,
                reserved: [0; 4],
            },
        };
        let mut granularity = 0usize;
        // SAFETY: an out word and a complete allocation description.
        ok(
            unsafe {
                cu::cuMemGetAllocationGranularity(
                    &mut granularity,
                    &prop,
                    cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            },
            "cuMemGetAllocationGranularity",
        );
        let size = bytes.next_multiple_of(granularity.max(1));
        let mut allocation: cu::CUmemGenericAllocationHandle = 0;
        // SAFETY: as above, with the size a multiple of the granularity.
        ok(unsafe { cu::cuMemCreate(&mut allocation, size, &prop, 0) }, "cuMemCreate");

        #[cfg(windows)]
        let handle = {
            use std::os::windows::io::{FromRawHandle, OwnedHandle, RawHandle};
            let mut raw: RawHandle = core::ptr::null_mut();
            // SAFETY: the out parameter is a HANDLE for this handle type.
            ok(
                unsafe {
                    cu::cuMemExportToShareableHandle(
                        (&raw mut raw).cast(),
                        allocation,
                        handle_type,
                        0,
                    )
                },
                "cuMemExportToShareableHandle",
            );
            // SAFETY: a fresh NT handle this value now owns.
            unsafe { OwnedHandle::from_raw_handle(raw) }
        };
        #[cfg(unix)]
        let fd = {
            use std::os::fd::{FromRawFd, OwnedFd};
            let mut raw: core::ffi::c_int = -1;
            // SAFETY: the out parameter is an int for this handle type.
            ok(
                unsafe {
                    cu::cuMemExportToShareableHandle(
                        (&raw mut raw).cast(),
                        allocation,
                        handle_type,
                        0,
                    )
                },
                "cuMemExportToShareableHandle",
            );
            // SAFETY: a fresh descriptor this value now owns.
            unsafe { OwnedFd::from_raw_fd(raw) }
        };

        let mut va: cu::CUdeviceptr = 0;
        let access = cu::CUmemAccessDesc {
            location,
            flags: cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: reserve, map and open a range of exactly `size` bytes
        // over the allocation just created, then zero it.
        unsafe {
            ok(cu::cuMemAddressReserve(&mut va, size, 0, 0, 0), "cuMemAddressReserve");
            ok(cu::cuMemMap(va, size, 0, allocation, 0), "cuMemMap");
            ok(cu::cuMemSetAccess(va, size, &access, 1), "cuMemSetAccess");
            ok(cu::cuMemsetD8_v2(va, 0, size), "cuMemsetD8");
            ok(cu::cuCtxSynchronize(), "cuCtxSynchronize");
        }
        Self {
            ctx,
            allocation,
            va,
            size,
            #[cfg(windows)]
            handle,
            #[cfg(unix)]
            fd,
        }
    }

    fn desc(&self, len: u64) -> ExternalBufferDesc<'_> {
        #[cfg(windows)]
        let handle = {
            use std::os::windows::io::AsHandle;
            ExternalMemoryHandle::OpaqueWin32(self.handle.as_handle())
        };
        #[cfg(unix)]
        let handle = {
            use std::os::fd::AsFd;
            ExternalMemoryHandle::OpaqueFd(self.fd.as_fd())
        };
        ExternalBufferDesc {
            handle,
            size: self.size as u64,
            dedicated: false,
            offset: 0,
            len,
            lane: None,
        }
    }

    /// `len` bytes from `offset`, read through this process's own mapping.
    fn read(&self, offset: usize, len: usize) -> Vec<u8> {
        assert!(offset + len <= self.size);
        self.ctx.bind_to_thread().expect("bind the context");
        let mut out = vec![0u8; len];
        // SAFETY: `out` holds `len` bytes and the range lies in the mapping.
        ok(
            unsafe {
                cu::cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), self.va + offset as u64, len)
            },
            "cuMemcpyDtoH",
        );
        out
    }
}

impl Drop for Exported {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_err() {
            return;
        }
        // SAFETY: the mapping and the reservation made in `new`, released
        // once, then the allocation itself. Failures here are teardown.
        unsafe {
            let _unmapped: cu::CUresult = cu::cuMemUnmap(self.va, self.size);
            let _freed: cu::CUresult = cu::cuMemAddressFree(self.va, self.size);
            let _released: cu::CUresult = cu::cuMemRelease(self.allocation);
        }
    }
}

fn user_op_peer(blocks_per_lane: u32) -> GpuPeer {
    GpuPeer::init(GpuPeerConfig {
        user_ops_cuda: Some(OPS.to_string()),
        blocks_per_lane,
        ..GpuPeerConfig::default()
    })
    .expect("a CUDA device and NVRTC are required for this test")
}

#[test]
fn a_user_op_fills_an_imported_buffer_and_the_bytes_are_the_exporters() {
    let _device = common::device();
    for team in [1u32, 4] {
        let mut peer = user_op_peer(team);
        let exported = Exported::new(&peer, LEN);
        let buffer = peer
            .import_external_buffer(exported.desc(LEN as u64))
            .expect("import the exported allocation");
        assert!(buffer.is_imported());
        assert_eq!(buffer.len(), LEN);

        let seed = 11 + team;
        let t = peer.submit_user(OP_FILL, Some(&buffer), &seed_args(seed)).expect("submit");
        assert_eq!(peer.wait(t, Duration::from_secs(10)).expect("the fill retires"), STATUS_DONE);
        let mut result = [0u8; PREFIX + 8];
        peer.read_result(t, &mut result).expect("read the op's report");
        peer.reap(t).expect("reap");
        let count = u32::from_le_bytes(result[PREFIX + 4..PREFIX + 8].try_into().expect("a word"));
        assert_eq!(count as usize, LEN, "team {team}: the op's count is the buffer's length");

        let expected = fill_expected(LEN, seed);
        assert!(
            exported.read(0, LEN) == expected,
            "team {team}: the bytes the op wrote are in the exporter's allocation"
        );
        let mut through_import = vec![0u8; LEN];
        peer.fetch_bulk(&buffer, &mut through_import).expect("read through the import");
        assert!(through_import == expected, "team {team}: the import reads the same bytes");

        peer.unpin(buffer).expect("release the import");
    }
}

/// A built-in op writes a pool block, and the copy op, on the block's
/// lane behind it, carries the result into the buffer at an offset; once
/// with both ends eight-byte aligned and once with neither.
#[test]
fn the_copy_op_carries_a_built_in_ops_result_into_the_buffer() {
    let _device = common::device();
    let mut peer =
        GpuPeer::init(GpuPeerConfig::default()).expect("a CUDA device is required for this test");
    let exported = Exported::new(&peer, LEN);
    let buffer = peer.import_external_buffer(exported.desc(LEN as u64)).expect("import");

    let values: Vec<f32> = (0..1016).map(|i| i as f32 * 0.5 - 100.0).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let plus_one: Vec<u8> = values.iter().flat_map(|v| (v + 1.0).to_le_bytes()).collect();
    let block = peer.pin(&bytes).expect("pin the operand");

    for offset in [8192u64, 65_536 + 3] {
        let add = peer.submit_resident(OP_ADD1_F32_V, &block).expect("submit the add");
        let copy = peer.submit_copy(&block, &buffer, offset).expect("submit the copy");
        assert_eq!(add.lane, copy.lane, "the copy rides the block's lane");
        assert_eq!(peer.wait(add, Duration::from_secs(10)).expect("add retires"), STATUS_DONE);
        assert_eq!(peer.wait(copy, Duration::from_secs(10)).expect("copy retires"), STATUS_DONE);
        peer.reap(add).expect("reap the add");
        peer.reap(copy).expect("reap the copy");

        let at = offset as usize;
        assert!(
            exported.read(at, plus_one.len()) == plus_one,
            "the copy at offset {offset} carried the block as the add left it"
        );
        assert!(
            exported.read(at - 8, 8).iter().all(|&b| b == 0)
                && exported.read(at + plus_one.len(), 8).iter().all(|&b| b == 0),
            "the copy at offset {offset} wrote nothing outside its range"
        );
        // The next round adds one again before copying.
        peer.write_resident(&block, &bytes).expect("restore the operand");
    }

    match peer.submit_copy(&block, &buffer, (LEN - 4) as u64) {
        Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("past the end"), "{why}"),
        other => panic!("a copy past the end of the buffer must be refused, got {other:?}"),
    }
    peer.unpin(block).expect("unpin the operand");
    peer.unpin(buffer).expect("release the import");
}

#[test]
fn a_wide_kernel_reaches_the_buffer_through_its_address() {
    let _device = common::device();
    let mut peer =
        GpuPeer::init(GpuPeerConfig::default()).expect("a CUDA device is required for this test");
    let exported = Exported::new(&peer, LEN);
    let buffer = peer.import_external_buffer(exported.desc(LEN as u64)).expect("import");
    let (addr, len) = peer.resident_ptr(&buffer).expect("the buffer's address");
    assert_eq!(len, LEN);
    let kernel = peer.compile_wide_kernel(WIDE, "fill_xor").expect("NVRTC compiles the kernel");
    peer.launch_wide(&kernel, 0, 256, &[addr], &[LEN as u32]).expect("launch across the buffer");
    let expected: Vec<u8> = (0..LEN as u32).map(|i| (i ^ 0x5A) as u8).collect();
    assert!(exported.read(0, LEN) == expected, "the wide kernel's bytes are the exporter's");
    peer.unpin(buffer).expect("release the import");
}

/// A task that cannot finish until the host says so holds the buffer: the
/// release is refused while it runs and succeeds once it has.
#[test]
fn a_buffer_is_not_released_while_a_task_on_it_runs() {
    let _device = common::device();
    let mut peer = user_op_peer(1);
    let exported = Exported::new(&peer, LEN);
    let buffer = peer.import_external_buffer(exported.desc(LEN as u64)).expect("import");

    let t = peer.submit_user(OP_WAIT_FOR_FLAG, Some(&buffer), &[0u8; 8]).expect("submit");
    match peer.unpin(buffer) {
        Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("has not finished"), "{why}"),
        other => panic!("a release while the task waits on the flag must be refused, got {other:?}"),
    }
    peer.write_resident_bulk(&buffer, &1u32.to_le_bytes()).expect("set the flag");
    assert_eq!(peer.wait(t, Duration::from_secs(10)).expect("the task retires"), STATUS_DONE);
    peer.reap(t).expect("reap");
    peer.unpin(buffer).expect("the release goes through once the task has finished");
}

#[test]
fn a_released_or_foreign_handle_is_refused() {
    let _device = common::device();
    let mut peer = user_op_peer(1);
    let exported = Exported::new(&peer, LEN);
    let first = peer.import_external_buffer(exported.desc(LEN as u64)).expect("first import");
    peer.unpin(first).expect("release the first import");

    let refused = |result: Result<_, GpuPeerError>, what: &str| match result {
        Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("released"), "{what}: {why}"),
        Err(other) => panic!("{what}: refused for the wrong reason: {other}"),
        Ok(_) => panic!("{what}: a released handle was accepted"),
    };
    refused(peer.submit_user(OP_FILL, Some(&first), &seed_args(1)).map(|_| ()), "submit_user");
    refused(peer.resident_ptr(&first).map(|_| ()), "resident_ptr");
    refused(peer.unpin(first), "a second release");

    // A later import may reuse the entry; the first handle still names
    // nothing.
    let second = peer.import_external_buffer(exported.desc(LEN as u64)).expect("second import");
    refused(peer.resident_ptr(&first).map(|_| ()), "the first handle after a re-import");
    peer.resident_ptr(&second).expect("the second handle is live");

    let mut other = user_op_peer(1);
    refused(other.resident_ptr(&second).map(|_| ()), "another peer's handle");
    refused(
        other.submit_user(OP_FILL, Some(&second), &seed_args(1)).map(|_| ()),
        "a submit with another peer's handle",
    );
    drop(other);
    peer.unpin(second).expect("release the second import");
}

#[test]
fn the_slot_path_and_raw_submits_do_not_reach_an_imported_buffer() {
    let _device = common::device();
    let mut peer =
        GpuPeer::init(GpuPeerConfig::default()).expect("a CUDA device is required for this test");
    let exported = Exported::new(&peer, LEN);
    let buffer = peer.import_external_buffer(exported.desc(LEN as u64)).expect("import");

    let slot_path = |result: Result<(), GpuPeerError>, what: &str| match result {
        Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("slot path"), "{what}: {why}"),
        other => panic!("{what}: the slot path must refuse an imported buffer, got {other:?}"),
    };
    slot_path(peer.write_resident(&buffer, &[0u8; 16]), "write_resident");
    slot_path(peer.fetch(&buffer, &mut [0u8; 16]), "fetch");
    slot_path(peer.submit_resident(OP_ADD1_F32_V, &buffer).map(|_| ()), "submit_resident");

    let raw = |result: Result<_, GpuPeerError>, what: &str| match result {
        Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("raw submit"), "{what}: {why}"),
        other => panic!("{what}: a raw submit naming an import must be refused, got {other:?}"),
    };
    raw(peer.submit(OP_V2X, &[0u8; 16]), "OP_V2X");
    raw(
        peer.submit(layout::OP_USER_BASE, &layout::EXTERNAL_BLOCK.to_le_bytes()),
        "a user op naming the external block",
    );

    let mut back = vec![0u8; LEN + 1];
    match peer.fetch_bulk(&buffer, &mut back) {
        Err(GpuPeerError::Unavailable(why)) => assert!(why.contains("past the imported buffer")),
        other => panic!("a read longer than the buffer must be refused, got {other:?}"),
    }
    peer.unpin(buffer).expect("release the import");
}

#[test]
fn an_import_outside_its_memory_object_is_refused() {
    let _device = common::device();
    let mut peer =
        GpuPeer::init(GpuPeerConfig::default()).expect("a CUDA device is required for this test");
    let exported = Exported::new(&peer, LEN);
    let size = exported.size as u64;
    for (offset, len) in [(0, 0), (0, size + 1), (size, 1), (u64::MAX, 2)] {
        let desc = ExternalBufferDesc { offset, len, ..exported.desc(len) };
        match peer.import_external_buffer(desc) {
            Err(GpuPeerError::Unavailable(_)) => {}
            other => panic!("offset {offset} len {len} must be refused, got {other:?}"),
        }
    }
}

#[test]
fn the_peers_device_is_found_by_its_uuid_and_luid() {
    let _device = common::device();
    let peer =
        GpuPeer::init(GpuPeerConfig::default()).expect("a CUDA device is required for this test");
    let uuid = peer.device_uuid().expect("every CUDA device has a UUID");
    assert_eq!(device_for_uuid(uuid), Some(0));
    assert_eq!(device_for_uuid([0xFF; 16]), None);
    #[cfg(windows)]
    {
        let luid = peer.device_luid().expect("a CUDA device under Windows has a LUID");
        assert_eq!(flynnel::gpu_peer::device_for_luid(luid), Some(0));
    }
}
