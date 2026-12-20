//! D3D12 as the exporter of a buffer and a fence a GPU peer imports: a
//! committed buffer and a fence, both shared through NT handles, on the
//! adapter whose LUID is the peer's device. A D3D12 queue waits on the
//! fence at value 1, copies the buffer to a readback buffer and signals a
//! fence of its own. The peer fills the buffer, waits for the fill, and
//! signals 1, so the bytes read back are the fill only if D3D12 waited on
//! the peer's signal and saw its writes.
//!
//! A binary of its own, apart from the other GPU tests; each test makes
//! its D3D12 objects before its GPU peer.
//!
//! Requires a CUDA device on Windows and NVRTC.
#![cfg(all(feature = "gpu-peer", windows))]

use std::os::windows::io::{AsHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::time::{Duration, Instant};

use core::ffi::c_void;

use flynnel::gpu_peer::{
    ExternalBufferDesc, ExternalMemoryHandle, ExternalSemaphoreHandle, GpuPeer, GpuPeerConfig,
    STATUS_DONE, layout,
};

mod common;

/// Op 400 writes byte `i` of its buffer as `i * 7 + seed`, the seed in
/// argument word 0, spread over every thread of the team.
const OPS: &str = r#"
extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload,
    unsigned team_rank, unsigned team_size)
{
    volatile unsigned* args = (volatile unsigned*)payload;
    if (block == (unsigned char*)0 || op != 400u) return 1u;
    unsigned seed = args[0];
    unsigned stride = blockDim.x * team_size;
    for (unsigned i = team_rank * blockDim.x + threadIdx.x; i < count; i += stride)
        block[i] = (unsigned char)(i * 7u + seed);
    return 0u;
}
"#;

const OP_FILL: u32 = layout::OP_USER_BASE + 300;

/// Bytes of the shared buffer.
const LEN: usize = 256 * 1024;

fn fill_expected(len: usize, seed: u32) -> Vec<u8> {
    (0..len as u32).map(|i| i.wrapping_mul(7).wrapping_add(seed) as u8).collect()
}

fn seed_args(seed: u32) -> [u8; 8] {
    let mut args = [0u8; 8];
    args[..4].copy_from_slice(&seed.to_le_bytes());
    args
}

#[repr(C)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Guid {
    Guid { data1, data2, data3, data4 }
}

// Interface ids from the MIDL_INTERFACE declarations in d3d12.h, dxgi.h
// and dxgi1_4.h.
const IID_IDXGI_FACTORY4: Guid =
    guid(0x1bc6_ea02, 0xef36, 0x464f, [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a]);
const IID_IDXGI_ADAPTER: Guid =
    guid(0x2411_e7e1, 0x12ac, 0x4ccf, [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0]);
const IID_ID3D12_DEVICE: Guid =
    guid(0x1898_19f1, 0x1db6, 0x4b57, [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7]);
const IID_ID3D12_RESOURCE: Guid =
    guid(0x6964_42be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
const IID_ID3D12_HEAP: Guid =
    guid(0x6b3b_2502, 0x6e51, 0x45b3, [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3]);
const IID_ID3D12_FENCE: Guid =
    guid(0x0a75_3dcf, 0xc4d8, 0x4b91, [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76]);
const IID_ID3D12_COMMAND_QUEUE: Guid =
    guid(0x0ec8_70a6, 0x5d7e, 0x4c22, [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed]);
const IID_ID3D12_COMMAND_ALLOCATOR: Guid =
    guid(0x6102_dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]);
const IID_ID3D12_GRAPHICS_COMMAND_LIST: Guid =
    guid(0x5b16_0d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);

const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;
const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
const D3D12_HEAP_TYPE_READBACK: u32 = 3;
const D3D12_HEAP_FLAG_NONE: u32 = 0;
const D3D12_HEAP_FLAG_SHARED: u32 = 0x1;
const D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS: u32 = 0xc0;
const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
const D3D12_RESOURCE_STATE_COMMON: u32 = 0;
const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
const D3D12_FENCE_FLAG_NONE: u32 = 0;
const D3D12_FENCE_FLAG_SHARED: u32 = 0x1;
const D3D12_COMMAND_LIST_TYPE_DIRECT: u32 = 0;
const GENERIC_ALL: u32 = 0x1000_0000;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Luid {
    low: u32,
    high: i32,
}

#[repr(C)]
struct HeapProperties {
    kind: u32,
    cpu_page_property: u32,
    memory_pool_preference: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
}

#[repr(C)]
struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[repr(C)]
struct HeapDesc {
    size_in_bytes: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Default)]
struct AllocationInfo {
    size_in_bytes: u64,
    alignment: u64,
}

#[repr(C)]
struct CommandQueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    node_mask: u32,
}

#[repr(C)]
struct Range {
    begin: usize,
    end: usize,
}

#[link(name = "d3d12")]
unsafe extern "system" {
    fn D3D12CreateDevice(
        adapter: *mut c_void,
        minimum_feature_level: u32,
        riid: *const Guid,
        device: *mut *mut c_void,
    ) -> i32;
}

#[link(name = "dxgi")]
unsafe extern "system" {
    fn CreateDXGIFactory2(flags: u32, riid: *const Guid, factory: *mut *mut c_void) -> i32;
}

fn hr(result: i32, call: &str) {
    assert!(result >= 0, "{call}: HRESULT {:#010x}", result as u32);
}

/// A COM interface pointer, released on drop.
struct Com(*mut c_void);

impl Com {
    /// The function in slot `index` of the object's vtable.
    ///
    /// # Safety
    /// `index` is a slot of the interface this pointer is, and `F` is that
    /// slot's signature as the SDK header declares it.
    unsafe fn slot<F: Copy>(&self, index: usize) -> F {
        // SAFETY: a COM object starts with its vtable pointer, and the
        // caller names a slot the vtable has.
        unsafe {
            let vtable = *(self.0 as *const *const *const c_void);
            let entry = *vtable.add(index);
            core::mem::transmute_copy::<*const c_void, F>(&entry)
        }
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        if self.0.is_null() {
            return;
        }
        // SAFETY: IUnknown::Release is slot 2 of every interface.
        unsafe {
            let release: unsafe extern "system" fn(*mut c_void) -> u32 = self.slot(2);
            release(self.0);
        }
    }
}

type CreateObject =
    unsafe extern "system" fn(*mut c_void, *const c_void, *const Guid, *mut *mut c_void) -> i32;

fn buffer_desc(width: u64) -> ResourceDesc {
    ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    }
}

fn heap(kind: u32) -> HeapProperties {
    HeapProperties {
        kind,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 0,
        visible_node_mask: 0,
    }
}

fn committed(device: &Com, heap_kind: u32, heap_flags: u32, state: u32, width: u64) -> Com {
    let props = heap(heap_kind);
    let desc = buffer_desc(width);
    let mut out = core::ptr::null_mut();
    // SAFETY: ID3D12Device::CreateCommittedResource, slot 27.
    unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *const HeapProperties,
            u32,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = device.slot(27);
        hr(
            create(
                device.0,
                &props,
                heap_flags,
                &desc,
                state,
                core::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut out,
            ),
            "CreateCommittedResource",
        );
    }
    Com(out)
}

fn shared_handle(device: &Com, object: &Com) -> OwnedHandle {
    let mut raw: RawHandle = core::ptr::null_mut();
    // SAFETY: ID3D12Device::CreateSharedHandle, slot 31.
    unsafe {
        let create: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            u32,
            *const u16,
            *mut RawHandle,
        ) -> i32 = device.slot(31);
        hr(
            create(device.0, object.0, core::ptr::null(), GENERIC_ALL, core::ptr::null(), &mut raw),
            "CreateSharedHandle",
        );
        OwnedHandle::from_raw_handle(raw)
    }
}

fn completed_value(fence: &Com) -> u64 {
    // SAFETY: ID3D12Fence::GetCompletedValue, slot 8.
    unsafe {
        let get: unsafe extern "system" fn(*mut c_void) -> u64 = fence.slot(8);
        get(fence.0)
    }
}

/// Sets the shared fence to 1 from the CPU when dropped below it, so a
/// test that fails after the queue was submitted does not leave the queue
/// waiting on a signal that will not come.
struct Unblock<'a>(&'a Com);

impl Drop for Unblock<'_> {
    fn drop(&mut self) {
        if completed_value(self.0) < 1 {
            // SAFETY: ID3D12Fence::Signal, slot 10.
            unsafe {
                let signal: unsafe extern "system" fn(*mut c_void, u64) -> i32 = self.0.slot(10);
                signal(self.0.0, 1);
            }
        }
    }
}

/// The D3D12 device on the adapter of CUDA device 0, with the factory and
/// adapter it was made from, and that device's LUID.
fn d3d12_on_the_peers_adapter() -> (Com, Com, Com, [u8; 8]) {
    let luid_bytes =
        flynnel::gpu_peer::device_luid(0).expect("a CUDA device under Windows has a LUID");
    let luid = Luid {
        low: u32::from_le_bytes(luid_bytes[..4].try_into().expect("four bytes")),
        high: i32::from_le_bytes(luid_bytes[4..].try_into().expect("four bytes")),
    };

    let mut factory = core::ptr::null_mut();
    // SAFETY: an interface id and an out pointer.
    hr(unsafe { CreateDXGIFactory2(0, &IID_IDXGI_FACTORY4, &mut factory) }, "CreateDXGIFactory2");
    let factory = Com(factory);
    let mut adapter = core::ptr::null_mut();
    // SAFETY: IDXGIFactory4::EnumAdapterByLuid, slot 26.
    unsafe {
        let enumerate: unsafe extern "system" fn(*mut c_void, Luid, *const Guid, *mut *mut c_void) -> i32 =
            factory.slot(26);
        hr(enumerate(factory.0, luid, &IID_IDXGI_ADAPTER, &mut adapter), "EnumAdapterByLuid");
    }
    let adapter = Com(adapter);
    let mut device = core::ptr::null_mut();
    // SAFETY: an adapter this process holds, a feature level, an id and an
    // out pointer.
    hr(
        unsafe { D3D12CreateDevice(adapter.0, D3D_FEATURE_LEVEL_11_0, &IID_ID3D12_DEVICE, &mut device) },
        "D3D12CreateDevice",
    );
    let device = Com(device);
    let mut device_luid = Luid { low: 0, high: 0 };
    // SAFETY: ID3D12Device::GetAdapterLuid, slot 43, which returns through
    // a pointer under the Windows ABI.
    unsafe {
        let get: unsafe extern "system" fn(*mut c_void, *mut Luid) -> *mut Luid = device.slot(43);
        get(device.0, &mut device_luid);
    }
    assert_eq!(device_luid, luid, "the D3D12 device is on the peer's adapter");
    (factory, adapter, device, luid_bytes)
}

/// The shared fence the peer signals and an unshared one the queue
/// reports its completion on.
fn fences(device: &Com) -> (Com, Com) {
    let mut fence = core::ptr::null_mut();
    let mut done = core::ptr::null_mut();
    // SAFETY: ID3D12Device::CreateFence, slot 36.
    unsafe {
        let create: unsafe extern "system" fn(*mut c_void, u64, u32, *const Guid, *mut *mut c_void) -> i32 =
            device.slot(36);
        hr(create(device.0, 0, D3D12_FENCE_FLAG_SHARED, &IID_ID3D12_FENCE, &mut fence), "CreateFence");
        hr(create(device.0, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12_FENCE, &mut done), "CreateFence");
    }
    (Com(fence), Com(done))
}

fn user_op_peer() -> GpuPeer {
    GpuPeer::init(GpuPeerConfig {
        user_ops_cuda: Some(OPS.to_string()),
        ..GpuPeerConfig::default()
    })
    .expect("a CUDA device and NVRTC are required for this test")
}

/// The peer fills `buffer` and signals the shared fence; the queue, held
/// at that fence until then, copies `source` from `source_offset` into
/// `readback`, and the bytes it copied are returned.
#[expect(clippy::too_many_arguments, reason = "the parts of one D3D12 round trip")]
fn fill_signal_and_read_back(
    device: &Com,
    peer: &mut GpuPeer,
    buffer: &flynnel::gpu_peer::ResidentHandle,
    semaphore: &flynnel::gpu_peer::ExternalSemaphore,
    source: &Com,
    source_offset: u64,
    fence: &Com,
    done: &Com,
) -> Vec<u8> {
    let readback = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_HEAP_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
        LEN as u64,
    );
    let queue_desc =
        CommandQueueDesc { kind: D3D12_COMMAND_LIST_TYPE_DIRECT, priority: 0, flags: 0, node_mask: 0 };
    let mut queue = core::ptr::null_mut();
    let mut allocator = core::ptr::null_mut();
    let mut list = core::ptr::null_mut();
    // SAFETY: ID3D12Device::CreateCommandQueue (slot 8),
    // CreateCommandAllocator (slot 9) and CreateCommandList (slot 12).
    unsafe {
        let create_queue: CreateObject = device.slot(8);
        hr(
            create_queue(device.0, (&raw const queue_desc).cast(), &IID_ID3D12_COMMAND_QUEUE, &mut queue),
            "CreateCommandQueue",
        );
        let create_allocator: unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32 =
            device.slot(9);
        hr(
            create_allocator(device.0, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12_COMMAND_ALLOCATOR, &mut allocator),
            "CreateCommandAllocator",
        );
        let create_list: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            *mut c_void,
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = device.slot(12);
        hr(
            create_list(
                device.0,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                allocator,
                core::ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut list,
            ),
            "CreateCommandList",
        );
    }
    let queue = Com(queue);
    let allocator = Com(allocator);
    let list = Com(list);
    // SAFETY: ID3D12GraphicsCommandList::CopyBufferRegion (slot 15) and
    // Close (slot 9), on a list in its recording state.
    unsafe {
        let copy: unsafe extern "system" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64) =
            list.slot(15);
        copy(list.0, readback.0, 0, source.0, source_offset, LEN as u64);
        let close: unsafe extern "system" fn(*mut c_void) -> i32 = list.slot(9);
        hr(close(list.0), "Close");
    }

    // The queue waits for the peer before it copies.
    // SAFETY: ID3D12CommandQueue::Wait (slot 15), ExecuteCommandLists
    // (slot 10) and Signal (slot 14).
    unsafe {
        let wait: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> i32 = queue.slot(15);
        hr(wait(queue.0, fence.0, 1), "Wait");
        let execute: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) = queue.slot(10);
        execute(queue.0, 1, &list.0);
        let signal: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> i32 = queue.slot(14);
        hr(signal(queue.0, done.0, 1), "Signal");
    }
    let unblock = Unblock(fence);

    assert_eq!(completed_value(fence), 0, "the queue is held at the fence");

    let t = peer.submit_user(OP_FILL, Some(buffer), &seed_args(SEED)).expect("submit the fill");
    assert_eq!(peer.wait(t, Duration::from_secs(10)).expect("the fill retires"), STATUS_DONE);
    peer.reap(t).expect("reap");
    peer.signal_external(semaphore, 1).expect("signal the fence");

    let deadline = Instant::now() + Duration::from_secs(10);
    while completed_value(done) < 1 {
        assert!(
            Instant::now() < deadline,
            "the D3D12 queue did not finish after the peer's signal; the shared fence reads {}",
            completed_value(fence)
        );
        std::thread::yield_now();
    }
    assert_eq!(completed_value(fence), 1, "the shared fence holds the peer's value");

    let mut mapped: *mut c_void = core::ptr::null_mut();
    let read = Range { begin: 0, end: LEN };
    // SAFETY: ID3D12Resource::Map (slot 8) of a readback buffer the queue
    // has finished writing, LEN bytes, then Unmap (slot 9) with nothing
    // written.
    let landed = unsafe {
        let map: unsafe extern "system" fn(*mut c_void, u32, *const Range, *mut *mut c_void) -> i32 =
            readback.slot(8);
        hr(map(readback.0, 0, &read, &mut mapped), "Map");
        let bytes = std::slice::from_raw_parts(mapped as *const u8, LEN).to_vec();
        let unmap: unsafe extern "system" fn(*mut c_void, u32, *const Range) = readback.slot(9);
        unmap(readback.0, 0, &Range { begin: 0, end: 0 });
        bytes
    };
    drop(unblock);
    drop((list, allocator, queue, readback));
    landed
}

const SEED: u32 = 23;

/// The D3D12 side is built before the peer, the order the D3D12 interop
/// samples use. The peer signals the shared fence and the queue reports
/// its own completion on a second fence: a value a queue has already been
/// told to signal on a fence is one the peer cannot signal below.
#[test]
fn a_d3d12_queue_waits_on_the_peers_signal_and_reads_its_writes() {
    let _device = common::device();
    let (factory, adapter, device, luid_bytes) = d3d12_on_the_peers_adapter();
    let shared = committed(
        &device,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_FLAG_SHARED,
        D3D12_RESOURCE_STATE_COMMON,
        LEN as u64,
    );
    let mut allocation = AllocationInfo::default();
    let desc = buffer_desc(LEN as u64);
    // SAFETY: ID3D12Device::GetResourceAllocationInfo, slot 25, which
    // returns through a pointer under the Windows ABI.
    unsafe {
        let get: unsafe extern "system" fn(
            *mut c_void,
            *mut AllocationInfo,
            u32,
            u32,
            *const ResourceDesc,
        ) -> *mut AllocationInfo = device.slot(25);
        get(device.0, &mut allocation, 0, 1, &desc);
    }
    assert!(allocation.size_in_bytes >= LEN as u64);
    let (fence, done) = fences(&device);
    let buffer_handle = shared_handle(&device, &shared);
    let fence_handle = shared_handle(&device, &fence);

    let mut peer = user_op_peer();
    assert_eq!(peer.device_luid(), Some(luid_bytes), "the peer runs on that adapter");
    // Imported before any D3D12 work on the buffer is queued.
    let buffer = peer
        .import_external_buffer(ExternalBufferDesc {
            handle: ExternalMemoryHandle::D3D12Resource(buffer_handle.as_handle()),
            size: allocation.size_in_bytes,
            dedicated: true,
            offset: 0,
            len: LEN as u64,
            lane: None,
        })
        .expect("import the shared D3D12 buffer");
    let semaphore = peer
        .import_external_semaphore(ExternalSemaphoreHandle::D3D12Fence(fence_handle.as_handle()))
        .expect("import the shared D3D12 fence");
    drop(buffer_handle);
    drop(fence_handle);

    let landed =
        fill_signal_and_read_back(&device, &mut peer, &buffer, &semaphore, &shared, 0, &fence, &done);
    assert!(landed == fill_expected(LEN, SEED), "the bytes D3D12 copied out are the peer's fill");

    drop(semaphore);
    peer.unpin(buffer).expect("release the import");
    drop((done, fence, shared, device, adapter, factory));
}

/// A buffer placed partway into a heap that is shared, rather than a
/// resource of its own: the peer imports the heap and maps the buffer's
/// range of it, and writes land in the placed buffer.
#[test]
fn a_buffer_placed_in_a_shared_heap_is_reached_through_the_heap() {
    const OFFSET: u64 = 128 * 1024;
    let _device = common::device();
    let (factory, adapter, device, _luid) = d3d12_on_the_peers_adapter();
    let heap_desc = HeapDesc {
        size_in_bytes: OFFSET + LEN as u64,
        properties: heap(D3D12_HEAP_TYPE_DEFAULT),
        alignment: 0,
        flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap_object = core::ptr::null_mut();
    let mut placed = core::ptr::null_mut();
    let desc = buffer_desc(LEN as u64);
    // SAFETY: ID3D12Device::CreateHeap (slot 28) and CreatePlacedResource
    // (slot 29), the buffer inside the heap's range.
    unsafe {
        let create_heap: CreateObject = device.slot(28);
        hr(
            create_heap(device.0, (&raw const heap_desc).cast(), &IID_ID3D12_HEAP, &mut heap_object),
            "CreateHeap",
        );
        let create_placed: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = device.slot(29);
        hr(
            create_placed(
                device.0,
                heap_object,
                OFFSET,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                core::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut placed,
            ),
            "CreatePlacedResource",
        );
    }
    let heap_object = Com(heap_object);
    let placed = Com(placed);
    let (fence, done) = fences(&device);
    let heap_handle = shared_handle(&device, &heap_object);
    let fence_handle = shared_handle(&device, &fence);

    let mut peer = user_op_peer();
    let buffer = peer
        .import_external_buffer(ExternalBufferDesc {
            handle: ExternalMemoryHandle::D3D12Heap(heap_handle.as_handle()),
            size: heap_desc.size_in_bytes,
            dedicated: false,
            offset: OFFSET,
            len: LEN as u64,
            lane: None,
        })
        .expect("import the shared D3D12 heap");
    let semaphore = peer
        .import_external_semaphore(ExternalSemaphoreHandle::D3D12Fence(fence_handle.as_handle()))
        .expect("import the shared D3D12 fence");
    drop(heap_handle);
    drop(fence_handle);

    let landed =
        fill_signal_and_read_back(&device, &mut peer, &buffer, &semaphore, &placed, 0, &fence, &done);
    assert!(
        landed == fill_expected(LEN, SEED),
        "the bytes in the placed buffer are the peer's fill through the heap"
    );

    drop(semaphore);
    peer.unpin(buffer).expect("release the import");
    drop((done, fence, placed, heap_object, device, adapter, factory));
}
