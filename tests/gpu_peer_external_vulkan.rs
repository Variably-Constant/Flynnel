//! Vulkan as the exporter of a buffer and a timeline semaphore a GPU peer
//! imports, both as opaque Win32 handles. The Vulkan device is the one
//! whose `deviceUUID` names the peer's device; the memory is host-visible,
//! so what the peer wrote is read through Vulkan's own mapping once Vulkan
//! has seen the peer's signal on the semaphore.
//!
//! A binary of its own, so the test starts in a process that has done no
//! other GPU work. The Vulkan loader is opened at run time, as no import
//! library is assumed.
//!
//! Requires a CUDA device on Windows with a Vulkan driver, and NVRTC.
#![cfg(all(feature = "gpu-peer", windows))]

use std::ffi::{CStr, c_char};
use std::os::windows::io::{AsHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::time::Duration;

use core::ffi::c_void;

use flynnel::gpu_peer::{
    ExternalBufferDesc, ExternalMemoryHandle, ExternalSemaphoreHandle, GpuPeer, GpuPeerConfig,
    STATUS_DONE, device_for_uuid, layout,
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

// Structure types, flag bits and enum values as the Vulkan registry
// defines them (vk.xml, as generated into ash).
const ST_APPLICATION_INFO: i32 = 0;
const ST_INSTANCE_CREATE_INFO: i32 = 1;
const ST_DEVICE_QUEUE_CREATE_INFO: i32 = 2;
const ST_DEVICE_CREATE_INFO: i32 = 3;
const ST_MEMORY_ALLOCATE_INFO: i32 = 5;
const ST_SEMAPHORE_CREATE_INFO: i32 = 9;
const ST_PHYSICAL_DEVICE_PROPERTIES_2: i32 = 1_000_059_001;
const ST_PHYSICAL_DEVICE_ID_PROPERTIES: i32 = 1_000_071_004;
const ST_EXPORT_MEMORY_ALLOCATE_INFO: i32 = 1_000_072_002;
const ST_MEMORY_GET_WIN32_HANDLE_INFO_KHR: i32 = 1_000_073_003;
const ST_EXPORT_SEMAPHORE_CREATE_INFO: i32 = 1_000_077_000;
const ST_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR: i32 = 1_000_078_003;
const ST_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: i32 = 1_000_207_000;
const ST_SEMAPHORE_TYPE_CREATE_INFO: i32 = 1_000_207_002;
const ST_SEMAPHORE_WAIT_INFO: i32 = 1_000_207_004;

const EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32: u32 = 0b10;
const EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32: u32 = 0b10;
const SEMAPHORE_TYPE_TIMELINE: i32 = 1;
const MEMORY_PROPERTY_DEVICE_LOCAL: u32 = 0b1;
const MEMORY_PROPERTY_HOST_VISIBLE: u32 = 0b10;
const MEMORY_PROPERTY_HOST_COHERENT: u32 = 0b100;
const VK_SUCCESS: i32 = 0;
/// VK_MAKE_API_VERSION(0, 1, 2, 0).
const API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);

type Handle = *mut c_void;
type VoidFunction = Option<unsafe extern "system" fn()>;

#[repr(C)]
struct ApplicationInfo {
    s_type: i32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct InstanceCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const ApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct PhysicalDeviceIdProperties {
    s_type: i32,
    p_next: *mut c_void,
    device_uuid: [u8; 16],
    driver_uuid: [u8; 16],
    device_luid: [u8; 8],
    device_node_mask: u32,
    device_luid_valid: u32,
}

/// VkPhysicalDeviceProperties2 with room past the 824 bytes the driver
/// writes for VkPhysicalDeviceProperties.
#[repr(C)]
struct PhysicalDeviceProperties2 {
    s_type: i32,
    p_next: *mut c_void,
    properties: [u64; 128],
}

#[repr(C)]
struct MemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
struct MemoryHeap {
    size: u64,
    flags: u32,
}

#[repr(C)]
struct PhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [MemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [MemoryHeap; 16],
}

#[repr(C)]
struct DeviceQueueCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct PhysicalDeviceTimelineSemaphoreFeatures {
    s_type: i32,
    p_next: *mut c_void,
    timeline_semaphore: u32,
}

#[repr(C)]
struct DeviceCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const DeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct ExportMemoryAllocateInfo {
    s_type: i32,
    p_next: *const c_void,
    handle_types: u32,
}

#[repr(C)]
struct MemoryAllocateInfo {
    s_type: i32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
}

#[repr(C)]
struct MemoryGetWin32HandleInfo {
    s_type: i32,
    p_next: *const c_void,
    memory: u64,
    handle_type: u32,
}

#[repr(C)]
struct ExportSemaphoreCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    handle_types: u32,
}

#[repr(C)]
struct SemaphoreTypeCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    semaphore_type: i32,
    initial_value: u64,
}

#[repr(C)]
struct SemaphoreCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
struct SemaphoreGetWin32HandleInfo {
    s_type: i32,
    p_next: *const c_void,
    semaphore: u64,
    handle_type: u32,
}

#[repr(C)]
struct SemaphoreWaitInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
    semaphore_count: u32,
    p_semaphores: *const u64,
    p_values: *const u64,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> Handle;
    fn GetProcAddress(module: Handle, name: *const c_char) -> VoidFunction;
}

fn vk(result: i32, call: &str) {
    assert_eq!(result, VK_SUCCESS, "{call}: VkResult {result}");
}

/// The Vulkan loader's entry points this test calls, resolved by name.
struct Vulkan {
    get_instance_proc_addr: unsafe extern "system" fn(Handle, *const c_char) -> VoidFunction,
}

impl Vulkan {
    fn load() -> Self {
        let name: Vec<u16> = "vulkan-1.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; the loader stays loaded for the
        // life of the process.
        let module = unsafe { LoadLibraryW(name.as_ptr()) };
        assert!(!module.is_null(), "the Vulkan loader vulkan-1.dll is required for this test");
        // SAFETY: the loader exports vkGetInstanceProcAddr with this
        // signature.
        let entry = unsafe { GetProcAddress(module, c"vkGetInstanceProcAddr".as_ptr()) }
            .expect("vulkan-1.dll exports vkGetInstanceProcAddr");
        // SAFETY: the signature vulkan_core.h gives PFN_vkGetInstanceProcAddr.
        let get_instance_proc_addr = unsafe {
            core::mem::transmute::<
                unsafe extern "system" fn(),
                unsafe extern "system" fn(Handle, *const c_char) -> VoidFunction,
            >(entry)
        };
        Self { get_instance_proc_addr }
    }

    /// An instance-level function by name, as type `F`.
    ///
    /// # Safety
    /// `F` is the function's signature in vulkan_core.h.
    unsafe fn instance_fn<F: Copy>(&self, instance: Handle, name: &CStr) -> F {
        // SAFETY: the caller names the function's own signature.
        unsafe {
            let f = (self.get_instance_proc_addr)(instance, name.as_ptr())
                .unwrap_or_else(|| panic!("the Vulkan loader has no {name:?}"));
            core::mem::transmute_copy::<unsafe extern "system" fn(), F>(&f)
        }
    }
}

/// A device-level function by name, as type `F`.
///
/// # Safety
/// `F` is the function's signature in vulkan_core.h.
unsafe fn device_fn<F: Copy>(
    get_device_proc_addr: unsafe extern "system" fn(Handle, *const c_char) -> VoidFunction,
    device: Handle,
    name: &CStr,
) -> F {
    // SAFETY: the caller names the function's own signature.
    unsafe {
        let f = get_device_proc_addr(device, name.as_ptr())
            .unwrap_or_else(|| panic!("the Vulkan device has no {name:?}"));
        core::mem::transmute_copy::<unsafe extern "system" fn(), F>(&f)
    }
}

#[test]
fn a_vulkan_timeline_semaphore_sees_the_peers_signal_and_its_memory_the_peers_writes() {
    let _device = common::device();
    let uuid = flynnel::gpu_peer::device_uuid(0).expect("every CUDA device has a UUID");
    let loader = Vulkan::load();

    let app = ApplicationInfo {
        s_type: ST_APPLICATION_INFO,
        p_next: core::ptr::null(),
        p_application_name: c"flynnel gpu_peer_external_vulkan".as_ptr(),
        application_version: 0,
        p_engine_name: core::ptr::null(),
        engine_version: 0,
        api_version: API_VERSION_1_2,
    };
    let instance_info = InstanceCreateInfo {
        s_type: ST_INSTANCE_CREATE_INFO,
        p_next: core::ptr::null(),
        flags: 0,
        p_application_info: &app,
        enabled_layer_count: 0,
        pp_enabled_layer_names: core::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: core::ptr::null(),
    };
    let mut instance: Handle = core::ptr::null_mut();
    // SAFETY: global functions are resolved with a null instance; the
    // create info lives across the call.
    unsafe {
        let create: unsafe extern "system" fn(*const InstanceCreateInfo, *const c_void, *mut Handle) -> i32 =
            loader.instance_fn(core::ptr::null_mut(), c"vkCreateInstance");
        vk(create(&instance_info, core::ptr::null(), &mut instance), "vkCreateInstance");
    }

    // SAFETY: instance-level functions of a live instance, called with the
    // signatures vulkan_core.h gives them.
    let (physical, family_count) = unsafe {
        let enumerate: unsafe extern "system" fn(Handle, *mut u32, *mut Handle) -> i32 =
            loader.instance_fn(instance, c"vkEnumeratePhysicalDevices");
        let properties2: unsafe extern "system" fn(Handle, *mut PhysicalDeviceProperties2) =
            loader.instance_fn(instance, c"vkGetPhysicalDeviceProperties2");
        let families: unsafe extern "system" fn(Handle, *mut u32, *mut c_void) =
            loader.instance_fn(instance, c"vkGetPhysicalDeviceQueueFamilyProperties");
        let mut count = 0u32;
        vk(enumerate(instance, &mut count, core::ptr::null_mut()), "vkEnumeratePhysicalDevices");
        let mut devices = vec![core::ptr::null_mut(); count as usize];
        vk(enumerate(instance, &mut count, devices.as_mut_ptr()), "vkEnumeratePhysicalDevices");
        let mut found = None;
        for &device in &devices {
            let mut id = PhysicalDeviceIdProperties {
                s_type: ST_PHYSICAL_DEVICE_ID_PROPERTIES,
                p_next: core::ptr::null_mut(),
                device_uuid: [0; 16],
                driver_uuid: [0; 16],
                device_luid: [0; 8],
                device_node_mask: 0,
                device_luid_valid: 0,
            };
            let mut props = PhysicalDeviceProperties2 {
                s_type: ST_PHYSICAL_DEVICE_PROPERTIES_2,
                p_next: (&raw mut id).cast(),
                properties: [0; 128],
            };
            properties2(device, &mut props);
            if id.device_uuid == uuid {
                assert_eq!(
                    device_for_uuid(id.device_uuid),
                    Some(0),
                    "Vulkan's deviceUUID names the peer's device"
                );
                found = Some(device);
            }
        }
        let physical = found.expect("a Vulkan physical device whose deviceUUID is the CUDA device's");
        let mut family_count = 0u32;
        families(physical, &mut family_count, core::ptr::null_mut());
        (physical, family_count)
    };
    assert!(family_count >= 1);

    let priority = 1.0f32;
    let queue_info = DeviceQueueCreateInfo {
        s_type: ST_DEVICE_QUEUE_CREATE_INFO,
        p_next: core::ptr::null(),
        flags: 0,
        queue_family_index: 0,
        queue_count: 1,
        p_queue_priorities: &priority,
    };
    let mut timeline = PhysicalDeviceTimelineSemaphoreFeatures {
        s_type: ST_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        p_next: core::ptr::null_mut(),
        timeline_semaphore: 1,
    };
    let extensions = [c"VK_KHR_external_memory_win32".as_ptr(), c"VK_KHR_external_semaphore_win32".as_ptr()];
    let device_info = DeviceCreateInfo {
        s_type: ST_DEVICE_CREATE_INFO,
        p_next: (&raw mut timeline).cast_const().cast(),
        flags: 0,
        queue_create_info_count: 1,
        p_queue_create_infos: &queue_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: core::ptr::null(),
        enabled_extension_count: extensions.len() as u32,
        pp_enabled_extension_names: extensions.as_ptr(),
        p_enabled_features: core::ptr::null(),
    };
    let mut device: Handle = core::ptr::null_mut();
    // SAFETY: as above; every pointer in the create info lives across the
    // call.
    let get_device_proc_addr = unsafe {
        let create: unsafe extern "system" fn(Handle, *const DeviceCreateInfo, *const c_void, *mut Handle) -> i32 =
            loader.instance_fn(instance, c"vkCreateDevice");
        vk(create(physical, &device_info, core::ptr::null(), &mut device), "vkCreateDevice");
        loader.instance_fn::<unsafe extern "system" fn(Handle, *const c_char) -> VoidFunction>(
            instance,
            c"vkGetDeviceProcAddr",
        )
    };

    // A host-visible, coherent memory type, device-local where one is.
    let memory_type = {
        let mut props = PhysicalDeviceMemoryProperties {
            memory_type_count: 0,
            memory_types: core::array::from_fn(|_| MemoryType { property_flags: 0, heap_index: 0 }),
            memory_heap_count: 0,
            memory_heaps: core::array::from_fn(|_| MemoryHeap { size: 0, flags: 0 }),
        };
        // SAFETY: an instance-level function writing the structure.
        unsafe {
            let get: unsafe extern "system" fn(Handle, *mut PhysicalDeviceMemoryProperties) =
                loader.instance_fn(instance, c"vkGetPhysicalDeviceMemoryProperties");
            get(physical, &mut props);
        }
        let wanted = MEMORY_PROPERTY_HOST_VISIBLE | MEMORY_PROPERTY_HOST_COHERENT;
        let types = &props.memory_types[..props.memory_type_count as usize];
        let fits = |flags: u32| flags & wanted == wanted;
        types
            .iter()
            .position(|t| fits(t.property_flags) && t.property_flags & MEMORY_PROPERTY_DEVICE_LOCAL != 0)
            .or_else(|| types.iter().position(|t| fits(t.property_flags)))
            .expect("a host-visible, coherent memory type") as u32
    };

    let export_memory = ExportMemoryAllocateInfo {
        s_type: ST_EXPORT_MEMORY_ALLOCATE_INFO,
        p_next: core::ptr::null(),
        handle_types: EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
    };
    let allocate_info = MemoryAllocateInfo {
        s_type: ST_MEMORY_ALLOCATE_INFO,
        p_next: (&raw const export_memory).cast(),
        allocation_size: LEN as u64,
        memory_type_index: memory_type,
    };
    let export_semaphore = ExportSemaphoreCreateInfo {
        s_type: ST_EXPORT_SEMAPHORE_CREATE_INFO,
        p_next: core::ptr::null(),
        handle_types: EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32,
    };
    let semaphore_type = SemaphoreTypeCreateInfo {
        s_type: ST_SEMAPHORE_TYPE_CREATE_INFO,
        p_next: (&raw const export_semaphore).cast(),
        semaphore_type: SEMAPHORE_TYPE_TIMELINE,
        initial_value: 0,
    };
    let semaphore_info = SemaphoreCreateInfo {
        s_type: ST_SEMAPHORE_CREATE_INFO,
        p_next: (&raw const semaphore_type).cast(),
        flags: 0,
    };

    type Destroy = unsafe extern "system" fn(Handle, u64, *const c_void);
    // SAFETY: device-level functions of a live device, called with the
    // signatures vulkan_core.h gives them; every structure lives across
    // its call.
    let (memory, vk_semaphore, memory_handle, semaphore_handle, counter, wait, map, unmap, free, destroy_semaphore, destroy_device) = unsafe {
        let allocate: unsafe extern "system" fn(Handle, *const MemoryAllocateInfo, *const c_void, *mut u64) -> i32 =
            device_fn(get_device_proc_addr, device, c"vkAllocateMemory");
        let create_semaphore: unsafe extern "system" fn(Handle, *const SemaphoreCreateInfo, *const c_void, *mut u64) -> i32 =
            device_fn(get_device_proc_addr, device, c"vkCreateSemaphore");
        let memory_handle: unsafe extern "system" fn(Handle, *const MemoryGetWin32HandleInfo, *mut RawHandle) -> i32 =
            device_fn(get_device_proc_addr, device, c"vkGetMemoryWin32HandleKHR");
        let semaphore_handle: unsafe extern "system" fn(Handle, *const SemaphoreGetWin32HandleInfo, *mut RawHandle) -> i32 =
            device_fn(get_device_proc_addr, device, c"vkGetSemaphoreWin32HandleKHR");
        let mut memory = 0u64;
        vk(allocate(device, &allocate_info, core::ptr::null(), &mut memory), "vkAllocateMemory");
        let mut vk_semaphore = 0u64;
        vk(create_semaphore(device, &semaphore_info, core::ptr::null(), &mut vk_semaphore), "vkCreateSemaphore");
        let mut raw: RawHandle = core::ptr::null_mut();
        let info = MemoryGetWin32HandleInfo {
            s_type: ST_MEMORY_GET_WIN32_HANDLE_INFO_KHR,
            p_next: core::ptr::null(),
            memory,
            handle_type: EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
        };
        vk(memory_handle(device, &info, &mut raw), "vkGetMemoryWin32HandleKHR");
        let memory_owned = OwnedHandle::from_raw_handle(raw);
        let mut raw: RawHandle = core::ptr::null_mut();
        let info = SemaphoreGetWin32HandleInfo {
            s_type: ST_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR,
            p_next: core::ptr::null(),
            semaphore: vk_semaphore,
            handle_type: EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32,
        };
        vk(semaphore_handle(device, &info, &mut raw), "vkGetSemaphoreWin32HandleKHR");
        let semaphore_owned = OwnedHandle::from_raw_handle(raw);
        (
            memory,
            vk_semaphore,
            memory_owned,
            semaphore_owned,
            device_fn::<unsafe extern "system" fn(Handle, u64, *mut u64) -> i32>(
                get_device_proc_addr,
                device,
                c"vkGetSemaphoreCounterValue",
            ),
            device_fn::<unsafe extern "system" fn(Handle, *const SemaphoreWaitInfo, u64) -> i32>(
                get_device_proc_addr,
                device,
                c"vkWaitSemaphores",
            ),
            device_fn::<unsafe extern "system" fn(Handle, u64, u64, u64, u32, *mut *mut c_void) -> i32>(
                get_device_proc_addr,
                device,
                c"vkMapMemory",
            ),
            device_fn::<unsafe extern "system" fn(Handle, u64)>(get_device_proc_addr, device, c"vkUnmapMemory"),
            device_fn::<Destroy>(get_device_proc_addr, device, c"vkFreeMemory"),
            device_fn::<Destroy>(get_device_proc_addr, device, c"vkDestroySemaphore"),
            device_fn::<unsafe extern "system" fn(Handle, *const c_void)>(
                get_device_proc_addr,
                device,
                c"vkDestroyDevice",
            ),
        )
    };

    let mut peer = GpuPeer::init(GpuPeerConfig {
        user_ops_cuda: Some(OPS.to_string()),
        ..GpuPeerConfig::default()
    })
    .expect("a CUDA device and NVRTC are required for this test");
    let buffer = peer
        .import_external_buffer(ExternalBufferDesc {
            handle: ExternalMemoryHandle::OpaqueWin32(memory_handle.as_handle()),
            size: LEN as u64,
            dedicated: false,
            offset: 0,
            len: LEN as u64,
            lane: None,
        })
        .expect("import the Vulkan memory");
    let semaphore = peer
        .import_external_semaphore(ExternalSemaphoreHandle::TimelineWin32(semaphore_handle.as_handle()))
        .expect("import the Vulkan timeline semaphore");
    drop(memory_handle);
    drop(semaphore_handle);

    let value_now = || {
        let mut value = 0u64;
        // SAFETY: a live device and semaphore, and an out word.
        vk(unsafe { counter(device, vk_semaphore, &mut value) }, "vkGetSemaphoreCounterValue");
        value
    };
    assert_eq!(value_now(), 0, "nothing has signalled the semaphore yet");

    let seed = 31;
    let t = peer.submit_user(OP_FILL, Some(&buffer), &seed_args(seed)).expect("submit the fill");
    assert_eq!(peer.wait(t, Duration::from_secs(10)).expect("the fill retires"), STATUS_DONE);
    peer.reap(t).expect("reap");
    peer.signal_external(&semaphore, 5).expect("signal the timeline semaphore");

    let values = [5u64];
    let wait_info = SemaphoreWaitInfo {
        s_type: ST_SEMAPHORE_WAIT_INFO,
        p_next: core::ptr::null(),
        flags: 0,
        semaphore_count: 1,
        p_semaphores: &vk_semaphore,
        p_values: values.as_ptr(),
    };
    // SAFETY: a live device; the wait info's pointers live across the call.
    let waited = unsafe { wait(device, &wait_info, Duration::from_secs(10).as_nanos() as u64) };
    assert_eq!(waited, VK_SUCCESS, "Vulkan saw the peer's signal of 5 (VkResult {waited})");
    assert_eq!(value_now(), 5);

    let mut mapped: *mut c_void = core::ptr::null_mut();
    // SAFETY: host-visible, coherent memory of LEN bytes, mapped whole,
    // copied out and unmapped.
    let landed = unsafe {
        vk(map(device, memory, 0, LEN as u64, 0, &mut mapped), "vkMapMemory");
        let bytes = std::slice::from_raw_parts(mapped as *const u8, LEN).to_vec();
        unmap(device, memory);
        bytes
    };
    assert!(landed == fill_expected(LEN, seed), "the bytes in Vulkan's memory are the peer's fill");

    drop(semaphore);
    peer.unpin(buffer).expect("release the import");
    drop(peer);
    // SAFETY: Vulkan objects this test created, destroyed once each after
    // every user of them is gone.
    unsafe {
        destroy_semaphore(device, vk_semaphore, core::ptr::null());
        free(device, memory, core::ptr::null());
        destroy_device(device, core::ptr::null());
        let destroy_instance: unsafe extern "system" fn(Handle, *const c_void) =
            loader.instance_fn(instance, c"vkDestroyInstance");
        destroy_instance(instance, core::ptr::null());
    }
}
