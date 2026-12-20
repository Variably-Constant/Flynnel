//! The device-resident block pool: VRAM the scheduler OWNS by index.
//!
//! The CPU never dereferences this memory - it addresses blocks by
//! index exactly like the host-side region addresses slots, and the
//! GPU touches the bytes through the resident opcodes. That index
//! discipline is the whole residency story: many small tasks can
//! re-read the same device-resident block while each task moves only
//! an 8-byte param header across the bus.
//!
//! Placement stays a scheduler decision, so the free list and block
//! states live CPU-side only; nothing here is shared memory.

use std::sync::Arc;

use cudarc::driver::sys as cu;
use cudarc::driver::{CudaContext, CudaStream};

use super::GpuPeerError;

/// `CU_MEM_ALLOCATION_COMP_GENERIC`: an allocation's compression type
/// (cuda.h value).
const COMP_GENERIC: u8 = 0x1;

/// Largest pool allocated compressible unless asked. A larger
/// compressible pool reads random contents up to 6.5 percent slower.
pub const COMPRESSIBLE_POOL_MAX_BYTES: usize = 256 << 20;

/// A pool of fixed-size VRAM blocks addressed by index.
pub struct VramPool {
    base: u64,
    block_bytes: u32,
    blocks: u32,
    free: Vec<u32>,
    ctx: Arc<CudaContext>,
    allocation: Allocation,
}

/// How the pool's memory was allocated, which decides how it is freed.
enum Allocation {
    /// `cuMemAlloc`, freed by `cuMemFree`.
    Plain,
    /// Generic compressible memory mapped at `base`, `size` bytes.
    Compressible {
        handle: cu::CUmemGenericAllocationHandle,
        size: usize,
    },
}

impl VramPool {
    /// Allocate `blocks x block_bytes` of device memory (zeroed), as
    /// generic compressible memory where the device supports it and the
    /// pool is at most [`COMPRESSIBLE_POOL_MAX_BYTES`] or `compress_large`.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        block_bytes: u32,
        blocks: u32,
        compress_large: bool,
    ) -> Result<Self, GpuPeerError> {
        let total = block_bytes as usize * blocks as usize;
        let wanted = total <= COMPRESSIBLE_POOL_MAX_BYTES || compress_large;
        if let Some((base, handle, size)) = wanted.then(|| compressible(ctx, stream, total)).flatten() {
            return Ok(Self {
                base,
                block_bytes,
                blocks,
                free: (0..blocks).rev().collect(),
                ctx: Arc::clone(ctx),
                allocation: Allocation::Compressible { handle, size },
            });
        }
        let slice = stream
            .alloc_zeros::<u8>(total)
            .map_err(|e| GpuPeerError::Driver(format!("vram pool alloc: {e:?}")))?;
        // Leak for a stable raw device address; freed in Drop while
        // the context is still alive (field order in GpuPeer).
        let base = slice.leak();
        Ok(Self {
            base,
            block_bytes,
            blocks,
            free: (0..blocks).rev().collect(),
            ctx: Arc::clone(ctx),
            allocation: Allocation::Plain,
        })
    }

    /// Whether the pool is generic compressible memory.
    pub fn compressed(&self) -> bool {
        matches!(self.allocation, Allocation::Compressible { .. })
    }

    /// Raw device base address (kernel argument).
    #[inline]
    pub fn base(&self) -> u64 {
        self.base
    }
    /// Block size in bytes.
    #[inline]
    pub fn block_bytes(&self) -> u32 {
        self.block_bytes
    }
    /// Total block count.
    #[inline]
    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    /// Raw device address of block `idx` - the base a full-grid
    /// kernel targets when a resident op needs the whole device
    /// rather than one lane's block.
    #[inline]
    pub fn block_ptr(&self, idx: u32) -> u64 {
        debug_assert!(idx < self.blocks);
        self.base + idx as u64 * self.block_bytes as u64
    }
    /// Blocks currently available.
    #[inline]
    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }

    /// Claim a block index, or `None` when the pool is exhausted
    /// (the caller decides eviction policy; the pool never evicts
    /// silently).
    pub fn alloc(&mut self) -> Option<u32> {
        self.free.pop()
    }

    /// Claim `need` consecutive block indices and return the first,
    /// or `None` when no free run that long exists. Searches the
    /// free set in index order, so release order never decides
    /// whether a span is available; the lowest-indexed fitting run
    /// wins.
    pub fn alloc_span(&mut self, need: u32) -> Option<u32> {
        let first = span_start(&self.free, need)?;
        self.free.retain(|&b| b < first || b >= first + need);
        Some(first)
    }

    /// Return a block to the pool.
    pub fn release(&mut self, block: u32) {
        debug_assert!(block < self.blocks);
        debug_assert!(!self.free.contains(&block), "double release of block {block}");
        self.free.push(block);
    }
}

/// First index of the lowest run of `need` consecutive values in
/// `free` (any order), or `None`.
fn span_start(free: &[u32], need: u32) -> Option<u32> {
    if need == 0 || need as usize > free.len() {
        return None;
    }
    let mut sorted = free.to_vec();
    sorted.sort_unstable();
    let need_us = need as usize;
    let mut run_start = 0usize;
    for i in 1..=sorted.len() {
        let contiguous = i < sorted.len() && sorted[i] == sorted[i - 1] + 1;
        if !contiguous {
            if i - run_start >= need_us {
                return Some(sorted[run_start]);
            }
            run_start = i;
        }
    }
    None
}

impl Drop for VramPool {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            match self.allocation {
                // SAFETY: `base` came from a leaked device allocation
                // owned solely by this pool; freeing once at drop with
                // the context bound is the paired release. Teardown
                // failure is unactionable.
                Allocation::Plain => {
                    let _rc: cu::CUresult = unsafe { cu::cuMemFree_v2(self.base) };
                }
                // SAFETY: `base..base + size` is the reservation this
                // pool mapped `handle` into; unmap, free the range and
                // release the handle once, in that order.
                Allocation::Compressible { handle, size } => unsafe {
                    let _unmap: cu::CUresult = cu::cuMemUnmap(self.base, size);
                    let _free: cu::CUresult = cu::cuMemAddressFree(self.base, size);
                    let _release: cu::CUresult = cu::cuMemRelease(handle);
                },
            }
        }
    }
}

/// `total` bytes of zeroed generic compressible memory on `ctx`'s device,
/// mapped read-write: `(base, handle, size)`, `size` rounded up to the
/// allocation granularity. `None`, with a notice when the device offers
/// compression, when any step fails or the driver grants no compression.
fn compressible(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    total: usize,
) -> Option<(u64, cu::CUmemGenericAllocationHandle, usize)> {
    let ordinal = ctx.ordinal() as i32;
    let mut device: cu::CUdevice = 0;
    let mut supported = 0i32;
    // SAFETY: out-pointers to locals; the context is current on this
    // thread from the peer's init.
    let found = unsafe {
        cu::cuDeviceGet(&mut device, ordinal) == cu::CUresult::CUDA_SUCCESS
            && cu::cuDeviceGetAttribute(
                &mut supported,
                cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
                device,
            ) == cu::CUresult::CUDA_SUCCESS
    };
    if !found || supported != 1 {
        return None;
    }
    let refuse = |step: &str, rc: cu::CUresult| {
        notice!("flynnel gpu peer: compressible pool memory {step} failed ({rc:?}); using plain memory");
    };
    // SAFETY: a zeroed CUmemAllocationProp is the documented default;
    // the fields set below are the ones a compressible device
    // allocation needs.
    let mut prop: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = ordinal;
    prop.allocFlags.compressionType = COMP_GENERIC;
    let mut granularity = 0usize;
    // SAFETY: `prop` and the out-pointer are locals.
    let rc = unsafe {
        cu::cuMemGetAllocationGranularity(
            &mut granularity,
            &prop,
            cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        )
    };
    if rc != cu::CUresult::CUDA_SUCCESS || granularity == 0 {
        refuse("granularity", rc);
        return None;
    }
    let size = total.div_ceil(granularity) * granularity;
    let mut handle: cu::CUmemGenericAllocationHandle = 0;
    // SAFETY: as above.
    let rc = unsafe { cu::cuMemCreate(&mut handle, size, &prop, 0) };
    if rc != cu::CUresult::CUDA_SUCCESS {
        refuse("create", rc);
        return None;
    }
    // SAFETY: `handle` is live; every exit below releases it once.
    let release = |handle| unsafe {
        let _release: cu::CUresult = cu::cuMemRelease(handle);
    };
    // SAFETY: a zeroed prop is filled by the query.
    let mut granted: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    // SAFETY: `handle` is live and `granted` a local.
    let rc = unsafe { cu::cuMemGetAllocationPropertiesFromHandle(&mut granted, handle) };
    if rc != cu::CUresult::CUDA_SUCCESS {
        refuse("property query", rc);
        release(handle);
        return None;
    }
    if granted.allocFlags.compressionType != COMP_GENERIC {
        notice!("flynnel gpu peer: the driver granted no compression for the pool; using plain memory");
        release(handle);
        return None;
    }
    let mut base: cu::CUdeviceptr = 0;
    // SAFETY: out-pointer to a local; any alignment, no fixed address.
    let rc = unsafe { cu::cuMemAddressReserve(&mut base, size, 0, 0, 0) };
    if rc != cu::CUresult::CUDA_SUCCESS {
        refuse("address reservation", rc);
        release(handle);
        return None;
    }
    let unreserve = |base| unsafe {
        let _free: cu::CUresult = cu::cuMemAddressFree(base, size);
    };
    // SAFETY: `base..base + size` was just reserved and `handle` holds
    // `size` bytes.
    let rc = unsafe { cu::cuMemMap(base, size, 0, handle, 0) };
    if rc != cu::CUresult::CUDA_SUCCESS {
        refuse("map", rc);
        unreserve(base);
        release(handle);
        return None;
    }
    let access = cu::CUmemAccessDesc {
        location: prop.location,
        flags: cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    // SAFETY: the range is mapped; `access` names this device.
    let rc = unsafe { cu::cuMemSetAccess(base, size, &access, 1) };
    let zeroed = rc == cu::CUresult::CUDA_SUCCESS
        // SAFETY: the range is mapped read-write on this device.
        && unsafe { cu::cuMemsetD8Async(base, 0, size, stream.cu_stream()) }
            == cu::CUresult::CUDA_SUCCESS
        && stream.synchronize().is_ok();
    if !zeroed {
        refuse("access or zeroing", rc);
        // SAFETY: mapped above; unmapped once before the range is freed.
        let _unmap: cu::CUresult = unsafe { cu::cuMemUnmap(base, size) };
        unreserve(base);
        release(handle);
        return None;
    }
    Some((base, handle, size))
}

#[cfg(test)]
mod tests {
    // Pool bookkeeping is pure CPU logic; exercised without a device
    // through the index math only (constructor needs a GPU, so the
    // free-list discipline is tested via the same Vec operations the
    // pool performs).
    #[test]
    fn free_list_indexing_is_lifo_and_complete() {
        let blocks = 8u32;
        let mut free: Vec<u32> = (0..blocks).rev().collect();
        assert_eq!(free.pop(), Some(0));
        assert_eq!(free.pop(), Some(1));
        free.push(0);
        assert_eq!(free.pop(), Some(0));
        // Drain fully: every index appears exactly once.
        let mut seen: Vec<u32> = std::mem::take(&mut free);
        seen.sort_unstable();
        assert_eq!(seen, (2..blocks).collect::<Vec<_>>());
    }

    #[test]
    fn span_start_ignores_free_list_order() {
        // Released out of order: a LIFO pop sequence could never
        // produce 4..8 consecutively, but the run exists.
        let free = vec![9u32, 4, 6, 5, 7, 2, 0];
        assert_eq!(super::span_start(&free, 4), Some(4));
        assert_eq!(super::span_start(&free, 1), Some(0));
        assert_eq!(super::span_start(&free, 2), Some(4));
        assert_eq!(super::span_start(&free, 5), None);
        assert_eq!(super::span_start(&free, 0), None);
        assert_eq!(super::span_start(&[], 1), None);
    }
}
