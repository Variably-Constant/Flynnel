//! The resident pool is generic compressible memory exactly where the
//! device offers it, returns what was written to it, and keeps one block
//! for every holder of the same bytes pinned through the shared entry
//! points. Requires a CUDA device.
#![cfg(feature = "gpu-peer")]

use cudarc::driver::sys as cu;
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig};

mod common;

fn device_offers_compression(ordinal: i32) -> bool {
    let mut device: cu::CUdevice = 0;
    let mut supported = 0i32;
    // SAFETY: out-pointers to locals; the peer's init loaded the driver.
    unsafe {
        assert_eq!(cu::cuDeviceGet(&mut device, ordinal), cu::CUresult::CUDA_SUCCESS);
        assert_eq!(
            cu::cuDeviceGetAttribute(
                &mut supported,
                cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
                device,
            ),
            cu::CUresult::CUDA_SUCCESS
        );
    }
    supported == 1
}

#[test]
fn the_pool_is_compressible_where_the_device_offers_it_and_keeps_its_bytes() {
    let _device = common::device();
    let mut peer =
        GpuPeer::init(GpuPeerConfig::default()).expect("a CUDA device is required for this test");
    assert_eq!(peer.pool_compressed(), device_offers_compression(0));

    let data: Vec<u8> = (0..65_536u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
    let handle = peer.pin_bulk(&data).expect("pin into the pool");
    let mut back = vec![0u8; data.len()];
    peer.fetch_bulk(&handle, &mut back).expect("fetch from the pool");
    assert_eq!(back, data);
    peer.unpin(handle).expect("unpin");
    drop(peer);

    // A 512 MiB pool is plain unless compression is requested, and compressible when it is.
    let large = |compress_large_pool| GpuPeerConfig {
        vram_block_bytes: 1 << 20,
        vram_blocks: 512,
        compress_large_pool,
        ..GpuPeerConfig::default()
    };
    let plain = GpuPeer::init(large(false)).expect("a 512 MiB pool");
    assert!(!plain.pool_compressed(), "over the size bound and not requested");
    drop(plain);
    let asked = GpuPeer::init(large(true)).expect("a 512 MiB pool");
    assert_eq!(asked.pool_compressed(), device_offers_compression(0));
}

#[test]
fn a_shared_pin_of_the_same_bytes_holds_one_block_until_its_last_holder_unpins() {
    let _device = common::device();
    let mut peer =
        GpuPeer::init(GpuPeerConfig::default()).expect("a CUDA device is required for this test");
    let at_rest = peer.pool_stats().0;
    let a: Vec<u8> = (0..65_536u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
    let mut b = a.clone();
    b[0] ^= 1;

    let first = peer.pin_bulk_shared(&a).expect("pin a");
    let after_first = peer.pool_stats().0;
    let second = peer.pin_bulk_shared(&a).expect("pin a again");
    assert_eq!(second, first, "the same bytes come back as the same handle");
    assert_eq!(peer.pool_stats().0, after_first, "a second holder takes no block");
    let other = peer.pin_bulk_shared(&b).expect("pin b");
    assert_ne!(other, first, "bytes that differ by one bit get a block of their own");

    assert!(peer.write_resident_bulk(&first, &b).is_err(), "a write is refused while another holder reads");
    let held = peer.pool_stats().0;
    peer.unpin(second).expect("the second holder lets go");
    assert_eq!(peer.pool_stats().0, held, "the first holder keeps the block");
    let mut back = vec![0u8; a.len()];
    peer.fetch_bulk(&first, &mut back).expect("fetch a");
    assert_eq!(back, a, "the shared block holds the bytes pinned into it");

    peer.write_resident_bulk(&first, &b).expect("a sole holder's write lands");
    let fresh = peer.pin_bulk_shared(&a).expect("pin a after the write");
    assert_ne!(fresh, first, "a written block no longer matches the bytes it held");

    let small = [7u8; 64];
    let slot = peer.pin_shared(&small).expect("pin small on the slot path");
    assert_eq!(peer.pin_shared(&small).expect("pin small again"), slot);
    let bulk = peer.pin_bulk_shared(&small).expect("pin small on the bulk path");
    assert_ne!(bulk, slot, "a slot pin and a bulk pin of one buffer are two pins");

    for handle in [slot, slot, bulk, fresh, first, other] {
        peer.unpin(handle).expect("unpin");
    }
    assert_eq!(peer.pool_stats().0, at_rest, "every block is back once every holder has let go");
}
