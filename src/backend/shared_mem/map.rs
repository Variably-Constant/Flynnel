//! Where the deques and the latch arena map their files.

#[cfg(not(miri))]
use std::{fs::File, io};

#[cfg(miri)]
pub(super) use in_memory::MmapMut;
#[cfg(not(miri))]
pub(super) use memmap2::MmapMut;

/// Maps the first `len` bytes of `file` for reads and writes.
///
/// # Safety
///
/// The file keeps its length as long as it is mapped, and everything that
/// maps it uses the bytes only as the protocol of the deque or the arena in
/// it allows.
#[cfg(not(miri))]
pub(super) unsafe fn map_file(file: &File, len: usize) -> io::Result<MmapMut> {
    // SAFETY: the caller's promise.
    unsafe { memmap2::MmapOptions::new().len(len).map_mut(file) }
}

#[cfg(miri)]
pub(super) use in_memory::map_file;

/// Mapped files for Miri, which has no file mappings. The bytes are ordinary
/// memory that is never freed, and the file holds its address, so every
/// handle of one file in this process shares the bytes.
#[cfg(miri)]
mod in_memory {
    use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
    use std::fs::File;
    use std::io::{self, Read, Seek, SeekFrom, Write};

    /// The first 8 bytes of a file that holds an address.
    const MARK: [u8; 8] = *b"in heap:";

    pub(in crate::backend::shared_mem) struct MmapMut(*mut u8);

    // SAFETY: the memory is never freed, and the type has only its address.
    unsafe impl Send for MmapMut {}
    // SAFETY: as for `Send`.
    unsafe impl Sync for MmapMut {}

    impl MmapMut {
        pub(in crate::backend::shared_mem) fn as_ptr(&self) -> *const u8 {
            self.0
        }

        pub(in crate::backend::shared_mem) fn as_mut_ptr(&mut self) -> *mut u8 {
            self.0
        }

        pub(in crate::backend::shared_mem) fn flush(&self) -> io::Result<()> {
            Ok(())
        }
    }

    pub(in crate::backend::shared_mem) unsafe fn map_file(
        mut file: &File,
        len: usize,
    ) -> io::Result<MmapMut> {
        let mut bytes = Vec::with_capacity(len);
        file.seek(SeekFrom::Start(0))?;
        file.read_to_end(&mut bytes)?;
        assert!(len >= 16 && bytes.len() >= len, "the file has the bytes to map");
        if bytes[..8] == MARK {
            let mut address = [0; 8];
            address.copy_from_slice(&bytes[8..16]);
            let address = u64::from_le_bytes(address) as usize;
            return Ok(MmapMut(std::ptr::with_exposed_provenance_mut(address)));
        }
        let layout = Layout::from_size_align(len, 4096).expect("a page-aligned size");
        // SAFETY: the size is not zero.
        let start = unsafe { alloc_zeroed(layout) };
        if start.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: both have at least `len` bytes, and the memory is new.
        unsafe { start.copy_from_nonoverlapping(bytes.as_ptr(), len) };
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&MARK)?;
        file.write_all(&(start.expose_provenance() as u64).to_le_bytes())?;
        Ok(MmapMut(start))
    }
}
