//! The program's memory on macOS. The system's allocator keeps a save's freed band and row
//! buffers for reuse, which raises its peak by a fifth to a half; opening reuses them well and
//! keeps the allocator's way. A save takes blocks of [`MAPPED`] bytes or more straight from the
//! system and hands them back as soon as they are freed.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

const MAPPED: usize = 64 << 10;

/// Whether this run maps its large blocks; set once, before any is taken.
static MAP: AtomicBool = AtomicBool::new(false);

/// Maps large blocks for the rest of the run when the command is a save.
pub fn choose() {
    let save = std::env::args_os().nth(1).is_some_and(|c| c == "encode");
    // The allocator's space-saving mode gives freed blocks back itself.
    let spare = std::env::var_os("MallocSpaceEfficient").is_some();
    MAP.store(save && !spare, Ordering::Relaxed);
}

unsafe extern "C" {
    fn mmap(at: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(at: *mut c_void, len: usize) -> i32;
}

const PROT_READ_WRITE: i32 = 3;
const MAP_PRIVATE_ANON: i32 = 0x1002;

fn mapped(l: &Layout) -> bool {
    l.size() >= MAPPED && l.align() <= 16 << 10 && MAP.load(Ordering::Relaxed)
}

/// See the module.
pub struct Memory;

// SAFETY: blocks are taken and given back the same way, by their size and a flag that does
// not change once a block is taken; mapped blocks are zeroed and page-aligned.
unsafe impl GlobalAlloc for Memory {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if !mapped(&l) {
            // SAFETY: as the caller promised.
            return unsafe { System.alloc(l) };
        }
        // SAFETY: an anonymous private mapping of the block's size.
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                l.size(),
                PROT_READ_WRITE,
                MAP_PRIVATE_ANON,
                -1,
                0,
            )
        };
        match p as isize {
            -1 => std::ptr::null_mut(),
            _ => p.cast(),
        }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        match mapped(&l) {
            // SAFETY: as the caller promised; fresh mappings read as zero.
            true => unsafe { self.alloc(l) },
            // SAFETY: as the caller promised.
            false => unsafe { System.alloc_zeroed(l) },
        }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        // SAFETY: the caller promised `n` is a valid size for the alignment.
        let to = unsafe { Layout::from_size_align_unchecked(n, l.align()) };
        if !mapped(&l) && !mapped(&to) {
            // SAFETY: as the caller promised.
            return unsafe { System.realloc(p, l, n) };
        }
        // SAFETY: as the caller promised; the new block holds the smaller of the two sizes.
        unsafe {
            let q = self.alloc(to);
            if !q.is_null() {
                std::ptr::copy_nonoverlapping(p, q, l.size().min(n));
                self.dealloc(p, l);
            }
            q
        }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        match mapped(&l) {
            // SAFETY: the block was mapped with this size.
            true => unsafe {
                munmap(p.cast(), l.size());
            },
            // SAFETY: as the caller promised.
            false => unsafe { System.dealloc(p, l) },
        }
    }
}
