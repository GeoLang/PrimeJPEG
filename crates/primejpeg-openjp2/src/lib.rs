//! OpenJPEG 2.5 C API (`openjpeg.h`) on top of PrimeJPEG, for linking in place of libopenjp2.
//!
//! The library this crate builds has OpenJPEG's `opj_*` symbols and its file name
//! (`libopenjp2.so.7` on Linux), so a program linked against OpenJPEG loads it and runs on
//! PrimeJPEG without a rebuild. The functions and structs here are OpenJPEG's own, and
//! [its documentation](https://www.openjpeg.org/doxygen/openjpeg_8h.html) describes them.
//!
//! # Installing it
//!
//! From a clone of [the repository](https://github.com/alam00000/PrimeJPEG):
//!
//! ```sh
//! scripts/install-openjp2.sh /usr/local
//! ```
//!
//! This builds the library and installs it under the prefix, laid out as OpenJPEG lays itself
//! out, with `libopenjp2.pc` and `OpenJPEGConfig.cmake` beside it, so programs that find
//! OpenJPEG through `pkg-config` or CMake find it the same way. `DESTDIR` is honoured, for
//! packaging.
//!
//! To go back to OpenJPEG, reinstall OpenJPEG's package.

#![allow(clippy::missing_safety_doc)]

mod decode;
mod encode;
mod info;
mod stream;
mod types;

use std::ffi::{CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

pub use decode::*;
pub use encode::*;
pub use info::*;
pub use stream::*;
pub use types::*;

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn calloc(count: usize, size: usize) -> *mut c_void;
    fn free(p: *mut c_void);
    #[cfg(target_os = "linux")]
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
}

pub(crate) fn alloc<T>(n: usize) -> *mut T {
    // SAFETY: the C allocator, whose result may be null.
    unsafe { calloc(n.max(1), size_of::<T>()).cast() }
}

#[cfg(target_os = "linux")]
pub(crate) const HUGE_PAGE: usize = 2 << 20;

/// Allocates `n` uninitialized `T` elements via `malloc` so decoding writes the full buffer
/// directly without an upfront zero-fill pass; requests transparent huge pages on Linux.
pub(crate) fn alloc_uninit<T>(n: usize) -> *mut T {
    let bytes = n.max(1).saturating_mul(size_of::<T>());
    // SAFETY: the C allocator, whose result may be null.
    let p = unsafe { malloc(bytes) };
    #[cfg(target_os = "linux")]
    if !p.is_null() && bytes >= HUGE_PAGE {
        const MADV_HUGEPAGE: c_int = 14;
        // `madvise` fails on an address inside a page, and `malloc` returns one for large buffers.
        let skipped = p.align_offset(HUGE_PAGE);
        // SAFETY: `p` has `bytes` bytes from `malloc`, and `skipped` is below `HUGE_PAGE`.
        unsafe { madvise(p.byte_add(skipped), bytes - skipped, MADV_HUGEPAGE) };
    }
    p.cast()
}

pub(crate) unsafe fn release<T>(p: *mut T) {
    // SAFETY: the caller's contract: `p` is null or from this allocator and not used again.
    unsafe { free(p.cast()) }
}

pub(crate) fn c_bytes(data: &[u8]) -> *mut u8 {
    // SAFETY: the C allocator, whose result is checked below.
    let p: *mut u8 = unsafe { malloc(data.len().max(1)).cast() };
    if !p.is_null() {
        // SAFETY: `p` was just allocated for at least as many bytes as are copied.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
    }
    p
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Handler(MsgFn, *mut c_void);

#[derive(Debug)]
pub struct Codec {
    pub(crate) compress: bool,
    pub(crate) format: i32,
    pub(crate) handlers: [Handler; 3],
    pub(crate) threads: Option<usize>,
    pub(crate) dec: Decoder,
    pub(crate) enc: Encoder,
}

impl Codec {
    pub(crate) fn say(&self, level: usize, msg: &str) {
        let Handler(f, user) = self.handlers[level];
        if let Some(f) = f {
            let text = CString::new(format!("{}\n", msg.replace('\0', " "))).unwrap_or_default();
            // SAFETY: the handler and its pointer were registered together; the text ends in a NUL
            // and lives through the call.
            unsafe { f(text.as_ptr(), user) };
        }
    }

    pub(crate) fn error(&self, msg: &str) -> c_int {
        self.say(2, msg);
        0
    }
}

pub(crate) fn guard(codec: &mut Codec, f: impl FnOnce(&mut Codec) -> Result<(), String>) -> c_int {
    let out = catch_unwind(AssertUnwindSafe(|| f(&mut *codec)));
    match out {
        Ok(Ok(())) => 1,
        Ok(Err(e)) => codec.error(&e),
        Err(_) => codec.error("internal error"),
    }
}

pub(crate) unsafe fn codec<'a>(p: *mut c_void) -> Option<&'a mut Codec> {
    // SAFETY: the caller's contract: `p` is null or a codec this library made, in no other use.
    unsafe { p.cast::<Codec>().as_mut() }
}

fn threads_from_env() -> Option<usize> {
    let v = std::env::var("OPJ_NUM_THREADS").ok()?;
    if v.eq_ignore_ascii_case("ALL_CPUS") {
        return std::thread::available_parallelism().ok().map(|n| n.get());
    }
    v.trim().parse().ok()
}

fn new_codec(compress: bool, format: i32) -> *mut c_void {
    if !matches!(format, CODEC_J2K | CODEC_JP2 | CODEC_JPT) || compress && format == CODEC_JPT {
        return ptr::null_mut();
    }
    let none = Handler(None, ptr::null_mut());
    Box::into_raw(Box::new(Codec {
        compress,
        format,
        handlers: [none; 3],
        threads: threads_from_env(),
        dec: Decoder::default(),
        enc: Encoder::default(),
    }))
    .cast()
}

#[unsafe(no_mangle)]
pub extern "C" fn opj_version() -> *const c_char {
    c"2.5.4".as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn opj_has_thread_support() -> c_int {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn opj_get_num_cpus() -> c_int {
    std::thread::available_parallelism().map_or(1, |n| n.get() as c_int)
}

#[unsafe(no_mangle)]
pub extern "C" fn opj_create_decompress(format: i32) -> *mut c_void {
    new_codec(false, format)
}

#[unsafe(no_mangle)]
pub extern "C" fn opj_create_compress(format: i32) -> *mut c_void {
    new_codec(true, format)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_destroy_codec(p: *mut c_void) {
    if !p.is_null() {
        // SAFETY: `p` came from `opj_create_*` and by the caller's word is destroyed once.
        drop(unsafe { Box::from_raw(p.cast::<Codec>()) });
    }
}

unsafe fn set_handler(p: *mut c_void, level: usize, f: MsgFn, user: *mut c_void) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    match unsafe { codec(p) } {
        Some(c) => {
            c.handlers[level] = Handler(f, user);
            1
        }
        None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_info_handler(
    p: *mut c_void,
    f: MsgFn,
    user: *mut c_void,
) -> c_int {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { set_handler(p, 0, f, user) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_warning_handler(
    p: *mut c_void,
    f: MsgFn,
    user: *mut c_void,
) -> c_int {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { set_handler(p, 1, f, user) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_error_handler(
    p: *mut c_void,
    f: MsgFn,
    user: *mut c_void,
) -> c_int {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { set_handler(p, 2, f, user) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_codec_set_threads(p: *mut c_void, n: c_int) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    match unsafe { codec(p) } {
        Some(c) if n >= 0 => {
            c.threads = Some(n as usize);
            1
        }
        _ => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_image_data_alloc(size: usize) -> *mut c_void {
    // SAFETY: the C allocator, whose result is the caller's to check.
    unsafe { malloc(size) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_image_data_free(p: *mut c_void) {
    // SAFETY: by the caller's word `p` is null or from `opj_image_data_alloc`.
    unsafe { free(p) }
}

unsafe fn image_new(n: u32, parms: *const ComptParm, cs: i32, data: bool) -> *mut Image {
    if parms.is_null() || n == 0 {
        return ptr::null_mut();
    }
    let image: *mut Image = alloc(1);
    let comps: *mut ImageComp = alloc(n as usize);
    if image.is_null() || comps.is_null() {
        // SAFETY: both are null or just allocated.
        unsafe {
            release(image);
            release(comps);
        }
        return ptr::null_mut();
    }
    // SAFETY: `parms` is not null, and the caller says it holds `n` entries.
    let parms = unsafe { std::slice::from_raw_parts(parms, n as usize) };
    // SAFETY: `image` was just allocated and checked not null.
    unsafe {
        (*image).numcomps = n;
        (*image).color_space = cs;
        (*image).comps = comps;
    }
    for (i, p) in parms.iter().enumerate() {
        // SAFETY: `i` is below the `n` components allocated above.
        let c = unsafe { &mut *comps.add(i) };
        *c = ImageComp {
            dx: p.dx,
            dy: p.dy,
            w: p.w,
            h: p.h,
            x0: p.x0,
            y0: p.y0,
            prec: p.prec,
            bpp: p.prec,
            sgnd: p.sgnd,
            resno_decoded: 0,
            factor: 0,
            data: ptr::null_mut(),
            alpha: 0,
        };
        if data {
            let len = p.w as usize * p.h as usize;
            c.data = alloc::<i32>(len);
            if c.data.is_null() {
                // SAFETY: the image's fields are set, and the components not reached yet are zeros.
                unsafe { opj_image_destroy(image) };
                return ptr::null_mut();
            }
        }
    }
    image
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_image_create(n: u32, parms: *const ComptParm, cs: i32) -> *mut Image {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { image_new(n, parms, cs, true) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_image_tile_create(
    n: u32,
    parms: *const ComptParm,
    cs: i32,
) -> *mut Image {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { image_new(n, parms, cs, false) }
}

pub(crate) unsafe fn free_comps(image: &mut Image) {
    if !image.comps.is_null() {
        for i in 0..image.numcomps as usize {
            // SAFETY: `i` is below `numcomps`; a component's samples are null or from the C
            // allocator.
            unsafe { free((*image.comps.add(i)).data.cast()) };
        }
        // SAFETY: `comps` is not null and from the C allocator.
        unsafe { free(image.comps.cast()) };
    }
    image.comps = ptr::null_mut();
    image.numcomps = 0;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_image_destroy(image: *mut Image) {
    // SAFETY: the caller gives an image or null.
    if let Some(im) = unsafe { image.as_mut() } {
        // SAFETY: the image and what it holds came from this library or `opj_image_create`, and by
        // the caller's word are destroyed once.
        unsafe {
            free_comps(im);
            free(im.icc_profile_buf.cast());
            free(image.cast());
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_MCT(
    params: *mut CParameters,
    matrix: *const f32,
    shift: *const i32,
    n: u32,
) -> c_int {
    // SAFETY: the caller gives its parameters or null.
    let Some(p) = (unsafe { params.as_mut() }) else {
        return 0;
    };
    if matrix.is_null() || shift.is_null() {
        return 0;
    }
    let n = n as usize;
    let floats = n * n;
    let data: *mut u8 = alloc(floats * 4 + n * 4);
    if data.is_null() {
        return 0;
    }
    // SAFETY: by the caller's word `matrix` holds `n` by `n` floats and `shift` `n` numbers; `data`
    // was allocated for both.
    unsafe {
        ptr::copy_nonoverlapping(matrix.cast::<u8>(), data, floats * 4);
        ptr::copy_nonoverlapping(shift.cast::<u8>(), data.add(floats * 4), n * 4);
        release(p.mct_data);
    }
    p.mct_data = data.cast();
    p.tcp_mct = 2;
    p.irreversible = 1;
    p.rsiz |= 0x8100;
    1
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn large_uninitialized_buffers_request_huge_pages() {
        if !std::path::Path::new("/sys/kernel/mm/transparent_hugepage").exists() {
            return;
        }
        let bytes = 8 << 20;
        let buffer: *mut u8 = alloc_uninit(bytes);
        assert!(!buffer.is_null());
        let middle = buffer as usize + bytes / 2;
        let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        // SAFETY: `buffer` came from `alloc_uninit` and is not used again.
        unsafe { release(buffer) };
        let mut inside = false;
        let flags = maps.lines().find_map(|line| {
            let range = line.split(' ').next()?.split_once('-');
            if let Some((start, end)) = range
                && let Ok(start) = usize::from_str_radix(start, 16)
                && let Ok(end) = usize::from_str_radix(end, 16)
            {
                inside = (start..end).contains(&middle);
            }
            line.strip_prefix("VmFlags:").filter(|_| inside)
        });
        let flags = flags.expect("the buffer is in a mapping");
        assert!(flags.split_whitespace().any(|flag| flag == "hg"), "{flags}");
    }
}
