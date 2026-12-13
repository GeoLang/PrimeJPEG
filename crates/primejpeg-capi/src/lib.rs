//! The C API. A document is opened from memory, a path or a stream and decoded whole, by area or
//! row by row into the caller's memory; images are encoded from the caller's samples. Every call
//! returns a status and leaves its message for `pj_last_error`; nothing unwinds into C.
//!
//! This crate is for C and C++ programs and the bindings built on them; Rust programs use the
//! `primejpeg` crate.
//!
//! # Getting the library
//!
//! Each [release](https://github.com/alam00000/PrimeJPEG/releases) has the shared and static
//! library and `primejpeg.h` for Linux, macOS and Windows. To build it from a clone of the
//! repository:
//!
//! ```sh
//! cargo build --release -p primejpeg-capi
//! ```
//!
//! That leaves `libprimejpeg_capi` in `target/release`; the header is
//! `crates/primejpeg-capi/include/primejpeg.h`, and `examples/decode.c` beside it is a whole
//! decoder.
//!
//! # Decoding
//!
//! ```c
//! #include "primejpeg.h"
//!
//! pj_document *doc = NULL;
//! if (pj_open_path("picture.jp2", &doc) != PJ_OK) {
//!     fprintf(stderr, "%s\n", pj_last_error());
//!     return 1;
//! }
//!
//! pj_decode_options opts;
//! pj_decode_options_default(&opts);
//!
//! pj_image image;
//! size_t size = 0;
//! pj_decode_size(doc, &opts, &image, &size);
//! uint8_t *pixels = malloc(size);
//! pj_decode(doc, &opts, pixels, size, &image);
//! pj_close(doc);
//! ```
//!
//! [`pj_open_memory`] and [`pj_open_stream`] open from a buffer and from callbacks.
//! [`PjDecodeOptions`] picks a resolution, an area, components and the sample layout, and
//! [`pj_decode_rows`] hands over a picture too large to hold a band of rows at a time.
//!
//! # Encoding
//!
//! ```c
//! pj_encode_options opts;
//! pj_encode_options_default(&opts);
//! opts.lossless = true;
//!
//! uint8_t *out = NULL;
//! size_t out_len = 0;
//! /* 8-bit RGB, interleaved */
//! pj_encode(samples, samples_len, width, height, 3, 8, 8, false, true, &opts, &out, &out_len);
//! /* ... write out ... */
//! pj_buffer_free(out, out_len);
//! ```

#![warn(missing_docs)]
#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{ptr, slice};

use primejpeg::api::{self, EncodeSettings, Output, Region, View};
use primejpeg::codestream::Progression;
use primejpeg::io::Source;
use primejpeg::{Document, Error, Threads, with_threads};

/// The call succeeded.
pub const PJ_OK: i32 = 0;
/// A null pointer or a value out of range.
pub const PJ_ERR_ARGUMENT: i32 = 1;
/// A file could not be read, or a stream callback failed.
pub const PJ_ERR_IO: i32 = 2;
/// The data is damaged or is not JPEG 2000.
pub const PJ_ERR_FORMAT: i32 = 3;
/// The file or the request needs something that is not supported.
pub const PJ_ERR_UNSUPPORTED: i32 = 4;
/// The caller's buffer is too small.
pub const PJ_ERR_BUFFER: i32 = 5;
/// A fault inside the library.
pub const PJ_ERR_INTERNAL: i32 = 6;
/// The call needs more memory than the limit allows.
pub const PJ_ERR_MEMORY: i32 = 7;

/// Message level: damage that was decoded around.
pub const PJ_MESSAGE_WARNING: i32 = 1;
/// Message level: why a call failed.
pub const PJ_MESSAGE_ERROR: i32 = 2;

/// The encoder's own choice of progression order.
pub const PJ_ORDER_DEFAULT: u8 = 255;
/// Layer, resolution, component, position.
pub const PJ_ORDER_LRCP: u8 = 0;
/// Resolution, layer, component, position.
pub const PJ_ORDER_RLCP: u8 = 1;
/// Resolution, position, component, layer.
pub const PJ_ORDER_RPCL: u8 = 2;
/// Position, component, resolution, layer.
pub const PJ_ORDER_PCRL: u8 = 3;
/// Component, position, resolution, layer.
pub const PJ_ORDER_CPRL: u8 = 4;

const ORDERS: [Progression; 5] = [
    Progression::Lrcp,
    Progression::Rlcp,
    Progression::Rpcl,
    Progression::Pcrl,
    Progression::Cprl,
];

/// Reads for `pj_open_stream`: given the stream's pointer, a buffer and its length, fills the
/// buffer and returns the bytes read, 0 at the end, or a negative number on failure.
pub type PjReadFn = Option<unsafe extern "C" fn(*mut c_void, *mut u8, usize) -> isize>;
/// Moves the stream of `pj_open_stream` to an offset from its start; returns 0 on success.
pub type PjSeekFn = Option<unsafe extern "C" fn(*mut c_void, u64) -> i32>;
/// Takes a band of rows from `pj_decode_rows`: the caller's pointer, the samples and their length
/// in bytes, the number of the band's first row, and the band's shape. Returning non-zero stops the
/// decode.
pub type PjRowsFn =
    Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, u32, *const PjImage) -> i32>;
/// Takes a warning or an error as it occurs: the handler's pointer, a `PJ_MESSAGE_*` level and the
/// text.
pub type PjMessageFn = Option<unsafe extern "C" fn(*mut c_void, i32, *const c_char)>;
/// The job a `PjSpawnFn` is given to run.
pub type PjRunFn = Option<unsafe extern "C" fn(*mut c_void)>;
/// Starts a worker thread for `pj_set_spawner`: given the spawner's pointer, a function and its
/// argument, it calls the function with the argument on a thread of its own and keeps the thread
/// until the call returns.
pub type PjSpawnFn = Option<unsafe extern "C" fn(*mut c_void, PjRunFn, *mut c_void)>;

#[derive(Clone, Copy)]
struct User(*mut c_void);

// SAFETY: the pointer is the caller's and goes back only to the caller's callbacks, which the API
// asks to be callable from any thread.
unsafe impl Send for User {}
// SAFETY: as above.
unsafe impl Sync for User {}

impl User {
    fn get(self) -> *mut c_void {
        self.0
    }
}

static STRICT: AtomicBool = AtomicBool::new(false);
static EXACT: AtomicBool = AtomicBool::new(false);
static PRECISE: AtomicBool = AtomicBool::new(false);
static SERIAL: AtomicBool = AtomicBool::new(false);
static HANDLER: Mutex<(PjMessageFn, usize)> = Mutex::new((None, 0));

fn message(level: i32, text: &str) {
    let (f, user) = *HANDLER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = f {
        let text = CString::new(text.replace('\0', " ")).unwrap_or_default();
        // SAFETY: the handler was registered with this pointer; the text ends in a NUL and lives
        // through the call.
        unsafe { f(user as *mut c_void, level, text.as_ptr()) };
    }
}

/// An open file, made by `pj_open_memory`, `pj_open_path` or `pj_open_stream` and freed by
/// `pj_close`.
#[derive(Debug)]
pub struct PjDocument {
    data: Source,
    doc: Document,
}

/// What `pj_get_info` reports about a file.
#[repr(C)]
#[derive(Debug)]
pub struct PjInfo {
    /// Image width.
    pub width: u32,
    /// Image height.
    pub height: u32,
    /// Image origin on the reference grid.
    pub x0: u32,
    /// Image origin on the reference grid.
    pub y0: u32,
    /// Components.
    pub num_components: u32,
    /// Nominal tile width.
    pub tile_width: u32,
    /// Nominal tile height.
    pub tile_height: u32,
    /// Tile columns.
    pub tiles_across: u32,
    /// Tile rows.
    pub tiles_down: u32,
    /// Decomposition levels in COD.
    pub levels: u32,
    /// Quality layers.
    pub layers: u32,
    /// Progression order in COD, a `PJ_ORDER_*` value.
    pub progression: u8,
    /// Reversible 5/3 wavelet.
    pub reversible: bool,
    /// HT code-blocks.
    pub ht: bool,
    /// The codestream is inside a JP2 or JPX file.
    pub is_jp2: bool,
    /// Capabilities (`Rsiz`).
    pub rsiz: u16,
    /// Tile-parts in the codestream.
    pub tile_parts: u32,
    /// Codestreams in the file.
    pub codestreams: u32,
}

/// One marker segment of the codestream, from `pj_get_markers`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PjMarker {
    /// Marker code, such as 0xFF52 for COD.
    pub code: u16,
    /// Tile the segment belongs to; -1 in the main header.
    pub tile: i32,
    /// Bytes from the start of the codestream to the marker.
    pub offset: u64,
    /// The segment's length field; 0 for a marker that has none.
    pub length: u32,
}

/// Size and sample format of one component, from `pj_get_component`.
#[repr(C)]
#[derive(Debug)]
pub struct PjComponentInfo {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Bits per sample.
    pub precision: u8,
    /// Samples are signed.
    pub is_signed: bool,
    /// Horizontal sub-sampling.
    pub dx: u8,
    /// Vertical sub-sampling.
    pub dy: u8,
}

/// What `pj_decode` returns and in what layout. Fill it with `pj_decode_options_default` first.
#[repr(C)]
#[derive(Debug)]
pub struct PjDecodeOptions {
    /// Highest resolutions discarded; each halves the size.
    pub reduce: u32,
    /// Quality layers kept; 0 keeps all.
    pub max_layers: u32,
    /// Left edge of the area to decode, in full-resolution pixels.
    pub region_x: u32,
    /// Top edge of the area to decode.
    pub region_y: u32,
    /// Width of the area; 0 decodes the whole image.
    pub region_width: u32,
    /// Height of the area; 0 decodes the whole image.
    pub region_height: u32,
    /// Components to return, in output order; null returns all.
    pub components: *const u32,
    /// Entries in `components`.
    pub num_components: u32,
    /// Bits per output sample, 8 or 16.
    pub bits: u8,
    /// Interleave channels per pixel instead of writing planes.
    pub interleaved: bool,
    /// Render RGBA through the file's colour specification instead of raw components.
    pub colour: bool,
    /// Decode this tile alone, in place of the area; -1 for none.
    pub tile: i32,
}

/// How `pj_encode` writes. Fill it with `pj_encode_options_default` first.
#[repr(C)]
#[derive(Debug)]
pub struct PjEncodeOptions {
    /// Reversible coding with a final lossless layer.
    pub lossless: bool,
    /// Layer rates in bits per pixel; null for none.
    pub rates: *const f64,
    /// Entries in `rates`.
    pub num_rates: u32,
    /// Irreversible quality from 0 to 100; negative for none.
    pub quality: f64,
    /// Quality layers, at most 65535.
    pub layers: u32,
    /// Decomposition levels; negative for the default.
    pub levels: i32,
    /// Tile width; 0 for one tile.
    pub tile_width: u32,
    /// Tile height; 0 for one tile.
    pub tile_height: u32,
    /// Progression order, a `PJ_ORDER_*` value.
    pub order: u8,
    /// HT code-blocks.
    pub ht: bool,
    /// Profile name, as for `primejpeg encode --profile`; null for none.
    pub profile: *const c_char,
    /// Wrap the codestream in a JP2 file.
    pub jp2: bool,
    /// Worker threads; 0 for the default.
    pub threads: u32,
}

/// Shape of decoded samples.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PjImage {
    /// Width of the first channel.
    pub width: u32,
    /// Height of the first channel; in `pj_decode_rows`, the rows in the band.
    pub height: u32,
    /// Channel count.
    pub channels: u32,
    /// Bits per sample, 8 or 16.
    pub bits: u8,
}

type Status = Result<(), i32>;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn fail(code: i32, msg: impl Into<String>) -> i32 {
    let msg: String = msg.into();
    message(PJ_MESSAGE_ERROR, &msg);
    let msg = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = msg);
    code
}

fn err(e: Error) -> i32 {
    let code = match e {
        Error::Unsupported { .. } => PJ_ERR_UNSUPPORTED,
        Error::Memory { .. } => PJ_ERR_MEMORY,
        _ => PJ_ERR_FORMAT,
    };
    fail(code, e.to_string())
}

struct Here<F>(F);

// SAFETY: the closure runs once, on the thread `with_threads` gives it, while this one waits for
// it.
unsafe impl<F> Send for Here<F> {}

fn guard(f: impl FnOnce() -> Status) -> i32 {
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::default());
    let run = || match SERIAL.load(Ordering::Relaxed) {
        true => {
            let f = Here(f);
            with_threads(Threads::Serial, move || {
                let f = f;
                Here((f.0)())
            })
            .0
        }
        false => f(),
    };
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(())) => PJ_OK,
        Ok(Err(code)) => code,
        Err(_) => fail(PJ_ERR_INTERNAL, "internal error"),
    }
}

unsafe fn get<'a, T>(p: *const T) -> Result<&'a T, i32> {
    // SAFETY: the caller's contract: `p` is null or points to a `T` that lives for `'a`.
    unsafe { p.as_ref() }.ok_or_else(|| fail(PJ_ERR_ARGUMENT, "null pointer"))
}

unsafe fn put<T>(p: *mut T, v: T) -> Status {
    // SAFETY: the caller's contract: `p` is null or points to a `T` that may be written.
    match unsafe { p.as_mut() } {
        Some(slot) => {
            *slot = v;
            Ok(())
        }
        None => Err(fail(PJ_ERR_ARGUMENT, "null pointer")),
    }
}

/// The message of the calling thread's last failed call, or an empty string. It is valid until
/// that thread's next call.
#[unsafe(no_mangle)]
pub extern "C" fn pj_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// The library's version, such as `0.1.0`.
#[unsafe(no_mangle)]
pub extern "C" fn pj_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Makes files opened from now on fail on damage instead of decoding around it.
#[unsafe(no_mangle)]
pub extern "C" fn pj_set_strict(strict: bool) {
    STRICT.store(strict, Ordering::Relaxed);
}

/// Makes files opened from now on run the irreversible (9/7) wavelet in 64-bit rather than 32-bit
/// floating point.
#[unsafe(no_mangle)]
pub extern "C" fn pj_set_exact(exact: bool) {
    EXACT.store(exact, Ordering::Relaxed);
}

/// Makes files opened from now on run the irreversible wavelet in floating point throughout, where
/// shallow samples would else use 16-bit fixed point.
#[unsafe(no_mangle)]
pub extern "C" fn pj_set_precise(precise: bool) {
    PRECISE.store(precise, Ordering::Relaxed);
}

/// Sets the worker thread count: 1 runs every call on the calling thread, 0 leaves one per core.
/// A count above 1 takes effect only before the first parallel call.
#[unsafe(no_mangle)]
pub extern "C" fn pj_set_threads(threads: u32) {
    SERIAL.store(threads == 1, Ordering::Relaxed);
    if threads > 1 {
        primejpeg::set_threads(threads as usize);
    }
}

unsafe extern "C" fn run_job(job: *mut c_void) {
    // SAFETY: `job` is the box the spawner was handed, and it is run once.
    let job = unsafe { Box::from_raw(job.cast::<Box<dyn FnOnce() + Send>>()) };
    job();
}

/// Starts worker threads through `spawn`, for hosts that must create threads themselves. Only
/// effective before the first parallel call.
#[unsafe(no_mangle)]
pub extern "C" fn pj_set_spawner(spawn: PjSpawnFn, user: *mut c_void) {
    let (Some(spawn), user) = (spawn, User(user)) else {
        return;
    };
    primejpeg::set_spawner(move |job| {
        let job = Box::into_raw(Box::new(job)).cast::<c_void>();
        // SAFETY: the spawner was registered with this pointer; `run_job` takes the box back.
        unsafe { spawn(user.get(), Some(run_job), job) };
    });
}

/// Sends warnings and errors to `handler` as they occur; null removes it. The handler may be
/// called from any thread.
#[unsafe(no_mangle)]
pub extern "C" fn pj_set_message_handler(handler: PjMessageFn, user: *mut c_void) {
    *HANDLER.lock().unwrap_or_else(|e| e.into_inner()) = (handler, user as usize);
}

fn warn(warnings: &[Error]) {
    for w in warnings {
        message(PJ_MESSAGE_WARNING, &w.to_string());
    }
}

unsafe fn open(data: Source, out: *mut *mut PjDocument) -> Status {
    let mut doc = if STRICT.load(Ordering::Relaxed) {
        Document::parse_strict(&data)
    } else {
        Document::parse(&data)
    }
    .map_err(err)?;
    doc.codestream.exact = EXACT.load(Ordering::Relaxed);
    doc.codestream.precise = PRECISE.load(Ordering::Relaxed);
    warn(&doc.codestream.warnings);
    // SAFETY: the caller gives a place for the result or null.
    unsafe { put(out, Box::into_raw(Box::new(PjDocument { data, doc }))) }
}

/// Opens a codestream or a JP2/JPX file held in memory. The bytes are copied, so `data` may be
/// freed once the call returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_open_memory(
    data: *const u8,
    len: usize,
    out: *mut *mut PjDocument,
) -> i32 {
    guard(|| {
        // SAFETY: the caller gives a place for the result or null.
        unsafe { put(out, ptr::null_mut())? };
        if data.is_null() {
            return Err(fail(PJ_ERR_ARGUMENT, "null pointer"));
        }
        // SAFETY: `data` is not null and by the caller's word holds `len` bytes; `out` was written
        // above.
        unsafe { open(slice::from_raw_parts(data, len).to_vec().into(), out) }
    })
}

/// Opens the file at `path`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_open_path(path: *const c_char, out: *mut *mut PjDocument) -> i32 {
    guard(|| {
        // SAFETY: the caller gives a place for the result or null.
        unsafe { put(out, ptr::null_mut())? };
        if path.is_null() {
            return Err(fail(PJ_ERR_ARGUMENT, "null pointer"));
        }
        // SAFETY: `path` is not null and by the caller's word a string ending in a NUL.
        let path = unsafe { CStr::from_ptr(path) }.to_string_lossy();
        let data = Source::open(&*path).map_err(|e| fail(PJ_ERR_IO, format!("{path}: {e}")))?;
        // SAFETY: `out` was written above.
        unsafe { open(data, out) }
    })
}

/// Opens a file read through callbacks. The whole stream is read before the call returns; `seek`
/// may be null for a stream already at its start.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_open_stream(
    read: PjReadFn,
    seek: PjSeekFn,
    user: *mut c_void,
    out: *mut *mut PjDocument,
) -> i32 {
    guard(|| {
        // SAFETY: the caller gives a place for the result or null.
        unsafe { put(out, ptr::null_mut())? };
        let read = read.ok_or_else(|| fail(PJ_ERR_ARGUMENT, "null read callback"))?;
        if let Some(seek) = seek {
            // SAFETY: the caller's callback, with the caller's pointer.
            if unsafe { seek(user, 0) } != 0 {
                return Err(fail(PJ_ERR_IO, "seek to the start failed"));
            }
        }
        let mut data = Vec::new();
        let mut buf = vec![0u8; 1 << 16];
        loop {
            // SAFETY: the caller's callback, with the caller's pointer and a buffer of the length
            // given.
            let n = unsafe { read(user, buf.as_mut_ptr(), buf.len()) };
            if n < 0 {
                return Err(fail(PJ_ERR_IO, "read callback failed"));
            }
            if n == 0 {
                break;
            }
            data.extend_from_slice(&buf[..(n as usize).min(buf.len())]);
        }
        // SAFETY: `out` was written above.
        unsafe { open(data.into(), out) }
    })
}

/// Frees a document; null is ignored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_close(doc: *mut PjDocument) {
    if !doc.is_null() {
        // SAFETY: `doc` came from `pj_open_*` and by the caller's word is closed once.
        drop(unsafe { Box::from_raw(doc) });
    }
}

/// Writes the file's size, tiling and coding parameters to `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_get_info(doc: *const PjDocument, out: *mut PjInfo) -> i32 {
    guard(|| {
        // SAFETY: `doc` is null or a document from `pj_open_*` that has not been closed.
        let d = unsafe { get(doc)? };
        let i = d.doc.info();
        let info = PjInfo {
            width: i.width,
            height: i.height,
            x0: i.x0,
            y0: i.y0,
            num_components: i.components.len() as u32,
            tile_width: i.tile_width,
            tile_height: i.tile_height,
            tiles_across: i.tiles_across,
            tiles_down: i.tiles_down,
            levels: i.levels as u32,
            layers: i.layers as u32,
            progression: i.progression as u8,
            reversible: i.reversible,
            ht: i.ht,
            is_jp2: d.doc.jp2.is_some(),
            rsiz: i.rsiz,
            tile_parts: i.tile_parts as u32,
            codestreams: i.codestreams as u32,
        };
        // SAFETY: the caller gives a place for the result or null.
        unsafe { put(out, info) }
    })
}

/// Writes the size and sample format of component `index` to `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_get_component(
    doc: *const PjDocument,
    index: u32,
    out: *mut PjComponentInfo,
) -> i32 {
    guard(|| {
        // SAFETY: `doc` is null or a document from `pj_open_*` that has not been closed.
        let d = unsafe { get(doc)? };
        let info = d.doc.info();
        let c = info
            .components
            .get(index as usize)
            .ok_or_else(|| fail(PJ_ERR_ARGUMENT, format!("no component {index}")))?;
        let component = PjComponentInfo {
            width: c.width,
            height: c.height,
            precision: c.precision,
            is_signed: c.signed,
            dx: c.dx,
            dy: c.dy,
        };
        // SAFETY: the caller gives a place for the result or null.
        unsafe { put(out, component) }
    })
}

/// Writes the defaults to `out`: the whole image at full resolution, every component, 8 bits,
/// interleaved.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_decode_options_default(out: *mut PjDecodeOptions) {
    let defaults = PjDecodeOptions {
        reduce: 0,
        max_layers: 0,
        region_x: 0,
        region_y: 0,
        region_width: 0,
        region_height: 0,
        components: ptr::null(),
        num_components: 0,
        bits: 8,
        interleaved: true,
        colour: false,
        tile: -1,
    };
    // SAFETY: the caller gives a place for the result or null.
    let _ = unsafe { put(out, defaults) };
}

/// Writes the defaults to `out`: lossless unless a rate or a quality is set, one layer, one tile,
/// a raw codestream.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_encode_options_default(out: *mut PjEncodeOptions) {
    let defaults = PjEncodeOptions {
        lossless: false,
        rates: ptr::null(),
        num_rates: 0,
        quality: -1.0,
        layers: 1,
        levels: -1,
        tile_width: 0,
        tile_height: 0,
        order: PJ_ORDER_DEFAULT,
        ht: false,
        profile: ptr::null(),
        jp2: false,
        threads: 0,
    };
    // SAFETY: the caller gives a place for the result or null.
    let _ = unsafe { put(out, defaults) };
}

unsafe fn request(d: &PjDocument, o: &PjDecodeOptions) -> Result<(View, Output), i32> {
    if o.bits != 8 && o.bits != 16 {
        return Err(fail(PJ_ERR_ARGUMENT, "bits must be 8 or 16"));
    }
    let total = d.doc.codestream.siz.components.len();
    let components: Vec<usize> = if o.components.is_null() || o.num_components == 0 {
        (0..total).collect()
    } else {
        // SAFETY: the list is not null and the options say how many entries it holds.
        let list = unsafe { slice::from_raw_parts(o.components, o.num_components as usize) };
        list.iter().map(|&c| c as usize).collect()
    };
    if components.iter().any(|&c| c >= total) {
        return Err(fail(PJ_ERR_ARGUMENT, "component index out of range"));
    }
    let region = match u32::try_from(o.tile) {
        Ok(t) => Some(d.doc.tile_region(t).map_err(err)?),
        Err(_) => (o.region_width > 0 && o.region_height > 0).then_some(Region {
            x: o.region_x,
            y: o.region_y,
            width: o.region_width,
            height: o.region_height,
        }),
    };
    let view = View {
        reduce: o.reduce,
        layers: (o.max_layers > 0).then(|| o.max_layers.min(u16::MAX as u32) as u16),
        region,
    };
    let output = Output {
        components: Some(components),
        bits: o.bits,
        interleaved: o.interleaved,
        colour: o.colour,
    };
    Ok((view, output))
}

fn shape(d: &PjDocument, view: &View, out: &Output) -> Result<(PjImage, usize), i32> {
    let size = out.bits as usize / 8;
    let sizes: Vec<(u32, u32)> = if out.colour {
        vec![d.doc.view_size(view, None).map_err(err)?; 4]
    } else {
        out.components
            .iter()
            .flatten()
            .map(|&c| d.doc.view_size(view, Some(c)))
            .collect::<Result<_, _>>()
            .map_err(err)?
    };
    let (width, height) = sizes.first().copied().unwrap_or((0, 0));
    if out.interleaved && sizes.iter().any(|&s| s != (width, height)) {
        return Err(fail(
            PJ_ERR_ARGUMENT,
            "interleaved output needs components of one size",
        ));
    }
    let bytes = sizes
        .iter()
        .try_fold(0usize, |sum, &(w, h)| {
            (w as usize)
                .checked_mul(h as usize)?
                .checked_mul(size)?
                .checked_add(sum)
        })
        .ok_or_else(|| fail(PJ_ERR_UNSUPPORTED, "decoded size overflows"))?;
    let image = PjImage {
        width,
        height,
        channels: sizes.len() as u32,
        bits: out.bits,
    };
    Ok((image, bytes))
}

/// Reports the shape and the byte count `pj_decode` produces for these options. Either of `image`
/// and `bytes` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_decode_size(
    doc: *const PjDocument,
    options: *const PjDecodeOptions,
    image: *mut PjImage,
    bytes: *mut usize,
) -> i32 {
    guard(|| {
        // SAFETY: `doc` is null or a document from `pj_open_*` that has not been closed.
        let d = unsafe { get(doc)? };
        // SAFETY: `options` is null or the caller's options, whose lists are as long as they say.
        let (view, out) = unsafe { request(d, get(options)?)? };
        let (shape, len) = shape(d, &view, &out)?;
        if !image.is_null() {
            // SAFETY: the caller gives a place for the result or null.
            unsafe { put(image, shape)? };
        }
        if !bytes.is_null() {
            // SAFETY: the caller gives a place for the result or null.
            unsafe { put(bytes, len)? };
        }
        Ok(())
    })
}

/// Decodes into `out`, which must hold the bytes `pj_decode_size` reports; 16-bit samples are
/// native-endian. `image`, unless null, receives the shape.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_decode(
    doc: *const PjDocument,
    options: *const PjDecodeOptions,
    out: *mut u8,
    out_len: usize,
    image: *mut PjImage,
) -> i32 {
    guard(|| {
        // SAFETY: `doc` is null or a document from `pj_open_*` that has not been closed.
        let d = unsafe { get(doc)? };
        // SAFETY: `options` is null or the caller's options, whose lists are as long as they say.
        let (view, output) = unsafe { request(d, get(options)?)? };
        let (shape, need) = shape(d, &view, &output)?;
        if out.is_null() || out_len < need {
            return Err(fail(
                PJ_ERR_BUFFER,
                format!("output buffer holds {out_len} bytes, {need} needed"),
            ));
        }
        let px = d.doc.pixels(&d.data, &view, &output).map_err(err)?;
        if px.data.len() != need {
            return Err(fail(
                PJ_ERR_UNSUPPORTED,
                "decoded size differs from the computed size",
            ));
        }
        // SAFETY: `out` is not null and holds `out_len` bytes, which is at least `need`.
        unsafe { slice::from_raw_parts_mut(out, need) }.copy_from_slice(&px.data);
        if !image.is_null() {
            // SAFETY: the caller gives a place for the result or null.
            unsafe { put(image, shape)? };
        }
        Ok(())
    })
}

/// Decodes in bands of rows from the top down, handing each to `rows`, so the whole picture is
/// never held at once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_decode_rows(
    doc: *const PjDocument,
    options: *const PjDecodeOptions,
    rows: PjRowsFn,
    user: *mut c_void,
) -> i32 {
    guard(|| {
        // SAFETY: `doc` is null or a document from `pj_open_*` that has not been closed.
        let d = unsafe { get(doc)? };
        // SAFETY: `options` is null or the caller's options, whose lists are as long as they say.
        let (view, output) = unsafe { request(d, get(options)?)? };
        let (shape, _) = shape(d, &view, &output)?;
        let rows = rows.ok_or_else(|| fail(PJ_ERR_ARGUMENT, "null row callback"))?;
        let user = User(user);
        let (mut y, mut stopped) = (0u32, false);
        let mut emit = |data: &[u8], height: u32| {
            let image = PjImage { height, ..shape };
            // SAFETY: the caller's callback, with the caller's pointer; the row and the image live
            // through the call.
            if unsafe { rows(user.get(), data.as_ptr(), data.len(), y, &image) } != 0 {
                stopped = true;
                return Err(Error::Io {
                    detail: "stopped by the row callback".into(),
                });
            }
            y += height;
            Ok(())
        };
        let (bits, interleaved) = (output.bits, output.interleaved);
        let done = if output.colour {
            d.doc
                .render_view_stripes(&d.data, &view, false, &mut |r, _| {
                    emit(&api::rgba(r, bits, interleaved), r.height)
                })
        } else {
            let picked = output.components.clone().expect("request lists components");
            let mut buf = Vec::new();
            d.doc.decode_view_stripes(&d.data, &view, &mut |s| {
                let comps: Vec<_> = picked.iter().map(|&c| &s.components[c]).collect();
                buf.resize(api::packed_len(&comps, bits), 0);
                api::pack(&comps, bits, interleaved, &mut buf)?;
                emit(&buf, comps.first().map_or(0, |c| c.height))
            })
        };
        match done {
            Ok(warnings) => {
                warn(&warnings);
                Ok(())
            }
            Err(_) if stopped => Err(fail(PJ_ERR_ARGUMENT, "stopped by the row callback")),
            Err(e) => Err(err(e)),
        }
    })
}

fn markers(cs: &[u8]) -> Vec<PjMarker> {
    let mut out = Vec::new();
    let (mut at, mut tile, mut end) = (0usize, -1i32, cs.len());
    let be = |at: usize, n: usize| {
        cs.get(at..at + n)
            .map(|s| s.iter().fold(0u64, |v, &b| (v << 8) | b as u64))
    };
    while let Some(code) = be(at, 2) {
        let code = code as u16;
        if code >> 8 != 0xFF {
            break;
        }
        let mut push = |length: u32, tile: i32| {
            out.push(PjMarker {
                code,
                tile,
                offset: at as u64,
                length,
            })
        };
        match code {
            0xFF4F | 0xFFD9 => {
                push(0, -1);
                if code == 0xFFD9 {
                    break;
                }
                at += 2;
            }
            0xFF93 => {
                push(0, tile);
                at = end.max(at + 2);
                tile = -1;
            }
            _ => {
                let Some(len) = be(at + 2, 2) else { break };
                if code == 0xFF90 {
                    tile = be(at + 4, 2).unwrap_or(0) as i32;
                    let psot = be(at + 6, 4).unwrap_or(0) as usize;
                    end = if psot == 0 {
                        cs.len() - if cs.ends_with(&[0xFF, 0xD9]) { 2 } else { 0 }
                    } else {
                        at.saturating_add(psot)
                    };
                }
                push(len as u32, tile);
                at += 2 + len as usize;
            }
        }
    }
    out
}

/// Lists the marker segments of the codestream: up to `capacity` entries go to `out` and the full
/// count to `count`. A null `out` gives the count alone.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_get_markers(
    doc: *const PjDocument,
    out: *mut PjMarker,
    capacity: usize,
    count: *mut usize,
) -> i32 {
    guard(|| {
        // SAFETY: `doc` is null or a document from `pj_open_*` that has not been closed.
        let d = unsafe { get(doc)? };
        let list = markers(d.doc.codestream_bytes(&d.data));
        // SAFETY: the caller gives a place for the result or null.
        unsafe { put(count, list.len())? };
        if out.is_null() {
            return Ok(());
        }
        let n = list.len().min(capacity);
        // SAFETY: `out` is not null and holds `capacity` entries, which is at least `n`.
        unsafe { slice::from_raw_parts_mut(out, n) }.copy_from_slice(&list[..n]);
        if n < list.len() {
            return Err(fail(
                PJ_ERR_BUFFER,
                format!("{} marker segments, room for {capacity}", list.len()),
            ));
        }
        Ok(())
    })
}

unsafe fn settings(o: &PjEncodeOptions) -> Result<EncodeSettings, i32> {
    let order = match o.order {
        PJ_ORDER_DEFAULT => None,
        n => Some(
            *ORDERS
                .get(n as usize)
                .ok_or_else(|| fail(PJ_ERR_ARGUMENT, format!("unknown progression order {n}")))?,
        ),
    };
    if o.levels > 32 {
        return Err(fail(PJ_ERR_ARGUMENT, "at most 32 decomposition levels"));
    }
    let profile = (!o.profile.is_null()).then(|| {
        // SAFETY: the profile name is not null and by the caller's word a string ending in a NUL.
        unsafe { CStr::from_ptr(o.profile) }
            .to_string_lossy()
            .into_owned()
    });
    let rates = if o.rates.is_null() {
        Vec::new()
    } else {
        // SAFETY: the list is not null and the options say how many rates it holds.
        unsafe { slice::from_raw_parts(o.rates, o.num_rates as usize) }.to_vec()
    };
    Ok(EncodeSettings {
        lossless: o.lossless,
        rates,
        quality: (o.quality >= 0.0).then_some(o.quality),
        layers: o.layers,
        levels: (o.levels >= 0).then_some(o.levels as u8),
        tiles: (o.tile_width > 0 && o.tile_height > 0).then_some((o.tile_width, o.tile_height)),
        order,
        ht: o.ht,
        profile,
        jp2: o.jp2,
        threads: (o.threads > 0).then_some(o.threads as usize),
        comment: None,
    })
}

/// Encodes samples of `bits` (8 or 16, native-endian) each, of which `precision` are significant;
/// 0 means all of them. A null `options` takes the defaults. The file is written to `out` and
/// `out_len`, and is freed with `pj_buffer_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_encode(
    samples: *const u8,
    samples_len: usize,
    width: u32,
    height: u32,
    components: u32,
    bits: u8,
    precision: u8,
    is_signed: bool,
    interleaved: bool,
    options: *const PjEncodeOptions,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    guard(|| {
        // SAFETY: the caller gives a place for the result or null.
        unsafe {
            put(out, ptr::null_mut())?;
            put(out_len, 0)?;
        }
        if samples.is_null() {
            return Err(fail(PJ_ERR_ARGUMENT, "null pointer"));
        }
        if bits != 8 && bits != 16 {
            return Err(fail(PJ_ERR_ARGUMENT, "bits must be 8 or 16"));
        }
        let precision = if precision == 0 { bits } else { precision };
        if precision > bits {
            return Err(fail(PJ_ERR_ARGUMENT, "precision exceeds the sample size"));
        }
        let size = bits as usize / 8;
        let need = [height as usize, components as usize, size]
            .into_iter()
            .try_fold(width as usize, usize::checked_mul)
            .ok_or_else(|| fail(PJ_ERR_ARGUMENT, "image size overflows"))?;
        if samples_len < need {
            return Err(fail(
                PJ_ERR_BUFFER,
                "sample buffer is smaller than the image",
            ));
        }
        // SAFETY: `samples` is not null and holds `samples_len` bytes, which is at least `need`.
        let raw = unsafe { slice::from_raw_parts(samples, need) };
        let values: Vec<i32> = match (size, is_signed) {
            (1, false) => raw.iter().map(|&b| b as i32).collect(),
            (1, true) => raw.iter().map(|&b| b as i8 as i32).collect(),
            (_, false) => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_ne_bytes(c) as i32)
                .collect(),
            (_, true) => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_ne_bytes(c) as i32)
                .collect(),
        };
        let image = api::image_from_samples(
            width,
            height,
            components as usize,
            precision,
            is_signed,
            interleaved,
            &values,
        )
        .map_err(err)?;
        // SAFETY: `options` is null or the caller's options.
        let settings = match unsafe { options.as_ref() } {
            // SAFETY: the lists and strings in the options are as the caller states them.
            Some(o) => unsafe { settings(o)? },
            None => EncodeSettings::default(),
        };
        let bytes = api::encode_image(&image, &settings)
            .map_err(err)?
            .into_boxed_slice();
        // SAFETY: both were written above.
        unsafe {
            put(out_len, bytes.len())?;
            put(out, Box::into_raw(bytes).cast())
        }
    })
}

/// Frees a buffer from `pj_encode`; `len` is the length it gave.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pj_buffer_free(data: *mut u8, len: usize) {
    if !data.is_null() {
        // SAFETY: `data` and `len` are a buffer `pj_encode` handed out, freed once.
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(data, len)) });
    }
}
