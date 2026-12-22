//! JPEG 2000 (ISO/IEC 15444-1, -2) and HTJ2K (ISO/IEC 15444-15) codec.
//!
//! [`Document::parse`] reads a raw codestream or a JP2/JPX file; [`Document::decode`] and
//! [`Document::render`] return samples; [`encode::encode`] writes codestreams.
//!
//! # Decoding
//!
//! ```no_run
//! use primejpeg::Document;
//!
//! let data = std::fs::read("picture.jp2")?;
//! let doc = Document::parse(&data)?;
//! let image = doc.decode(&data)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`Document::parse`] skips damage it can decode around; [`Document::parse_strict`] fails on
//! any.
//!
//! # Part of a picture
//!
//! [`api`] is the interface the C, Python, Node.js and WebAssembly bindings are built on. A
//! [`api::View`] says what to decode and an [`api::Output`] how the samples are laid out;
//! [`Document::pixels`] returns them as bytes.
//!
//! ```no_run
//! use primejpeg::Document;
//! use primejpeg::api::{Output, Region, View};
//!
//! let data = std::fs::read("picture.jp2")?;
//! let doc = Document::parse(&data)?;
//! let view = View {
//!     reduce: 1, // half size
//!     region: Some(Region { x: 0, y: 0, width: 1024, height: 1024 }),
//!     ..View::default()
//! };
//! let out = Output { components: None, bits: 8, interleaved: true, colour: false };
//! let pixels = doc.pixels(&data, &view, &out)?;
//! println!("{} x {}, {} channels", pixels.width, pixels.height, pixels.channels);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Encoding
//!
//! ```
//! use primejpeg::Document;
//! use primejpeg::api::{EncodeSettings, Output, View, encode_image, image_from_samples};
//!
//! // 8-bit RGB, interleaved, one `i32` per sample.
//! let samples: Vec<i32> = (0..64 * 64 * 3).map(|i| i % 256).collect();
//! let image = image_from_samples(64, 64, 3, 8, false, true, &samples)?;
//! let settings = EncodeSettings { lossless: true, ..EncodeSettings::default() };
//! let bytes = encode_image(&image, &settings)?;
//!
//! let doc = Document::parse(&bytes)?;
//! let out = Output { components: None, bits: 8, interleaved: true, colour: false };
//! let pixels = doc.pixels(&bytes, &View::default(), &out)?;
//! assert!(pixels.data.iter().zip(&samples).all(|(&a, &b)| a as i32 == b));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Threads and memory
//!
//! Work runs on a shared pool of one thread per core. [`set_threads`] sizes it,
//! [`with_threads`] runs one call on a given number, and [`set_memory_limit`] caps what a
//! single decode may allocate.

#![warn(missing_docs)]
#![cfg_attr(not(test), warn(clippy::print_stdout, clippy::print_stderr))]

pub mod api;
pub mod codestream;
pub mod decode;
pub mod encode;
pub mod error;
mod icc;
pub mod index;
pub mod io;
pub mod jp2;
pub mod orient;
pub mod output;
pub mod profile;
mod reader;
pub mod render;
mod sched;

use std::borrow::Cow;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static THREADS: AtomicUsize = AtomicUsize::new(usize::MAX);
static MEMORY: AtomicU64 = AtomicU64::new(u64::MAX);

/// Sets the worker thread count of the shared pool; 0 means one per core.
/// Only effective before the first parallel call; otherwise `PRIMEJPEG_THREADS` is read.
pub fn set_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

/// Caps the bytes a single decode, render or write stage may allocate.
pub fn set_memory_limit(bytes: u64) {
    MEMORY.store(bytes, Ordering::Relaxed);
}

/// The machine's memory, where it is known.
fn ram() -> Option<u64> {
    static RAM: OnceLock<Option<u64>> = OnceLock::new();
    *RAM.get_or_init(installed)
}

#[cfg(target_os = "linux")]
fn installed() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = info.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
    let kb = kb
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(kb * 1024)
}

#[cfg(target_vendor = "apple")]
fn installed() -> Option<u64> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *const c_void,
            new_len: usize,
        ) -> c_int;
    }
    let (mut bytes, mut len) = (0u64, size_of::<u64>());
    // SAFETY: the name ends in a NUL, and `bytes` is the 64-bit integer of `len` bytes that
    // the system writes this value as.
    let failed = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    (failed == 0 && bytes > 0).then_some(bytes)
}

#[cfg(windows)]
fn installed() -> Option<u64> {
    #[repr(C)]
    struct Status {
        length: u32,
        load: u32,
        total: u64,
        rest: [u64; 6],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status = Status {
        length: size_of::<Status>() as u32,
        load: 0,
        total: 0,
        rest: [0; 6],
    };
    // SAFETY: `status` is the structure the call fills, with its own size in its first
    // field as the call asks.
    let filled = unsafe { GlobalMemoryStatusEx(&mut status) };
    (filled != 0 && status.total > 0).then_some(status.total)
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple", windows)))]
fn installed() -> Option<u64> {
    None
}

/// [`reserve`] for working structures sized by a header rather than by the data: they must
/// also fit in half the machine's memory, where it is known, so that a few bytes declaring a
/// vast picture are refused instead of exhausting it.
pub(crate) fn reserve_bounded(bytes: u64) -> Result<()> {
    match ram() {
        Some(ram) if bytes > ram / 2 => Err(Error::Memory { bytes }),
        _ => reserve(bytes),
    }
}

/// [`reserve_bounded`] for memory that is taken later and in many pieces. The allocator is
/// asked only for an amount a machine may well not have: asking for less would tell
/// nothing, and changes how it then serves the pieces themselves.
pub(crate) fn reserve_later(bytes: u64) -> Result<()> {
    const ASKED: u64 = 64 << 20;
    match bytes {
        ASKED.. => reserve_bounded(bytes),
        _ if bytes <= MEMORY.load(Ordering::Relaxed) => Ok(()),
        _ => Err(Error::Memory { bytes }),
    }
}

pub(crate) fn reserve(bytes: u64) -> Result<()> {
    let fits = bytes <= MEMORY.load(Ordering::Relaxed)
        && usize::try_from(bytes).is_ok_and(|n| Vec::<u8>::new().try_reserve_exact(n).is_ok());
    if fits {
        Ok(())
    } else {
        Err(Error::Memory { bytes })
    }
}

/// Where decoding and encoding run their parallel work.
#[derive(Debug, Clone, Copy)]
pub enum Threads<'a> {
    /// The shared pool, sized by [`set_threads`] or `PRIMEJPEG_THREADS`; a call made from
    /// inside a caller's pool stays in that pool.
    Shared,
    /// A pool of this many workers, kept per calling thread.
    Count(usize),
    /// The caller's pool; no pool of ours is started.
    Pool(&'a rayon::ThreadPool),
    /// The calling thread alone; no thread is started.
    Serial,
}

/// Runs `f`, which may decode or encode, with its parallel work on `threads`.
pub fn with_threads<R: Send>(threads: Threads, f: impl FnOnce() -> R + Send) -> R {
    match threads {
        Threads::Shared => f(),
        Threads::Count(n) => parallel_with(Some(n), f),
        Threads::Pool(pool) => pool.install(f),
        Threads::Serial => serial(f),
    }
}

/// Stack of a pool thread. A decode uses a few tens of kilobytes of it; under 2 MB, a
/// kernel that backs memory with huge pages has none to give a stack.
const STACK: usize = 1 << 20;

thread_local! {
    static SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ALONE: Option<rayon::ThreadPool> = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .use_current_thread()
        .build()
        .ok();
    static ONE: Option<rayon::ThreadPool> = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .stack_size(STACK)
        .build()
        .ok();
}

fn serial<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let outer = SERIAL.replace(true);
    // WebAssembly cannot start a pool of its own for this; the flag alone keeps `f` here.
    if cfg!(target_family = "wasm") {
        let r = f();
        SERIAL.set(outer);
        return r;
    }
    let home = rayon::current_thread_index().is_none() || alone();
    let pool = if home { &ALONE } else { &ONE };
    let r = pool.with(|p| p.as_ref().expect("thread pool").install(f));
    SERIAL.set(outer);
    r
}

fn alone() -> bool {
    ALONE.with(|p| p.as_ref().and_then(|p| p.current_thread_index()).is_some())
}

fn inside() -> bool {
    // WebAssembly has only the threads its host gives it through `set_spawner`; with none,
    // everything runs on the calling thread.
    // Whether this is one of the pool's threads is asked of the pool: without threads rayon
    // makes the first thread that uses it a worker of its own, global pool, for good.
    if cfg!(target_family = "wasm") {
        let pooled =
            || matches!(POOL.get(), Some((_, Some(p))) if p.current_thread_index().is_some());
        return SPAWN.get().is_none() || SERIAL.get() || pooled();
    }
    rayon::current_thread_index().is_some() && (SERIAL.get() || !alone())
}

type Spawn = Box<dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync>;

static SPAWN: OnceLock<Spawn> = OnceLock::new();

/// Starts each worker of the shared pool through `spawn`, which must run the job it is given on
/// a thread it owns until the job returns; only effective before the first parallel call.
pub fn set_spawner(spawn: impl Fn(Box<dyn FnOnce() + Send>) + Send + Sync + 'static) {
    let _ = SPAWN.set(Box::new(spawn));
}

struct ActiveGuard;

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        ACTIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

static ACTIVE: AtomicUsize = AtomicUsize::new(0);

static POOLS: std::sync::Mutex<Vec<(usize, std::sync::Arc<rayon::ThreadPool>)>> =
    std::sync::Mutex::new(Vec::new());

pub(crate) fn parallel_with<R: Send>(threads: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
    // WebAssembly has the shared pool or the calling thread, and no pools of other sizes.
    if cfg!(target_family = "wasm") {
        return match threads {
            Some(1) => serial(f),
            _ => parallel(f),
        };
    }
    let Some(n) = threads else {
        return parallel(f);
    };
    if n <= 1 {
        return serial(f);
    }
    if inside() {
        return f();
    }
    let (default_n, default_pool) = shared_pool();
    if n == *default_n {
        return run_in_pool(default_pool.as_ref(), *default_n, f);
    }
    let pool = {
        let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, pool)) = pools.iter().find(|(k, _)| *k == n) {
            Some(pool.clone())
        } else {
            let built = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .stack_size(STACK)
                .spawn_handler(relay(n))
                .build()
                .ok()
                .map(std::sync::Arc::new);
            if let Some(pool) = &built {
                pools.push((n, pool.clone()));
            }
            built
        }
    };
    run_in_pool(pool.as_deref(), n, f)
}

// No pool for one thread: the caller is that thread, and starting another to hand the work
// to would only add the time that takes.
static POOL: OnceLock<(usize, Option<rayon::ThreadPool>)> = OnceLock::new();

fn shared_pool() -> &'static (usize, Option<rayon::ThreadPool>) {
    POOL.get_or_init(|| {
        let n = match THREADS.load(Ordering::Relaxed) {
            usize::MAX => std::env::var("PRIMEJPEG_THREADS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0),
            n => n,
        };
        let n = match n {
            0 => std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n| n > 0)
                .or_else(|| std::thread::available_parallelism().ok().map(usize::from))
                .unwrap_or(1),
            n => n,
        };
        if SPAWN.get().is_none() && n <= 1 {
            return (1, None);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .stack_size(STACK)
            .num_threads(n);
        let built = match SPAWN.get() {
            Some(spawn) => pool
                .spawn_handler(|t| {
                    spawn(Box::new(move || t.run()));
                    Ok(())
                })
                .build(),
            None => pool.spawn_handler(relay(n)).build(),
        };
        (n, Some(built.expect("thread pool")))
    })
}

fn run_in_pool<R: Send>(
    pool: Option<&rayon::ThreadPool>,
    n: usize,
    f: impl FnOnce() -> R + Send,
) -> R {
    let Some(pool) = pool else {
        return serial(f);
    };
    let prev = ACTIVE.fetch_add(1, Ordering::Relaxed);
    let _guard = ActiveGuard;
    if prev >= n {
        return serial(f);
    }
    pool.install(f)
}

pub(crate) fn parallel<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if inside() {
        return f();
    }
    let (n, pool) = shared_pool();
    if cfg!(target_family = "wasm") {
        return match pool {
            Some(pool) => pool.install(f),
            None => serial(f),
        };
    }
    run_in_pool(pool.as_ref(), *n, f)
}

type Unstarted = std::sync::Arc<std::sync::Mutex<Vec<rayon::ThreadBuilder>>>;

/// Starts pool thread `t`, which starts up to `fan` of the `rest` before it runs: the
/// threads of a pool then come up in the time a few take, not all of them one by one.
fn start(t: rayon::ThreadBuilder, rest: Unstarted, fan: usize) -> std::io::Result<()> {
    let mut b = std::thread::Builder::new();
    if let Some(name) = t.name() {
        b = b.name(name.to_owned());
    }
    if let Some(size) = t.stack_size() {
        b = b.stack_size(size);
    }
    let run = move || {
        for _ in 0..fan {
            let next = rest.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let Some(next) = next else { break };
            // A thread that fails to start leaves the pool one short, as a busy one would.
            drop(start(next, rest.clone(), 2));
        }
        t.run()
    };
    b.spawn(run).map(drop)
}

/// A spawn handler for a pool of `n` threads that starts only the first of them itself.
/// That one starts one more before it runs and each of the others two, so the pool runs
/// its first job two thread starts after it is built, and the rest come up while that job
/// gets through whatever it does alone before it shares work out.
fn relay(n: usize) -> impl FnMut(rayon::ThreadBuilder) -> std::io::Result<()> {
    let mut held = Vec::with_capacity(n);
    move |t| {
        held.push(t);
        if held.len() < n {
            return Ok(());
        }
        let mut rest = std::mem::take(&mut held);
        rest.reverse();
        let first = rest.pop().expect("a pool of one thread or more");
        start(first, Unstarted::new(rest.into()), 1)
    }
}

pub use codestream::Codestream;
pub use error::{Error, Result};
pub use jp2::{Jp2, Stream};
pub use rayon;
pub use render::{Rendered, Space};

/// A parsed raw codestream or JP2/JPX file.
#[derive(Debug, Clone, PartialEq)]
pub struct Document {
    /// File format boxes, or `None` for a raw codestream.
    pub jp2: Option<Jp2>,
    /// The first codestream of the first compositing layer.
    pub codestream: Codestream,
    /// Byte offset of the codestream in the file when it is stored contiguously.
    pub codestream_offset: usize,
    /// The codestream joined from fragments when it is not stored contiguously.
    pub assembled: Option<Vec<u8>>,
}

static LINK_DIRS: std::sync::RwLock<Option<Vec<std::path::PathBuf>>> = std::sync::RwLock::new(None);

/// Directories whose files linked codestream fragments may be read from; none by default, so a
/// file cannot make the decoder read anything else. `PRIMEJPEG_LINK_DIRS` (paths separated as in
/// `PATH`) sets them where this is never called.
pub fn set_link_dirs(dirs: Vec<std::path::PathBuf>) {
    let dirs = dirs
        .into_iter()
        .filter_map(|d| d.canonicalize().ok())
        .collect();
    *LINK_DIRS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(dirs);
}

fn link_dirs() -> Vec<std::path::PathBuf> {
    if let Some(d) = LINK_DIRS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
    {
        return d.clone();
    }
    let from_env: Vec<_> = std::env::var_os("PRIMEJPEG_LINK_DIRS")
        .map(|v| {
            std::env::split_paths(&v)
                .filter_map(|d| d.canonicalize().ok())
                .collect()
        })
        .unwrap_or_default();
    from_env
}

/// `len` bytes at `off` of the local file a fragment URL names, if it lies in an allowed
/// directory: `file:///absolute/path`, or a relative path (`file:///./name` or `name`) inside one of
/// the directories.
fn linked_bytes(url: &str, off: u64, len: u64) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let refused = |why: &str| Error::Unsupported {
        what: "linked codestream",
        detail: format!("{url}: {why}"),
    };
    let path = url
        .strip_prefix("file://")
        .or_else(|| url.strip_prefix("file:"))
        .unwrap_or(url);
    // `file:///./name` names a file beside the one that links to it.
    let path = path.strip_prefix("/./").unwrap_or(path);
    if url.contains("://") && !url.starts_with("file://") {
        return Err(refused("only local files are read"));
    }
    let dirs = link_dirs();
    if dirs.is_empty() {
        return Err(refused(
            "no directories are allowed for links (set PRIMEJPEG_LINK_DIRS)",
        ));
    }
    let wanted = std::path::Path::new(path);
    let found = dirs.iter().find_map(|d| {
        let p = if wanted.is_absolute() {
            wanted.to_path_buf()
        } else {
            d.join(wanted)
        };
        p.canonicalize()
            .ok()
            .filter(|c| c.starts_with(d) && c.is_file())
    });
    let p = found.ok_or_else(|| refused("not in an allowed directory"))?;
    reserve(len)?;
    let mut f = std::fs::File::open(&p).map_err(|e| refused(&e.to_string()))?;
    f.seek(SeekFrom::Start(off))
        .map_err(|e| refused(&e.to_string()))?;
    let mut out = vec![0; len as usize];
    f.read_exact(&mut out)
        .map_err(|_| refused("shorter than its fragment"))?;
    Ok(out)
}

pub(crate) fn stream_bytes<'a>(file: &'a [u8], jp2: &Jp2, index: usize) -> Result<Cow<'a, [u8]>> {
    match jp2.codestreams.get(index) {
        Some(Stream::Box(r)) => Ok(Cow::Borrowed(&file[r.clone()])),
        Some(Stream::Fragments(parts)) => {
            // Fragments may overlap, so their sum is not bounded by the file.
            let total = parts.iter().map(|p| p.len() as u64).sum();
            reserve_later(total)?;
            let mut out = Vec::with_capacity(total as usize);
            for p in parts {
                out.extend_from_slice(&file[p.clone()]);
            }
            Ok(Cow::Owned(out))
        }
        Some(Stream::External(parts)) => {
            reserve_later(parts.iter().map(|p| p.2).sum())?;
            let mut out = Vec::new();
            for (url, off, len) in parts {
                match url {
                    None => {
                        let end = off.checked_add(*len).filter(|&e| e <= file.len() as u64);
                        let end =
                            end.ok_or_else(|| Error::invalid("flst", "fragment outside the file"))?;
                        out.extend_from_slice(&file[*off as usize..end as usize]);
                    }
                    Some(u) => out.extend(linked_bytes(u, *off, *len)?),
                }
            }
            Ok(Cow::Owned(out))
        }
        None => Err(Error::invalid(
            "JP2 file",
            format!("no codestream number {index}"),
        )),
    }
}

type ParseCodestream = fn(&[u8], bool) -> Result<Codestream>;

impl Document {
    /// Parses a raw codestream, or a JP2/JPX file and its first codestream; decoding skips damage.
    pub fn parse(data: &[u8]) -> Result<Document> {
        Self::parse_with(data, false, Codestream::parse_with)
    }

    /// Parses the main header only; [`Document::walk_view`] then finds the tile-parts of a view.
    pub fn parse_main_header(data: &[u8]) -> Result<Document> {
        Self::parse_with(data, false, Codestream::parse_main_header)
    }

    /// Parses a file for decoding that fails on any damage.
    pub fn parse_strict(data: &[u8]) -> Result<Document> {
        Self::parse_with(data, true, Codestream::parse_with)
    }

    /// Parses a JPX file for its compositing layer `layer`, which the document then renders
    /// as it renders a file's first; layer 0 of any other file is the file.
    pub fn parse_layer(data: &[u8], layer: usize) -> Result<Document> {
        if !jp2::is_jp2(data) {
            return match layer {
                0 => Self::parse(data),
                _ => Err(Error::invalid("layer", "a raw codestream has one image")),
            };
        }
        let mut file = Jp2::parse(data)?;
        if layer >= file.layers.len() {
            return Err(Error::invalid(
                "layer",
                format!("no layer {layer} of {}", file.layers.len()),
            ));
        }
        // A layer without a registration box uses the codestream of its own index, which
        // it would lose by moving to the front.
        let own = file.layers[layer].codestreams(layer);
        file.layers.swap(0, layer);
        let first = &mut file.layers[0];
        if first.registration.as_ref().is_none_or(|r| r.is_empty()) {
            let one = |&c: &u16| jp2::Registration {
                codestream: c,
                scale: (1, 1),
                offset: (0, 0),
            };
            first.registration = Some(jp2::Registrations::new(
                (1, 1),
                own.iter().map(one).collect(),
            ));
        }
        Self::with_file(data, file, false, Codestream::parse_with)
    }

    /// Codestream `index` of a JP2-family file, as a raw codestream: its components without
    /// the file's colour, palette or channel boxes.
    pub fn parse_codestream(data: &[u8], index: usize) -> Result<Document> {
        if !jp2::is_jp2(data) {
            return match index {
                0 => Self::parse(data),
                _ => Err(Error::invalid("codestream", "a raw codestream has one")),
            };
        }
        let file = Jp2::parse(data)?;
        if index >= file.codestreams.len() {
            return Err(Error::invalid(
                "codestream",
                format!("no codestream {index} of {}", file.codestreams.len()),
            ));
        }
        let bytes = stream_bytes(data, &file, index)?.into_owned();
        Ok(Document {
            jp2: None,
            codestream: Codestream::parse(&bytes)?,
            codestream_offset: 0,
            assembled: Some(bytes),
        })
    }

    fn parse_with(
        data: &[u8],
        strict: bool,
        parse_codestream: ParseCodestream,
    ) -> Result<Document> {
        if jp2::is_jp2(data) {
            return Self::with_file(data, Jp2::parse(data)?, strict, parse_codestream);
        }
        Ok(Document {
            jp2: None,
            codestream: parse_codestream(data, strict)?,
            codestream_offset: 0,
            assembled: None,
        })
    }

    fn with_file(
        data: &[u8],
        file: Jp2,
        strict: bool,
        parse_codestream: ParseCodestream,
    ) -> Result<Document> {
        {
            let index = file.layers[0].codestreams(0)[0] as usize;
            let bytes = stream_bytes(data, &file, index)?;
            let codestream = parse_codestream(&bytes, strict)?;
            let (codestream_offset, assembled) = match (bytes, &file.codestreams[index]) {
                (Cow::Borrowed(_), Stream::Box(r)) => (r.start, None),
                (b, _) => (0, Some(b.into_owned())),
            };
            Ok(Document {
                jp2: Some(file),
                codestream,
                codestream_offset,
                assembled,
            })
        }
    }

    /// This document as if its codestream ended after `bytes` bytes, the way a decoder sees a
    /// stream cut at a rate: everything past the cut is dropped as damage.
    pub fn truncated(&self, file: &[u8], bytes: usize) -> Result<Document> {
        let data = self.codestream_bytes(file);
        let cut = data[..bytes.min(data.len())].to_vec();
        Ok(Document {
            jp2: self.jp2.clone(),
            codestream: Codestream::parse(&cut)?,
            codestream_offset: 0,
            assembled: Some(cut),
        })
    }

    /// Damage a decode of this file skips: bad tile-parts, then bad packets and tiles.
    pub fn warnings(&self, file: &[u8]) -> Vec<Error> {
        let cs = &self.codestream;
        let data = self.codestream_bytes(file);
        let mut tiles: Vec<u32> = cs.tile_parts.iter().map(|p| p.tile as u32).collect();
        tiles.sort_unstable();
        tiles.dedup();
        let mut out = cs.warnings.clone();
        for t in tiles {
            match decode::t2::read_tile(cs, data, t) {
                Ok(tile) => out.extend(tile.warnings),
                Err(e) => out.push(e),
            }
        }
        out
    }

    /// Codestream bytes of `file`, the buffer this document was parsed from.
    pub fn codestream_bytes<'a>(&'a self, file: &'a [u8]) -> &'a [u8] {
        match &self.assembled {
            Some(v) => v,
            None => &file[self.codestream_offset..],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal() -> Vec<u8> {
        let mut v = vec![0xFF, 0x4F];
        v.extend([0xFF, 0x51, 0x00, 41, 0x00, 0x00]);
        for x in [8u32, 8, 0, 0, 8, 8, 0, 0] {
            v.extend(x.to_be_bytes());
        }
        v.extend([0x00, 0x01, 0x07, 0x01, 0x01]);
        v.extend([
            0xFF, 0x52, 0x00, 12, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x04, 0x04, 0x00, 0x01,
        ]);
        v.extend([0xFF, 0x5C, 0x00, 4, 0x40, 0x40]);
        v.extend([
            0xFF, 0x90, 0x00, 10, 0x00, 0x00, 0x00, 0x00, 0x00, 15, 0x00, 0x01,
        ]);
        v.extend([0xFF, 0x93, 0x00]);
        v.extend([0xFF, 0xD9]);
        v
    }

    #[test]
    fn parses_minimal_codestream() {
        let cs = Codestream::parse(&minimal()).unwrap();
        assert_eq!((cs.siz.width, cs.siz.height), (8, 8));
        assert_eq!(cs.tile_parts.len(), 1);
        assert_eq!(cs.tile_parts[0].data.len(), 1);
        assert!(cs.has_eoc);
    }

    #[test]
    fn every_truncation_fails_cleanly() {
        let full = minimal();
        for n in 0..full.len() - 2 {
            assert!(
                Codestream::parse_strict(&full[..n]).is_err(),
                "prefix of {n} bytes parsed"
            );
        }
    }

    #[test]
    fn rejects_missing_soc() {
        let mut v = minimal();
        v[1] = 0x50;
        assert!(matches!(
            Codestream::parse(&v),
            Err(Error::BadMarker {
                expected: "SOC",
                ..
            })
        ));
    }

    fn bx(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut v = ((body.len() + 8) as u32).to_be_bytes().to_vec();
        v.extend_from_slice(kind);
        v.extend_from_slice(body);
        v
    }

    fn jpx(dr: u16) -> Vec<u8> {
        let cs = minimal();
        let mut f = jp2::SIGNATURE.to_vec();
        f.extend(bx(b"ftyp", b"jpx \0\0\0\0jpx jp2 "));
        f.extend(bx(b"rreq", &[1, 0xFF, 0xFF, 0, 1, 0, 5, 0x80, 0, 0]));
        let ihdr = vec![0, 0, 0, 8, 0, 0, 0, 8, 0, 1, 7, 7, 0, 0];
        let mut h = bx(b"ihdr", &ihdr);
        h.extend(bx(b"colr", &[1, 0, 0, 0, 0, 0, 17]));
        let resc = [0, 100, 0, 1, 0, 200, 0, 1, 0, 1];
        h.extend(bx(b"res ", &bx(b"resc", &resc)));
        f.extend(bx(b"jp2h", &h));
        let mut pclr = vec![1, 0, 3, 7, 7, 7];
        for e in 0..256u32 {
            pclr.extend([e as u8, 255 - e as u8, (e / 2) as u8]);
        }
        let mut ch = bx(b"pclr", &pclr);
        ch.extend(bx(b"cmap", &[0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 2]));
        f.extend(bx(b"jpch", &ch));
        let mut lh = bx(b"cgrp", &bx(b"colr", &[1, 0, 0, 0, 0, 0, 16]));
        lh.extend(bx(
            b"cdef",
            &[0, 3, 0, 0, 0, 0, 0, 3, 0, 1, 0, 0, 0, 2, 0, 2, 0, 0, 0, 1],
        ));
        f.extend(bx(b"jplh", &lh));
        f.extend(bx(b"xml ", b"<a/>"));
        let mut asoc = bx(b"lbl ", b"hello");
        asoc.extend(bx(b"nlst", &[0, 0, 0, 1, 0, 0, 0, 2]));
        f.extend(bx(b"asoc", &asoc));
        let mut uinf = bx(b"ulst", &[[0, 1].as_slice(), &[7; 16]].concat());
        uinf.extend(bx(b"url ", b"\0\0\0\0http://x\0"));
        f.extend(bx(b"uinf", &uinf));
        f.extend(bx(b"uuid", &[9; 20]));
        if dr != 0 {
            f.extend(bx(
                b"dtbl",
                &[
                    [0, 1].as_slice(),
                    &bx(b"url ", b"\0\0\0\0http://example.com/a.j2c\0"),
                ]
                .concat(),
            ));
        }
        let start = (f.len() + 46 + 8) as u64;
        let split = 20u64;
        let mut flst = vec![0, 2];
        for (off, len) in [(start, split), (start + split, cs.len() as u64 - split)] {
            flst.extend(off.to_be_bytes());
            flst.extend((len as u32).to_be_bytes());
            flst.extend(dr.to_be_bytes());
        }
        f.extend(bx(b"ftbl", &bx(b"flst", &flst)));
        f.extend(bx(b"mdat", &cs));
        f
    }

    #[test]
    fn jpx_fragments_palette_and_channels_render() {
        let f = jpx(0);
        let doc = Document::parse(&f).unwrap();
        assert!(doc.assembled.is_some());
        let r = doc.render(&f).unwrap();
        assert_eq!((r.width, r.height, r.space.clone()), (8, 8, Space::Srgb));
        let px: Vec<i32> = r.image.components.iter().map(|c| c.data[0]).collect();
        assert_eq!(px, [64, 127, 128]);
        let jp2 = doc.jp2.unwrap();
        assert_eq!(jp2.requirements.unwrap().standard, [5]);
        assert_eq!(jp2.layers[0].capture.unwrap().per_metre(), (2000.0, 100.0));
        assert_eq!(jp2.metadata.len(), 4);
        assert_eq!(jp2.metadata[0], jp2::Meta::Xml("<a/>".into()));
        assert_eq!(
            jp2.metadata[1],
            jp2::Meta::Association(vec![
                jp2::Meta::Label("hello".into()),
                jp2::Meta::Numbers(vec![1, 2])
            ])
        );
        assert_eq!(
            jp2.metadata[2],
            jp2::Meta::UuidInfo {
                ids: vec![[7; 16]],
                url: "http://x".into()
            }
        );
    }

    #[test]
    fn external_fragments_are_unsupported() {
        let f = jpx(1);
        assert!(matches!(
            Document::parse(&f),
            Err(Error::Unsupported { .. })
        ));
        let jp2 = Jp2::parse(&f).unwrap();
        assert!(matches!(
            jp2.codestreams.as_slice(),
            [Stream::External(p)] if p.iter().any(|f| f.0.as_deref() == Some("http://example.com/a.j2c"))
        ));
    }

    #[test]
    fn mutated_jpx_never_panics() {
        let original = jpx(0);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20000 {
            let mut f = original.clone();
            for _ in 0..1 + seed % 4 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let i = (seed % (f.len() - minimal().len()) as u64) as usize;
                f[i] = (seed >> 32) as u8;
            }
            if let Ok(doc) = Document::parse(&f) {
                let _ = doc.render(&f);
            }
        }
    }
}
