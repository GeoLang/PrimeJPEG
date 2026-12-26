use std::fs::File;
use std::io::Read;
use std::ops::{Deref, Range};
use std::path::Path;
#[cfg(not(target_family = "wasm"))]
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::sync::{Arc, RwLock};

#[derive(Debug)]
pub struct Source {
    repr: Repr,
    done: AtomicUsize,
}

#[derive(Debug)]
enum Repr {
    Owned(Vec<u8>),
    #[cfg(not(target_family = "wasm"))]
    Mapped(Arc<Map>),
}

const CHUNK: usize = 1 << 20;

#[cfg(not(target_family = "wasm"))]
#[derive(Debug)]
struct Map {
    map: memmap2::Mmap,
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    file: File,
    held: Box<[AtomicU32]>,
    #[cfg_attr(not(unix), allow(dead_code))]
    is_read_ahead_off: AtomicBool,
}

#[cfg(not(target_family = "wasm"))]
static MAPS: RwLock<Vec<Arc<Map>>> = RwLock::new(Vec::new());

#[cfg(not(target_family = "wasm"))]
static LIVE: AtomicUsize = AtomicUsize::new(0);

#[cfg(not(target_family = "wasm"))]
impl Map {
    fn drop_chunks(&self, at: Range<usize>) {
        let from = at.start * CHUNK;
        let len = (at.end * CHUNK).min(self.map.len()).saturating_sub(from);
        self.forget(from, len);
    }

    fn forget(&self, from: usize, len: usize) {
        if len == 0 {
            return;
        }
        // Advice to drop pages of a file leaves them counted to the process on macOS; the
        // same part of the file mapped again over them is not, until it is read.
        #[cfg(target_vendor = "apple")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: the range lies inside the mapping, starts on a page, and is mapped again
            // read-only and shared from the same place in the same file, so every read of it
            // sees the bytes it saw before.
            unsafe {
                libc::mmap(
                    self.map.as_ptr().add(from) as *mut libc::c_void,
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    self.file.as_raw_fd(),
                    from as libc::off_t,
                )
            };
        }
        #[cfg(all(unix, not(target_vendor = "apple")))]
        // Linux 7.0 and 7.1 give other memory's bytes after one call that covers 2 MiB of dropped pages.
        for at in (from..from + len).step_by(CHUNK) {
            let bytes = CHUNK.min(from + len - at);
            // SAFETY: the mapping is shared and read-only, so pages dropped from it come back
            // from the file with the same bytes.
            let _ = unsafe {
                self.map
                    .unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, at, bytes)
            };
        }
        #[cfg(not(unix))]
        let _ = from;
    }
}

#[cfg(not(target_family = "wasm"))]
fn map_of(part: &[u8]) -> Option<Arc<Map>> {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let maps = MAPS.read().unwrap_or_else(|e| e.into_inner());
    let includes_part = |m: &&Arc<Map>| {
        let (w, p) = (m.map.as_ptr_range(), part.as_ptr_range());
        w.start <= p.start && p.end <= w.end
    };
    maps.iter().find(includes_part).cloned()
}

#[cfg(not(target_family = "wasm"))]
fn chunks(
    file: &[u8],
    spans: impl Iterator<Item = Range<usize>>,
    mut then: impl FnMut(&Map, Range<usize>),
) {
    let Some(m) = map_of(file) else {
        return;
    };
    let base = file.as_ptr() as usize - m.map.as_ptr() as usize;
    for s in spans.filter(|s| !s.is_empty() && s.end <= file.len()) {
        then(&m, (base + s.start) / CHUNK..(base + s.end - 1) / CHUNK + 1);
    }
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn mapped_file(part: &[u8]) -> Option<(File, u64)> {
    let m = map_of(part)?;
    let file = m.file.try_clone().ok()?;
    Some((
        file,
        (part.as_ptr() as usize - m.map.as_ptr() as usize) as u64,
    ))
}

#[cfg(target_family = "wasm")]
pub(crate) fn mapped_file(_part: &[u8]) -> Option<(File, u64)> {
    None
}

pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < buf.len() {
            let n = std::os::windows::fs::FileExt::seek_read(
                file,
                &mut buf[done..],
                offset + done as u64,
            )?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

#[cfg(not(target_family = "wasm"))]
const RUN_GAP: usize = 16 << 10;

#[cfg(not(target_family = "wasm"))]
const RUN_PIECE: usize = 1 << 20;

#[cfg(not(target_family = "wasm"))]
pub(crate) struct Fetch {
    file: File,
    base: u64,
    buffer: memmap2::MmapMut,
}

#[cfg(not(target_family = "wasm"))]
impl Fetch {
    pub(crate) fn over(data: &[u8]) -> std::io::Result<Option<Fetch>> {
        let Some((file, base)) = mapped_file(data) else {
            return Ok(None);
        };
        // linux and windows use no memory for anonymous pages that are never written
        let buffer = memmap2::MmapMut::map_anon(data.len())?;
        Ok(Some(Fetch { file, base, buffer }))
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buffer
    }

    #[cfg_attr(any(not(unix), target_vendor = "apple"), allow(unused_variables))]
    pub(crate) fn forget(&mut self, span: Range<usize>) {
        #[cfg(all(unix, not(target_vendor = "apple")))]
        // SAFETY: linux gives zeros for dropped anonymous pages, and `&mut self` means no slice
        // of the buffer is in use.
        let _ = unsafe {
            self.buffer.unchecked_advise_range(
                memmap2::UncheckedAdvice::DontNeed,
                span.start,
                span.len(),
            )
        };
    }

    pub(crate) fn fill(&mut self, spans: Vec<Range<usize>>) -> std::io::Result<()> {
        use rayon::prelude::*;
        let len = self.buffer.len();
        let mut spans: Vec<Range<usize>> = spans
            .into_iter()
            .map(|s| s.start.min(len)..s.end.min(len))
            .filter(|s| !s.is_empty())
            .collect();
        spans.sort_by_key(|s| s.start);
        let mut runs: Vec<Range<usize>> = Vec::new();
        for span in spans {
            match runs.last_mut() {
                Some(run) if span.start <= run.end + RUN_GAP => run.end = run.end.max(span.end),
                _ => runs.push(span),
            }
        }
        let mut pieces: Vec<(usize, &mut [u8])> = Vec::new();
        let mut rest: &mut [u8] = &mut self.buffer[..];
        let mut at = 0;
        for run in runs {
            let mut start = run.start;
            while start < run.end {
                let end = (start + RUN_PIECE).min(run.end);
                let (_, tail) = std::mem::take(&mut rest).split_at_mut(start - at);
                let (piece, tail) = tail.split_at_mut(end - start);
                pieces.push((start, piece));
                rest = tail;
                (at, start) = (end, end);
            }
        }
        let (file, base) = (&self.file, self.base);
        pieces
            .into_par_iter()
            .try_for_each(|(start, piece)| read_exact_at(file, piece, base + start as u64))
    }
}

#[cfg(target_family = "wasm")]
pub(crate) enum Fetch {}

#[cfg(target_family = "wasm")]
impl Fetch {
    pub(crate) fn over(_data: &[u8]) -> std::io::Result<Option<Fetch>> {
        Ok(None)
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        match *self {}
    }

    pub(crate) fn forget(&mut self, _span: Range<usize>) {
        match *self {}
    }

    pub(crate) fn fill(&mut self, _spans: Vec<Range<usize>>) -> std::io::Result<()> {
        match *self {}
    }
}

#[cfg_attr(target_family = "wasm", allow(unused_variables))]
pub(crate) fn retain(file: &[u8], spans: impl Iterator<Item = Range<usize>>) {
    #[cfg(not(target_family = "wasm"))]
    chunks(file, spans, |m, at| {
        for c in &m.held[at] {
            c.fetch_add(1, Ordering::Relaxed);
        }
    });
}

#[cfg_attr(target_family = "wasm", allow(unused_variables))]
pub(crate) fn release(file: &[u8], spans: impl Iterator<Item = Range<usize>>) {
    #[cfg(not(target_family = "wasm"))]
    chunks(file, spans, |m, at| {
        for i in at {
            let c = &m.held[i];
            let mut n = c.load(Ordering::Relaxed);
            // Never below zero, whatever was counted.
            while n > 0 {
                match c.compare_exchange_weak(n, n - 1, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => break,
                    Err(now) => n = now,
                }
            }
            if n == 1 {
                m.drop_chunks(i..i + 1);
            }
        }
    });
}

#[cfg_attr(target_family = "wasm", allow(unused_variables))]
pub(crate) fn discard(file: &[u8], span: Range<usize>) {
    #[cfg(not(target_family = "wasm"))]
    chunks(file, std::iter::once(span.clone()), |m, _| {
        let base = file.as_ptr() as usize - m.map.as_ptr() as usize;
        m.drop_chunks((base + span.start).div_ceil(CHUNK)..(base + span.end) / CHUNK);
    });
}

// btrfs reads 4 MiB of a file for one access to a mapped page
pub(crate) const READ_AHEAD: usize = 4 << 20;

#[cfg_attr(not(unix), allow(unused_variables))]
pub(crate) fn request_spans(file: &[u8], spans: impl Iterator<Item = Range<usize>>) {
    #[cfg(unix)]
    if let Some(m) = map_of(file) {
        m.is_read_ahead_off.store(true, Ordering::Relaxed);
        // linux without this advice reads the bytes around a mapped page too
        let _ = m.map.advise(memmap2::Advice::Random);
        let base = file.as_ptr() as usize - m.map.as_ptr() as usize;
        for span in spans {
            let start = base + span.start;
            let _ = m
                .map
                .advise_range(memmap2::Advice::WillNeed, start, span.len());
        }
    }
}

#[cfg_attr(not(unix), allow(unused_variables))]
pub(crate) fn read_ahead(file: &[u8]) {
    #[cfg(unix)]
    if let Some(m) = map_of(file)
        && m.is_read_ahead_off.swap(false, Ordering::Relaxed)
    {
        let _ = m.map.advise(memmap2::Advice::Normal);
    }
}

#[derive(Default)]
pub(crate) struct Behind {
    mark: usize,
}

impl Behind {
    pub(crate) fn reach(&mut self, file: &[u8], pos: usize) {
        if pos >= self.mark + 2 * CHUNK {
            discard(file, self.mark..pos);
            // The chunk `pos` is in has bytes still to come.
            self.mark = pos - CHUNK;
        }
    }
}

impl Source {
    fn new(repr: Repr) -> Source {
        Source {
            repr,
            done: AtomicUsize::new(0),
        }
    }

    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Source> {
        let mut file = File::open(path)?;
        #[cfg(not(target_family = "wasm"))]
        // SAFETY: the mapping is read-only. A file that another process cuts short while it
        // is mapped faults on a read, as under any mapped reader.
        if let Ok(map) = unsafe { memmap2::Mmap::map(&file) } {
            let held = (0..map.len() / CHUNK + 1).map(|_| AtomicU32::new(0));
            let map = Arc::new(Map {
                map,
                file,
                held: held.collect(),
                is_read_ahead_off: AtomicBool::new(false),
            });
            MAPS.write()
                .unwrap_or_else(|e| e.into_inner())
                .push(map.clone());
            LIVE.fetch_add(1, Ordering::Relaxed);
            return Ok(Source::new(Repr::Mapped(map)));
        }
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;
        Ok(Source::new(Repr::Owned(data)))
    }

    pub(crate) fn restart(&self) {
        self.done.store(0, Ordering::Relaxed);
    }

    pub fn consume(&self, upto: usize) {
        const STEP: usize = 1 << 20;
        let to = upto / STEP * STEP;
        let done = self.done.fetch_max(to, Ordering::Relaxed);
        #[cfg(not(target_family = "wasm"))]
        if let (true, Repr::Mapped(m)) = (to > done, &self.repr) {
            m.forget(done, to - done);
        }
        #[cfg(target_family = "wasm")]
        let _ = done;
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if let Repr::Mapped(m) = &self.repr {
            MAPS.write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|x| !Arc::ptr_eq(x, m));
            LIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl From<Vec<u8>> for Source {
    fn from(data: Vec<u8>) -> Source {
        Source::new(Repr::Owned(data))
    }
}

impl Deref for Source {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match &self.repr {
            Repr::Owned(v) => v,
            #[cfg(not(target_family = "wasm"))]
            Repr::Mapped(m) => &m.map,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_and_read_bytes_match() {
        let path = std::env::temp_dir().join(format!("pj-source-{}", std::process::id()));
        let big: Vec<u8> = (0..3 << 20).map(|i| (i % 251) as u8).collect();
        for data in [Vec::new(), b"\xff\x4f\xff\x51".to_vec(), big] {
            std::fs::write(&path, &data).unwrap();
            let s = Source::open(&path).unwrap();
            s.consume(data.len());
            assert_eq!(&*s, &data[..]);
            assert_eq!(&*Source::from(data.clone()), &data[..]);
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn released_bytes_read_the_same_again() {
        let path = std::env::temp_dir().join(format!("pj-source-held-{}", std::process::id()));
        let data: Vec<u8> = (0..5 * CHUNK + 77).map(|i| (i % 241) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let s = Source::open(&path).unwrap();
        let file = &s[10..];
        let spans = || {
            [
                0..CHUNK / 2,
                CHUNK / 3..3 * CHUNK,
                4 * CHUNK..5 * CHUNK + 60,
            ]
            .into_iter()
        };
        retain(file, spans());
        retain(file, spans().take(1));
        release(file, spans());
        #[cfg(not(target_family = "wasm"))]
        if let Repr::Mapped(m) = &s.repr {
            let held: Vec<u32> = m.held.iter().map(|c| c.load(Ordering::Relaxed)).collect();
            assert_eq!(held, [1, 0, 0, 0, 0, 0]);
        }
        release(file, spans());
        discard(file, 0..file.len());
        assert_eq!(&*s, &data[..]);
        // Bytes of no source are left alone.
        let own = data.clone();
        retain(&own, spans());
        release(&own, spans());
        discard(&own, 0..own.len());
        assert_eq!(own, data);
        drop(s);
        std::fs::remove_file(&path).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bytes_dropped_again_all_at_once_read_the_same() {
        const THREADS: usize = 4;
        let path = std::env::temp_dir().join(format!("pj-source-again-{}", std::process::id()));
        let data: Vec<u8> = (0..5 * CHUNK + 77).map(|i| (i % 241 + 1) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let source = Source::open(&path).unwrap();
        for round in 0..2000 {
            std::thread::scope(|scope| {
                for thread in 0..THREADS {
                    let (source, data) = (&source, &data);
                    scope.spawn(move || {
                        for at in (thread * 4096..data.len()).step_by(THREADS * 4096) {
                            let bytes = at..(at + 4096).min(data.len());
                            let same = source[bytes.clone()] == data[bytes];
                            assert!(same, "round {round}, byte {at}");
                        }
                        std::hint::black_box(vec![0xA5u8; 4 * CHUNK]);
                    });
                }
            });
            for at in (0..data.len()).step_by(CHUNK) {
                discard(&source, at..data.len().min(at + CHUNK));
            }
            discard(&source, 0..data.len());
        }
        drop(source);
        std::fs::remove_file(&path).unwrap();
    }
}
