//! Code-block rows to synthesis lines.

use super::dwt::{Bands, Chain, Fast, Rows, interleave_row};
use super::fixed;
use super::geom::{Band, Rect, Resolution};
use super::image::{BandDecode, BlockDecode, Coding, Plan, band_blocks, block_decode, folded};
use super::out::Coef;
use super::t2::{CodeBlock, Segment, TileComponent};
use super::{ht, t1};
use crate::io::source;
use crate::sched::lock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) fn clip<E: Copy + Default>(
    cb: &CodeBlock,
    band: Rect,
    rows: &Rows<E>,
    (ox, oy): (usize, usize),
    decode: impl Fn(&Rows<E>, (usize, usize)),
) {
    let r = cb.rect.intersect(&band);
    if r == cb.rect {
        let at = (
            ox + (r.x0 - band.x0) as usize,
            oy + (r.y0 - band.y0) as usize,
        );
        return decode(rows, at);
    }
    let bw = cb.rect.width() as usize;
    let mut tmp = vec![E::default(); bw * cb.rect.height() as usize];
    decode(&Rows::new(&mut tmp, bw), (0, 0));
    let (sx, n) = ((r.x0 - cb.rect.x0) as usize, r.width() as usize);
    let dx = ox + (r.x0 - band.x0) as usize;
    for y in r.y0..r.y1 {
        let src = (y - cb.rect.y0) as usize * bw + sx;
        let dst = rows.segment(dx, oy + (y - band.y0) as usize, n);
        dst.copy_from_slice(&tmp[src..src + n]);
    }
}

pub(super) fn emit<E: Copy>(
    tc: &TileComponent,
    cb: &CodeBlock,
    d: &BandDecode,
    planes: u32,
    rows: &Rows<E>,
    (x0, y0): (usize, usize),
    conv: impl Fn(u64, bool) -> E,
) -> u64 {
    let style = tc.coding.block_style;
    let bw = cb.rect.width() as usize;
    let bh = cb.rect.height() as usize;
    let row = |y: usize| rows.segment(x0, y0 + y, bw);
    joined(cb, d.bytes, |segs| {
        if cb.ht.unwrap_or(style.ht()) {
            let causal = style.vertical_causal();
            return ht::with_decoded(bw, bh, causal, planes, segs, |p| {
                super::simd::wide(
                    #[inline(always)]
                    || p.emit(row, conv),
                )
            });
        }
        t1::with_decoded(
            bw,
            bh,
            d.band.orientation,
            style,
            tc.coding.bypass_start(),
            planes,
            segs,
            |p| {
                super::simd::wide(
                    #[inline(always)]
                    || p.emit(row, conv),
                )
            },
        )
    })
}

thread_local! {
    static JOINED: std::cell::RefCell<[Vec<Segment>; 2]> = std::cell::RefCell::default();
}

fn gather<'s>(j: &'s mut Vec<Segment>, cb: &'s CodeBlock, bytes: &[u8]) -> &'s [Segment] {
    if cb.spans.is_empty() {
        return &cb.segments;
    }
    let n = cb
        .spans
        .iter()
        .map(|s| s.seg as usize + 1)
        .max()
        .unwrap_or(0);
    if j.len() < n {
        j.resize_with(n, Segment::default);
    }
    for d in &mut j[..n] {
        d.passes = 0;
        d.data.clear();
    }
    for s in &cb.spans {
        let d = &mut j[s.seg as usize];
        d.passes += s.passes as u32;
        d.data.extend_from_slice(&bytes[s.range()]);
    }
    &j[..n]
}

pub(super) fn joined<R>(cb: &CodeBlock, bytes: &[u8], then: impl FnOnce(&[Segment]) -> R) -> R {
    if cb.spans.is_empty() {
        return then(&cb.segments);
    }
    JOINED.with(|j| then(gather(&mut j.borrow_mut()[0], cb, bytes)))
}

trait Raw: Copy + Default + Send + Sync {
    const BITS: u32;
    fn pack(v: u64, neg: bool) -> Self;
    fn unpack(self) -> (u64, bool);
}

macro_rules! raw {
    ($($t:ty),*) => {$(
        impl Raw for $t {
            const BITS: u32 = <$t>::BITS - 1;
            fn pack(v: u64, neg: bool) -> Self {
                let v = v as $t;
                if neg { v.wrapping_neg() } else { v }
            }
            #[inline(always)]
            fn unpack(self) -> (u64, bool) {
                (self.unsigned_abs() as u64, self < 0)
            }
        }
    )*};
}

raw!(i16, i32, i64);

#[inline(always)]
fn word<S: Raw>(w: u32) -> S {
    S::pack((w << 1 >> 1) as u64, w >> 31 != 0)
}

/// Rows of one block row of a band: synthesis samples (`Ready`), or signed raw words that
/// still need dequantising.
enum Packed<T> {
    Zero,
    Ready(Vec<T>),
    S(Vec<i16>),
    M(Vec<i32>),
    L(Vec<i64>),
}

/// `n` samples for code-blocks to write: `v` as it is when it has that many, else new and
/// zero, which the allocator can hand over as pages nothing has touched yet.
fn sized<S: Copy + Default>(v: Option<Vec<S>>, n: usize) -> Vec<S> {
    match v {
        Some(v) if v.len() == n => v,
        _ => vec![S::default(); n],
    }
}

impl<T: Coef> Packed<T> {
    /// Rows of `n` samples for the code-blocks to write.
    fn new(ready: bool, bits: u32, n: usize, spare: Option<Self>) -> Self {
        match (ready, bits, spare) {
            (true, _, Some(Packed::Ready(v))) => Packed::Ready(sized(Some(v), n)),
            (true, _, _) => Packed::Ready(sized(None, n)),
            (_, ..=15, Some(Packed::S(v))) => Packed::S(sized(Some(v), n)),
            (_, ..=15, _) => Packed::S(sized(None, n)),
            (_, ..=31, Some(Packed::M(v))) => Packed::M(sized(Some(v), n)),
            (_, ..=31, _) => Packed::M(sized(None, n)),
            (_, _, Some(Packed::L(v))) => Packed::L(sized(Some(v), n)),
            _ => Packed::L(sized(None, n)),
        }
    }

    /// Leaves in place a copy of the samples from `at` on, and returns the rows as they
    /// were for another block row to be decoded into.
    fn keep_from(&mut self, at: usize) -> Self {
        fn cut<S: Copy>(v: &mut Vec<S>, at: usize) -> Vec<S> {
            let tail = v[at..].to_vec();
            std::mem::replace(v, tail)
        }
        match self {
            Packed::Zero => Packed::Zero,
            Packed::Ready(v) => Packed::Ready(cut(v, at)),
            Packed::S(v) => Packed::S(cut(v, at)),
            Packed::M(v) => Packed::M(cut(v, at)),
            Packed::L(v) => Packed::L(cut(v, at)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Packed::Zero => 0,
            Packed::Ready(v) => v.len(),
            Packed::S(v) => v.len(),
            Packed::M(v) => v.len(),
            Packed::L(v) => v.len(),
        }
    }

    #[inline(always)]
    fn unpack(&self, at: usize, dst: &mut [T], bd: &BlockDecode) -> bool {
        match self {
            Packed::Ready(v) => dst.copy_from_slice(&v[at..at + dst.len()]),
            _ => return self.dequantise(at, dst, bd),
        }
        false
    }

    /// Raw words dequantised into samples of any type; nothing of rows that are ready.
    #[inline(always)]
    fn dequantise<U: Coef>(&self, at: usize, dst: &mut [U], bd: &BlockDecode) -> bool {
        #[inline(always)]
        fn run<S: Raw, U>(src: &[S], dst: &mut [U], conv: impl Fn(u64, bool) -> U) {
            for (d, &s) in dst.iter_mut().zip(src) {
                let (v, neg) = s.unpack();
                *d = conv(v, neg);
            }
        }
        match self {
            Packed::Zero | Packed::Ready(_) => dst.fill(U::default()),
            Packed::S(v) => match U::scale16(&v[at..], dst, bd) {
                Some(zero) => return zero,
                None => run(&v[at..], dst, U::conv(bd)),
            },
            Packed::M(v) => match U::scale32(&v[at..], dst, bd) {
                Some(zero) => return zero,
                None => run(&v[at..], dst, U::conv(bd)),
            },
            Packed::L(v) => run(&v[at..], dst, U::conv(bd)),
        }
        matches!(self, Packed::Zero)
    }
}

#[derive(Clone)]
struct Chunk<T> {
    y0: u32,
    y1: u32,
    data: Arc<OnceLock<Packed<T>>>,
    /// Columns no code-block covers, never written.
    gaps: Vec<(usize, usize)>,
    /// Whether these are the last rows of a block row, kept apart from its buffer.
    cut: bool,
}

/// Code-blocks of one block row of a band; reversible samples are decoded straight into
/// synthesis samples.
pub(super) struct Job<'a, T> {
    k: &'a Coding<'a>,
    band: Band,
    bd: BlockDecode,
    blocks: Arc<[&'a CodeBlock]>,
    range: std::ops::Range<usize>,
    /// Whether the rows hold samples as they are lifted.
    ready: bool,
    /// Rows that earlier jobs are done with, to decode into if they are the right size.
    spare: Spare<T>,
    peak: Arc<AtomicU64>,
    slot: Arc<OnceLock<Packed<T>>>,
}

const PART: usize = 16384;

enum View<T> {
    Zero,
    Ready(Rows<T>),
    S(Rows<i16>),
    M(Rows<i32>),
    L(Rows<i64>),
}

/// Rows of a band's block rows that have been read, for others to be decoded into.
type Spare<T> = Arc<Mutex<Vec<Packed<T>>>>;

struct Whole<'a, T> {
    job: Job<'a, T>,
    /// The rows the parts decode into. The first part to run makes them, so that it is a
    /// thread about to decode that clears and first touches them, not the one thread that
    /// hands the jobs out.
    rows: OnceLock<(Mutex<Packed<T>>, View<T>)>,
    left: AtomicUsize,
    over: AtomicBool,
}

/// Code-blocks of a [`Job`] that decode on their own; the last part to finish publishes the rows.
pub(super) struct Part<'a, T> {
    whole: Arc<Whole<'a, T>>,
    range: std::ops::Range<usize>,
}

impl<'a, T: Coef> Job<'a, T> {
    /// Splits the job into up to `parts` parts of about `PART` samples or more.
    pub(super) fn split(self, parts: usize) -> (usize, impl Iterator<Item = Part<'a, T>>) {
        let (a, len) = (self.range.start, self.range.len());
        let area: usize = self.blocks[self.range.clone()]
            .iter()
            .map(|cb| cb.rect.width() as usize * cb.rect.height() as usize)
            .sum();
        let n = parts.min(area / PART).min(len).max(1);
        let whole = Arc::new(Whole {
            job: self,
            rows: OnceLock::new(),
            left: AtomicUsize::new(n),
            over: AtomicBool::new(false),
        });
        let parts = (0..n).map(move |i| Part {
            whole: whole.clone(),
            range: a + len * i / n..a + len * (i + 1) / n,
        });
        (n, parts)
    }
}

impl<T: Coef> Part<'_, T> {
    /// Samples of the part's code-blocks.
    pub(super) fn area(&self) -> usize {
        self.whole.job.blocks[self.range.clone()]
            .iter()
            .map(|cb| cb.rect.width() as usize * cb.rect.height() as usize)
            .sum()
    }

    pub(super) fn run(self) {
        let w = &*self.whole;
        let job = &w.job;
        let blocks = &job.blocks[self.range];
        let (data, view) = w.rows.get_or_init(|| {
            let r = job.band.rect;
            let (width, size) = (r.width() as usize, r.width() as usize * r.height() as usize);
            let spare = lock(&job.spare).pop();
            let mut data = Packed::new(job.ready, job.bd.mb + 1, size, spare);
            let view = match &mut data {
                Packed::Zero => View::Zero,
                Packed::Ready(v) => View::Ready(Rows::new(v, width)),
                Packed::S(v) => View::S(Rows::new(v, width)),
                Packed::M(v) => View::M(Rows::new(v, width)),
                Packed::L(v) => View::L(Rows::new(v, width)),
            };
            (Mutex::new(data), view)
        });
        let over = match view {
            View::Zero => false,
            View::Ready(r) => {
                job.peak.fetch_max(
                    job.decode(blocks, r, &T::conv(&job.bd), &T::word(&job.bd), &T::words16) >> 1,
                    SeqCst,
                );
                false
            }
            View::S(r) => {
                fn plain(row: &mut [i16]) -> Option<(&mut [i16], u32)> {
                    Some((row, 0))
                }
                job.decode(blocks, r, &i16::pack, &word::<i16>, &plain) >> <i16 as Raw>::BITS != 0
            }
            View::M(r) => {
                job.decode(blocks, r, &i32::pack, &word::<i32>, &|_| None) >> <i32 as Raw>::BITS
                    != 0
            }
            View::L(r) => {
                job.decode(blocks, r, &i64::pack, &word::<i64>, &|_| None) >> <i64 as Raw>::BITS
                    != 0
            }
        };
        if over {
            w.over.store(true, SeqCst);
        }
        if w.left.fetch_sub(1, SeqCst) != 1 {
            return;
        }
        let mut data = std::mem::replace(
            &mut *data.lock().unwrap_or_else(|e| e.into_inner()),
            Packed::Zero,
        );
        if w.over.load(SeqCst) {
            let mut v = sized(None, data.len());
            let rows = Rows::new(&mut v, job.band.rect.width() as usize);
            job.decode(
                &job.blocks[job.range.clone()],
                &rows,
                &i64::pack,
                &word::<i64>,
                &|_| None,
            );
            data = Packed::L(v);
        }
        let _ = job.slot.set(data);
        // The bytes of these blocks are read for good.
        source::release(job.k.bytes, spans(&job.blocks[job.range.clone()]));
    }
}

/// Where the bytes of `blocks` lie in the file.
fn spans<'b>(blocks: &'b [&CodeBlock]) -> impl Iterator<Item = std::ops::Range<usize>> + 'b {
    blocks
        .iter()
        .flat_map(|cb| cb.spans.iter().map(|s| s.range()))
}

impl<T: Coef> Job<'_, T> {
    /// Decodes `blocks` into `rows` through `pack`, or through `plain` where it gives the
    /// rows as 16-bit samples as [`Coef::words16`] does; returns the largest magnitude word
    /// among the samples.
    fn decode<E: Copy + Default>(
        &self,
        blocks: &[&CodeBlock],
        rows: &Rows<E>,
        pack: &impl Fn(u64, bool) -> E,
        word: &impl Fn(u32) -> E,
        plain: &impl Fn(&mut [E]) -> Option<(&mut [i16], u32)>,
    ) -> u64 {
        let (k, band) = (self.k, &self.band);
        let d = k.band(band);
        let style = k.tc.coding.block_style;
        let lone =
            |cb: &CodeBlock| cb.ht.unwrap_or(style.ht()) && cb.rect.width() * cb.rect.height() > 0;
        let (mb, causal) = (self.bd.mb, style.vertical_causal());
        fn block<'s>(cb: &CodeBlock, mb: u32, causal: bool, s: &'s [Segment]) -> ht::Block<'s> {
            let (w, h) = (cb.rect.width() as usize, cb.rect.height() as usize);
            (w, h, causal, mb.saturating_sub(cb.zero_bitplanes), s)
        }
        if ht::runs() {
            let all = std::cell::Cell::new(0u64);
            for cb in blocks.iter().filter(|cb| !lone(cb)) {
                if cb.rect.width() > 0 && cb.rect.height() > 0 {
                    let planes = mb.saturating_sub(cb.zero_bitplanes);
                    clip(cb, band.rect, rows, (0, 0), |rows, at| {
                        all.set(all.get().max(emit(k.tc, cb, &d, planes, rows, at, pack)));
                    });
                }
            }
            ht::with_decoded_run(
                blocks.len(),
                &mut |i, f| {
                    let cb = blocks[i];
                    if lone(cb) {
                        JOINED.with(|j| {
                            let mut joined = j.borrow_mut();
                            f(block(cb, mb, causal, gather(&mut joined[0], cb, d.bytes)))
                        })
                    }
                },
                &mut |i, p| {
                    let cb = blocks[i];
                    clip(cb, band.rect, rows, (0, 0), |rows, (x0, y0)| {
                        let row = |y: usize| rows.segment(x0, y0 + y, cb.rect.width() as usize);
                        let over = super::simd::wide(
                            #[inline(always)]
                            || {
                                p.emit16(|y| plain(row(y)))
                                    .unwrap_or_else(|| p.emit_words(row, pack, word))
                            },
                        );
                        all.set(all.get().max(over));
                    });
                },
            );
            return all.get();
        }
        let mut all = 0;
        for two in blocks.chunks(2) {
            let over = [std::cell::Cell::new(0u64), std::cell::Cell::new(0)];
            match two {
                [a, b] if lone(a) && lone(b) => JOINED.with(|j| {
                    let [x, y] = &mut *j.borrow_mut();
                    let (sa, sb) = (gather(x, a, d.bytes), gather(y, b, d.bytes));
                    let jobs = [block(a, mb, causal, sa), block(b, mb, causal, sb)];
                    ht::with_decoded_pair(jobs, |i, p| {
                        let cb = two[i];
                        clip(cb, band.rect, rows, (0, 0), |rows, (x0, y0)| {
                            let row = |y: usize| rows.segment(x0, y0 + y, cb.rect.width() as usize);
                            over[i].set(super::simd::wide(
                                #[inline(always)]
                                || p.emit_words(row, pack, word),
                            ));
                        });
                    });
                }),
                _ => {
                    for (cb, over) in two.iter().zip(&over) {
                        if cb.rect.width() > 0 && cb.rect.height() > 0 {
                            let planes = mb.saturating_sub(cb.zero_bitplanes);
                            clip(cb, band.rect, rows, (0, 0), |rows, at| {
                                over.set(emit(k.tc, cb, &d, planes, rows, at, pack));
                            });
                        }
                    }
                }
            }
            all = all.max(over[0].get()).max(over[1].get());
        }
        all
    }
}

struct Cache<'a, T> {
    band: Band,
    bd: BlockDecode,
    ready: bool,
    blocks: Arc<[&'a CodeBlock]>,
    peak: Arc<AtomicU64>,
    /// What the thread that plans keeps of the band's rows; lifting reads them through a
    /// [`Seen`] instead.
    fill: Mutex<Fill<T>>,
    spare: Spare<T>,
}

struct Fill<T> {
    next: usize,
    top: u32,
    /// Rows above this one have been read for good.
    done: u32,
    chunks: std::collections::VecDeque<Chunk<T>>,
}

impl<'a, T: Coef> Cache<'a, T> {
    fn new(k: &'a Coding<'a>, r: usize, bi: usize, band: &Band) -> Self {
        let mut blocks: Vec<&CodeBlock> = band_blocks(k.tc, r, bi, band.rect).collect();
        blocks.sort_by_key(|cb| cb.rect.y0);
        // A mapped file keeps the pages of these bytes until the blocks are decoded.
        source::retain(k.bytes, spans(&blocks));
        Cache {
            band: band.clone(),
            bd: block_decode(&k.band(band)),
            ready: k.kernel.reversible(),
            blocks: blocks.into(),
            peak: Default::default(),
            fill: Mutex::new(Fill {
                next: 0,
                top: band.rect.y0,
                done: band.rect.y0,
                chunks: Default::default(),
            }),
            spare: Default::default(),
        }
    }

    /// Columns of the band that none of the blocks of `range` covers.
    fn gaps(&self, range: std::ops::Range<usize>) -> Vec<(usize, usize)> {
        let r = self.band.rect;
        let cols = self.blocks[range]
            .iter()
            .map(|cb| (cb.rect.x0.max(r.x0), cb.rect.x1.min(r.x1)))
            .filter(|(a, b)| a < b);
        let mut gaps = Vec::new();
        let mut walk = |cols: &mut dyn Iterator<Item = (u32, u32)>| {
            let mut at = r.x0;
            for (a, b) in cols.chain([(r.x1, r.x1)]) {
                if a > at {
                    gaps.push(((at - r.x0) as usize, (a - r.x0) as usize));
                }
                at = at.max(b);
            }
        };
        // The blocks of a row mostly come in order across: then they need no sorted copy.
        if cols.clone().is_sorted() {
            walk(&mut cols.clone());
        } else {
            let mut sorted: Vec<(u32, u32)> = cols.collect();
            sorted.sort_unstable();
            walk(&mut sorted.into_iter());
        }
        gaps
    }

    /// Cuts the rows already read off the block row being read, when another is about to
    /// be decoded, and leaves it the buffer: the band then never holds two whole ones.
    fn trim(&self, f: &mut Fill<T>) {
        let (w, done) = (self.band.rect.width() as usize, f.done);
        let Some(c) = f.chunks.front_mut() else {
            return;
        };
        // Once, and worth the copy only when the lesser part of the rows is left.
        if c.cut || done <= c.y0 || 2 * (c.y1.saturating_sub(done)) > c.y1 - c.y0 {
            return;
        }
        let Some(data) = Arc::get_mut(&mut c.data).and_then(OnceLock::get_mut) else {
            return;
        };
        if !matches!(data, Packed::Zero) {
            // One buffer is all the next block row takes.
            let mut spare = lock(&self.spare);
            spare.clear();
            spare.push(data.keep_from((done - c.y0) as usize * w));
            (c.y0, c.cut) = (done, true);
        }
    }

    fn extend(&self, k: &'a Coding<'a>, y1: u32, jobs: &mut Vec<Job<'a, T>>) {
        let f = &mut *lock(&self.fill);
        if f.top < y1 {
            self.trim(f);
        }
        while f.top < y1 {
            let from = f.next;
            let end = match self.blocks.get(from) {
                Some(cb) if cb.rect.y0 <= f.top => {
                    let row = cb.rect.y0;
                    while self.blocks.get(f.next).is_some_and(|b| b.rect.y0 == row) {
                        f.next += 1;
                    }
                    cb.rect.y1.min(self.band.rect.y1)
                }
                // Rows no block covers are one chunk however many batches read them.
                Some(cb) => cb.rect.y0.min(self.band.rect.y1),
                None => self.band.rect.y1.max(y1),
            };
            let slot = Arc::new(OnceLock::new());
            let gaps = match from == f.next {
                true => Vec::new(),
                false => self.gaps(from..f.next),
            };
            f.chunks.push_back(Chunk {
                y0: f.top,
                y1: end,
                data: slot.clone(),
                gaps,
                cut: false,
            });
            if from == f.next {
                let _ = slot.set(Packed::Zero);
                f.top = end;
                continue;
            }
            let mut band = self.band.clone();
            (band.rect.y0, band.rect.y1) = (f.top, end);
            jobs.push(Job {
                k,
                band,
                bd: self.bd,
                blocks: self.blocks.clone(),
                range: from..f.next,
                ready: self.ready,
                spare: self.spare.clone(),
                peak: self.peak.clone(),
                slot,
            });
            f.top = end;
        }
    }

    /// Adds to `out` the chunks that hold rows `y0..y1`, the rows above `y0` being read.
    fn seen(&self, y0: u32, y1: u32, out: &mut Vec<Chunk<T>>) {
        let f = lock(&self.fill);
        let held = f.chunks.iter().skip_while(|c| c.y1 <= y0);
        out.extend(held.take_while(|c| c.y0 < y1).cloned());
    }

    fn row(&self, chunks: &[Chunk<T>], y: u32, x0: usize, dst: &mut [T]) -> bool {
        self.spans(
            chunks,
            y,
            x0,
            dst,
            #[inline(always)]
            |data, at, dst| data.unpack(at, dst, &self.bd),
        )
    }

    /// [`Cache::row`] of a band that is not ready, as samples of any type.
    fn row_as<U: Coef>(&self, chunks: &[Chunk<T>], y: u32, x0: usize, dst: &mut [U]) -> bool {
        self.spans(
            chunks,
            y,
            x0,
            dst,
            #[inline(always)]
            |data, at, dst| data.dequantise(at, dst, &self.bd),
        )
    }

    /// Fills `dst` with samples `x0..` of row `y` through `put`, which takes the spans that
    /// code-blocks cover; returns whether all of it is zero.
    #[inline(always)]
    fn spans<U: Coef>(
        &self,
        chunks: &[Chunk<T>],
        y: u32,
        x0: usize,
        dst: &mut [U],
        put: impl Fn(&Packed<T>, usize, &mut [U]) -> bool,
    ) -> bool {
        let ch = chunks.iter().find(|c| c.y1 > y).expect("decoded row");
        let at = (y - ch.y0) as usize * self.band.rect.width() as usize;
        let data = ch.data.get().expect("decoded row");
        if ch.gaps.is_empty() {
            return super::simd::wide(
                #[inline(always)]
                || put(data, at + x0, dst),
            );
        }
        let x1 = x0 + dst.len();
        let mut x = x0;
        let mut zero = true;
        // Gaps are in column order and apart, so those at either side of the span drop out.
        let from = ch.gaps.partition_point(|g| g.1 <= x0);
        let gaps = ch.gaps[from..].iter().take_while(|g| g.0 < x1);
        for &(a, b) in gaps.chain([&(x1, x1)]) {
            let (a, b) = (a.clamp(x, x1), b.clamp(x, x1));
            if a > x {
                zero &= super::simd::wide(
                    #[inline(always)]
                    || put(data, at + x, &mut dst[x - x0..a - x0]),
                );
            }
            dst[a - x0..b - x0].fill(U::default());
            x = x.max(b);
        }
        zero
    }

    /// Samples `x0..x0 + n` of row `y` of the band where they are held ready as they are.
    fn view<'c>(&self, chunks: &'c [Chunk<T>], y: usize, x0: usize, n: usize) -> Option<&'c [T]> {
        let y = self.band.rect.y0 + y as u32;
        let ch = chunks.iter().find(|c| c.y1 > y).expect("decoded row");
        if ch.gaps.iter().any(|&(a, b)| a < x0 + n && x0 < b) {
            return None;
        }
        let Packed::Ready(v) = ch.data.get().expect("decoded row") else {
            return None;
        };
        let at = (y - ch.y0) as usize * self.band.rect.width() as usize + x0;
        Some(&v[at..at + n])
    }

    fn release(&self, y0: u32) {
        let f = &mut *lock(&self.fill);
        f.done = y0;
        while f.chunks.front().is_some_and(|c| c.y1 <= y0) {
            let c = f.chunks.pop_front().expect("front chunk");
            if c.cut {
                continue;
            }
            lock(&self.spare).extend(
                Arc::try_unwrap(c.data)
                    .ok()
                    .and_then(OnceLock::into_inner)
                    .filter(|p| !matches!(p, Packed::Zero)),
            );
        }
    }
}

pub(super) struct Window {
    pub(super) need: Rect,
    pub(super) res: Vec<Resolution>,
    pub(super) plan: Plan,
}

impl Window {
    /// Area of the lowest band of the plan.
    pub(super) fn base(&self) -> Rect {
        match self.plan.first {
            0 => self.res[0].bands[0].rect,
            r => self.res[r].rect,
        }
    }

    /// Band `bi` of level `q` of the plan; none where the level is split one way.
    pub(super) fn band(&self, q: usize, bi: usize) -> Option<&Band> {
        self.res[self.plan.first + q + 1].bands.get(bi)
    }
}

/// The levels of an irreversible strip that are lifted in 16-bit fixed point.
#[derive(Clone, Copy)]
pub(super) struct Depth {
    /// The first of them; the levels under it are lifted in floating point.
    pub(super) base: usize,
}

pub(super) struct Strip<'a, T> {
    k: &'a Coding<'a>,
    caches: Vec<Cache<'a, T>>,
    /// Whether the steps of the lowest and high-high bands carry the synthesis scaling.
    scaled: bool,
    depth: Option<Depth>,
    /// [`Plan::first`] of the window the strip was made for; windows inside it must agree.
    pub(super) first: usize,
}

impl<'a, T: Coef> Strip<'a, T> {
    /// A strip of `full`; a `fixed` one has its last levels in fixed samples and the levels
    /// under them in 32-bit floats.
    pub(super) fn new(k: &'a Coding<'a>, full: &Window, fixed: bool) -> Self {
        let depth = fixed.then(|| Depth {
            base: full.plan.levels.len().saturating_sub(fixed::LEVELS),
        });
        // Under levels whose low halves are empty, the lowest band is too and has no blocks.
        let mut base = full.res[0].bands[0].clone();
        base.rect = full.base();
        let mut caches = vec![Cache::new(k, 0, 0, &base)];
        for (q, quad) in full.plan.quads.iter().enumerate() {
            let r = full.plan.first + q + 1;
            caches.extend(quad.iter().map(|&bi| match full.band(q, bi) {
                Some(band) => Cache::new(k, r, bi, band),
                // The place of a band a level split one way does not have.
                None => {
                    let mut none = full.res[r].bands[0].clone();
                    none.rect = Rect::default();
                    Cache::new(k, r, bi, &none)
                }
            }));
        }
        let scaled = !k.kernel.reversible();
        if scaled {
            for (i, c) in caches.iter_mut().enumerate() {
                let level = i.saturating_sub(1) / 3;
                c.bd = match depth {
                    Some(d) if level < d.base => folded::<f32>(c.bd, &c.band),
                    Some(_) => fixed::fold(c.bd, &c.band),
                    None => T::fold(c.bd, &c.band),
                };
            }
        }
        Strip {
            k,
            caches,
            scaled,
            depth,
            first: full.plan.first,
        }
    }

    pub(super) fn depth(&self) -> Option<Depth> {
        self.depth
    }

    /// Bytes of band rows the strip holds at a time, at `halves` half block rows of each
    /// band, in the words they are decoded into.
    pub(super) fn bytes(&self, halves: u64) -> u64 {
        let held = |c: &Cache<T>| {
            let r = c.band.rect;
            let word = match (c.ready, c.bd.mb) {
                (true, _) => size_of::<T>(),
                (_, ..=14) => 2,
                (_, ..=30) => 4,
                _ => 8,
            };
            r.width() as u64 * (r.height() as u64).min(1 << c.band.cb_h) * word as u64
        };
        self.caches.iter().map(held).sum::<u64>() * halves / 2
    }

    /// Rows of each band that batch `i` has read: of the levels under `low`'s count through
    /// `low`, of the rest through `chain`.
    pub(super) fn reads(
        low: Option<&Chain<f32>>,
        chain: &Chain<T>,
        full: &Window,
        i: usize,
    ) -> Vec<u32> {
        let n = full.plan.levels.len();
        let base = low.map_or(0, |_| n - chain.levels());
        let mut rows = Vec::with_capacity(1 + 3 * n);
        rows.push(0);
        for k in 0..n {
            let [lo, hi] = match low {
                Some(low) if k < base => low.reads(i, k),
                _ => chain.reads(i, k - base),
            };
            if k == 0 {
                rows[0] = (full.plan.crops[0].1 + lo) as u32;
            }
            rows.extend([lo as u32, hi as u32, hi as u32]);
        }
        rows
    }

    pub(super) fn prepare(&self, rows: &[u32], jobs: &mut Vec<Job<'a, T>>) {
        for (c, &n) in self.caches.iter().zip(rows) {
            c.extend(self.k, c.band.rect.y0 + n, jobs);
        }
    }

    /// The chunks that a batch reading rows `rows` of each band reads, after a batch that
    /// read `above` of them.
    pub(super) fn seen(&self, above: Option<&[u32]>, rows: &[u32], seen: &mut Seen<T>) {
        seen.clear();
        for (i, (c, &n)) in self.caches.iter().zip(rows).enumerate() {
            seen.from.push(seen.chunks.len());
            let y0 = c.band.rect.y0;
            c.seen(y0 + above.map_or(0, |a| a[i]), y0 + n, &mut seen.chunks);
        }
        seen.from.push(seen.chunks.len());
    }

    pub(super) fn release(&self, rows: &[u32]) {
        for (c, &n) in self.caches.iter().zip(rows) {
            c.release(c.band.rect.y0 + n);
        }
    }

    /// Column of each band of `w`, a window inside the one this strip was made for, in the
    /// rows this strip holds.
    pub(super) fn offsets(&self, w: &Window) -> Vec<usize> {
        let mut rects = vec![w.base()];
        for (q, quad) in w.plan.quads.iter().enumerate() {
            rects.extend(
                quad.iter()
                    .map(|&bi| w.band(q, bi).map_or(Rect::default(), |b| b.rect)),
            );
        }
        self.caches
            .iter()
            .zip(rects)
            .map(|(c, r)| r.x0.saturating_sub(c.band.rect.x0) as usize)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill(
        &self,
        seen: &Seen<T>,
        full: &Window,
        at: &[usize],
        k: usize,
        b: usize,
        j: usize,
        row: &mut [T],
    ) -> [bool; 2] {
        self.halves(seen, full, at, k, b, j, row, Cache::row)
    }

    /// Loads the halves of a row of level `k` through `put`, which takes a band's cache, a
    /// row of it, the first column and where the samples go.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn halves<U: Coef>(
        &self,
        seen: &Seen<T>,
        full: &Window,
        at: &[usize],
        k: usize,
        b: usize,
        j: usize,
        row: &mut [U],
        put: impl Fn(&Cache<'a, T>, &[Chunk<T>], u32, usize, &mut [U]) -> bool,
    ) -> [bool; 2] {
        let put = |i: usize, y: usize, x0: usize, d: &mut [U]| {
            let c = &self.caches[i];
            d.is_empty() || put(c, seen.of(i), c.band.rect.y0 + y as u32, x0, d)
        };
        let q = 1 + 3 * k;
        let qat = &at[q..];
        let (lo, hi) = row.split_at_mut(full.plan.levels[k].nl);
        if b == 1 {
            return [put(q + 1, j, qat[1], lo), put(q + 2, j, qat[2], hi)];
        }
        let ll = k > 0 || lo.is_empty() || {
            let (cx, cy) = full.plan.crops[0];
            put(0, cy + j, at[0] + cx, lo)
        };
        [ll, put(q, j, qat[0], hi)]
    }
}

/// The chunks of each band of a [`Strip`] that one batch reads, held while it is lifted:
/// whoever plans may take others in and let read ones go meanwhile.
#[derive(Default)]
pub(super) struct Seen<T> {
    chunks: Vec<Chunk<T>>,
    /// Where each band's chunks start, and an end.
    from: Vec<usize>,
}

impl<T> Seen<T> {
    fn of(&self, band: usize) -> &[Chunk<T>] {
        &self.chunks[self.from[band]..self.from[band + 1]]
    }

    /// Lets the chunks go.
    pub(super) fn clear(&mut self) {
        self.chunks.clear();
        self.from.clear();
    }

    /// Whether all the rows are decoded.
    pub(super) fn ready(&self) -> bool {
        self.chunks.iter().all(|c| c.data.get().is_some())
    }
}

/// Band rows of a [`Strip`] for one window of it.
pub(super) struct Feed<'s, 'a, T> {
    pub(super) strip: &'s Strip<'a, T>,
    pub(super) seen: &'s Seen<T>,
    pub(super) full: &'s Window,
    pub(super) at: &'s [usize],
}

impl<T: Coef> Bands<T> for Feed<'_, '_, T> {
    fn fill(&self, k: usize, b: usize, j: usize, row: &mut [T]) -> [bool; 2] {
        self.strip.fill(self.seen, self.full, self.at, k, b, j, row)
    }

    fn view(&self, k: usize, b: usize, j: usize) -> [Option<&[T]>; 2] {
        let (strip, full, at) = (self.strip, self.full, self.at);
        let l = &full.plan.levels[k];
        let (nl, nh) = (l.nl, l.w - l.nl);
        let view = |i: usize, y: usize, x0: usize, n: usize| match n {
            0 => None,
            _ => strip.caches[i].view(self.seen.of(i), y, x0, n),
        };
        let q = 1 + 3 * k;
        let qat = &at[q..];
        if b == 1 {
            return [view(q + 1, j, qat[1], nl), view(q + 2, j, qat[2], nh)];
        }
        let lo = match k {
            0 if nl > 0 => {
                let (cx, cy) = full.plan.crops[0];
                view(0, cy + j, at[0] + cx, nl)
            }
            _ => None,
        };
        [lo, view(q, j, qat[0], nh)]
    }

    fn scaled(&self) -> bool {
        self.strip.scaled
    }

    fn peaks(&self, k: usize) -> [u64; 4] {
        let c = &self.strip.caches;
        [0, 1 + 3 * k, 2 + 3 * k, 3 + 3 * k].map(|i| c[i].peak.load(SeqCst))
    }
}

/// Band rows of the floating-point levels of a strip whose upper levels are fixed.
pub(super) struct Lower<'s, 'a, T> {
    pub(super) strip: &'s Strip<'a, T>,
    pub(super) seen: &'s Seen<T>,
    pub(super) full: &'s Window,
    pub(super) at: &'s [usize],
}

impl<T: Coef> Bands<f32> for Lower<'_, '_, T> {
    fn fill(&self, k: usize, b: usize, j: usize, row: &mut [f32]) -> [bool; 2] {
        self.strip
            .halves(self.seen, self.full, self.at, k, b, j, row, Cache::row_as)
    }

    fn scaled(&self) -> bool {
        self.strip.scaled
    }
}

thread_local! {
    static LINE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Band rows of the fixed levels of a strip: level `k` of them is level `base + k` of the
/// strip, and the lowest takes its low-low rows from the last level of `low`.
pub(super) struct Upper<'s, 'a, T> {
    pub(super) strip: &'s Strip<'a, T>,
    pub(super) seen: &'s Seen<T>,
    pub(super) full: &'s Window,
    pub(super) at: &'s [usize],
    pub(super) depth: Depth,
    pub(super) low: &'s Chain<f32>,
}

impl<T: Coef> Bands<T> for Upper<'_, '_, T> {
    fn fill(&self, k: usize, b: usize, j: usize, row: &mut [T]) -> [bool; 2] {
        let (full, base) = (self.full, self.depth.base);
        let [low, high] = self
            .strip
            .fill(self.seen, full, self.at, base + k, b, j, row);
        if k > 0 || b == 1 {
            return [low, high];
        }
        let ((cx, cy), nl) = (full.plan.crops[base], full.plan.levels[base].nl);
        if self.low.zero(cy + j) {
            row[..nl].fill(T::default());
            return [true, high];
        }
        let (src, l) = self.low.line(cy + j);
        let gain = (<T as Fast>::GAIN * fixed::UNIT as f64) as f32;
        let low = LINE.with_borrow_mut(|line| {
            line.resize(l.w, 0.0);
            super::simd::wide(
                #[inline(always)]
                || {
                    interleave_row(line, &src[..l.nl], &src[l.nl..], l.px);
                    T::lower(&line[cx..cx + nl], &mut row[..nl], gain)
                },
            )
        });
        [low, high]
    }

    fn scaled(&self) -> bool {
        self.strip.scaled
    }
}

pub(super) fn fit<T: Copy + Default>(v: &mut Vec<T>, n: usize) {
    v.reserve_exact(n.saturating_sub(v.len()));
    v.resize(n, T::default());
}
