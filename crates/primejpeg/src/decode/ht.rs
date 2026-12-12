//! HT code-block decoding (T.814): the cleanup pass from its MEL, VLC and MagSgn streams, then the
//! SigProp and MagRef passes. Two blocks are walked in step where they can be, and the sample
//! kernels are in `simd` and, for x86-64, Arm and WebAssembly, `fast`.

use super::ht_tables::{VLC0, VLC1};
use super::t1::BlockResult;
use super::t2::Segment;

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
mod fast;
mod simd;

const MEL_EXP: [u32; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5];

const MEL_NEXT: [[usize; 13]; 2] = [
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12],
    [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
];

const PAD: usize = 64;

const SPP: [u8; 4096] = {
    let mut t = [0u8; 4096];
    let mut i = 0;
    while i < 4096 {
        let (ext, cand, bits) = (i & 15, i >> 4 & 15, i >> 8);
        let (mut new, mut n, mut r) = (0, 0, 0);
        while r < 4 {
            let near = ext >> r & 1 != 0 || (r > 0 && new >> (r - 1) & 1 != 0);
            if cand >> r & 1 != 0 && near {
                new |= (bits >> n & 1) << r;
                n += 1;
            }
            r += 1;
        }
        t[i] = (new | n << 4) as u8;
        i += 1;
    }
    t
};

const DEP: [[u8; 16]; 16] = {
    let mut t = [[0u8; 16]; 16];
    let mut m = 0;
    while m < 16 {
        let mut b = 0;
        while b < 16 {
            let (mut r, mut k) = (0, 0);
            while r < 4 {
                if m >> r & 1 != 0 {
                    t[m][b] |= ((b >> k & 1) << r) as u8;
                    k += 1;
                }
                r += 1;
            }
            b += 1;
        }
        m += 1;
    }
    t
};

#[inline(always)]
fn peek(buf: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(buf[pos >> 3..][..8].try_into().unwrap()) >> (pos & 7)
}

/// Writes the unstuffed copy of a stream a word at a time.
struct Packer {
    at: *mut u8,
    acc: u64,
    n: u32,
    len: usize,
}

impl Packer {
    /// A writer into `out`, emptied and given room for `bytes` stream bytes, the closing
    /// word and `pad` more; the stream starts with the low `n` bits of `acc`.
    fn new(out: &mut Vec<u8>, bytes: usize, pad: usize, acc: u64, n: u32) -> Self {
        out.clear();
        out.reserve(bytes + 24 + pad);
        Packer {
            at: out.as_mut_ptr(),
            acc,
            n,
            len: n as usize,
        }
    }

    /// Appends the low `nb` bits of `v`, at most 8.
    ///
    /// # Safety
    /// With this call no more than the `bytes` of [`Packer::new`] have been put.
    #[inline(always)]
    unsafe fn put(&mut self, v: u64, nb: u32) {
        self.acc |= v << self.n;
        self.n += nb;
        self.len += nb as usize;
        if self.n >= 64 {
            // SAFETY: the caller keeps the words written within the room reserved.
            unsafe {
                self.at.cast::<u64>().write_unaligned(self.acc.to_le());
                self.at = self.at.add(8);
            }
            self.n -= 64;
            self.acc = if self.n == 0 { 0 } else { v >> (nb - self.n) };
        }
    }

    /// Appends all 64 bits of `w`.
    ///
    /// # Safety
    /// As [`Packer::put`], `w` counting as 8 bytes.
    #[inline(always)]
    unsafe fn word(&mut self, w: u64) {
        // SAFETY: the caller keeps the words written within the room reserved.
        unsafe {
            self.at
                .cast::<u64>()
                .write_unaligned((self.acc | w << self.n).to_le());
            self.at = self.at.add(8);
        }
        self.acc = if self.n == 0 { 0 } else { w >> (64 - self.n) };
        self.len += 64;
    }

    /// Closes the stream with `fill` bits to the end of a word and `pad` bytes of `fill`;
    /// returns its length in bits.
    fn finish(self, out: &mut Vec<u8>, fill: u8, pad: usize) -> usize {
        let acc = if fill == 0 {
            self.acc
        } else {
            self.acc | !0 << self.n
        };
        // SAFETY: `at` is inside the room `new` reserved in `out`, at least 8 + `pad` bytes
        // from its end, and everything before `at` has been written.
        unsafe {
            self.at.cast::<u64>().write_unaligned(acc.to_le());
            self.at.add(8).write_bytes(fill, pad);
            out.set_len(self.at.offset_from(out.as_ptr()) as usize + 8 + pad);
        }
        self.len
    }
}

/// Whether a byte of `w` is zero.
#[inline(always)]
fn has_zero(w: u64) -> bool {
    w.wrapping_sub(0x0101_0101_0101_0101) & !w & 0x8080_8080_8080_8080 != 0
}

/// Unstuffs a stream read forward into `out`, least significant bit first: the top bit of
/// a byte after 0xFF is dropped. Returns the length in bits; `pad` bytes of `fill` follow.
#[inline(never)]
fn pack_forward(src: &[u8], fill: u8, pad: usize, out: &mut Vec<u8>) -> usize {
    let mut p = Packer::new(out, src.len(), pad, 0, 0);
    let mut stuff = false;
    let (chunks, rest) = src.as_chunks::<8>();
    // SAFETY: every source byte is put once.
    unsafe {
        for c in chunks {
            let w = u64::from_le_bytes(*c);
            if !stuff && !has_zero(!w) {
                p.word(w);
                continue;
            }
            for &b in c {
                let nb = 8 - stuff as u32;
                p.put(b as u64 & ((1 << nb) - 1), nb);
                stuff = b == 0xFF;
            }
        }
        for &b in rest {
            let nb = 8 - stuff as u32;
            p.put(b as u64 & ((1 << nb) - 1), nb);
            stuff = b == 0xFF;
        }
    }
    p.finish(out, fill, pad)
}

/// Unstuffs a stream read backward into `out` after the `n` bits of `head`: the top bit of
/// a byte whose other seven are set is dropped when the byte read before it was above 0x8F
/// (`stuff` for the first). Returns the length in bits; `pad` zero bytes follow.
#[inline(never)]
fn pack_backward(
    src: &[u8],
    head: u64,
    n: u32,
    mut stuff: bool,
    pad: usize,
    out: &mut Vec<u8>,
) -> usize {
    let mut p = Packer::new(out, src.len(), pad, head, n);
    let (rest, chunks) = src.as_rchunks::<8>();
    // SAFETY: every source byte is put once.
    unsafe {
        for c in chunks.iter().rev() {
            let w = u64::from_be_bytes(*c);
            if !has_zero(!(w | 0x8080_8080_8080_8080)) {
                p.word(w);
                stuff = c[0] > 0x8F;
                continue;
            }
            for &b in c.iter().rev() {
                let nb = 8 - (stuff && b & 0x7F == 0x7F) as u32;
                p.put(b as u64 & ((1 << nb) - 1), nb);
                stuff = b > 0x8F;
            }
        }
        for &b in rest.iter().rev() {
            let nb = 8 - (stuff && b & 0x7F == 0x7F) as u32;
            p.put(b as u64 & ((1 << nb) - 1), nb);
            stuff = b > 0x8F;
        }
    }
    p.finish(out, 0, pad)
}

/// MEL symbols several at a time: indexed by state << 6 | the next six stream bits. Bits
/// 0..32 of an entry are the events decoded, set where a quad is coded; 32..40 how many;
/// 40..48 the stream bits used; 48..56 the state after them.
static MEL_STEP: [u64; 13 * 64] = {
    let mut t = [0u64; 13 * 64];
    let mut i = 0;
    while i < 13 * 64 {
        let (mut k, b) = (i >> 6, i & 63);
        let (mut used, mut len, mut events) = (0usize, 0usize, 0u64);
        while used < 6 {
            let e = MEL_EXP[k] as usize;
            if b >> (5 - used) & 1 == 1 {
                if len + (1 << e) > 32 {
                    break;
                }
                used += 1;
                len += 1 << e;
                k = MEL_NEXT[0][k];
            } else {
                if used + 1 + e > 6 {
                    break;
                }
                let run = b >> (5 - used - e) & ((1 << e) - 1);
                if len + run + 1 > 32 {
                    break;
                }
                used += 1 + e;
                events |= 1 << (len + run);
                len += run + 1;
                k = MEL_NEXT[1][k];
            }
        }
        t[i] = events | (len as u64) << 32 | (used as u64) << 40 | (k as u64) << 48;
        i += 1;
    }
    t
};

/// MEL decoder over the bytes between the MagSgn and VLC streams of a cleanup segment.
struct Mel {
    pos: usize,
    end: usize,
    stuff: bool,
    buf: u64,
    bits: u32,
    k: usize,
    head: usize,
}

impl Mel {
    /// A decoder whose stream starts at byte `start` of the data it will be given and ends
    /// before byte `end`.
    fn new(start: usize, end: usize) -> Self {
        Mel {
            pos: start,
            end,
            stuff: false,
            buf: 0,
            bits: 0,
            k: 0,
            head: 0,
        }
    }

    fn load(&mut self, data: &[u8]) {
        while self.bits <= 56 {
            let b = match data.get(self.pos) {
                Some(&b) if self.pos < self.end => {
                    b | if self.pos + 1 == self.end { 0xF } else { 0 }
                }
                _ => 0xFF,
            };
            self.pos += 1;
            let nb = 8 - self.stuff as u32;
            self.buf |= (b as u64 & ((1 << nb) - 1)) << (64 - self.bits - nb);
            self.bits += nb;
            self.stuff = b == 0xFF;
        }
    }

    /// Decodes events of `data` until `n` are known, setting a bit of `out` per coded quad.
    #[inline(never)]
    fn events(&mut self, data: &[u8], n: usize, out: &mut [u8]) {
        let mut at = self.head;
        while at < n {
            if self.bits < 6 {
                self.load(data);
            }
            let e = MEL_STEP[self.k << 6 | (self.buf >> 58) as usize];
            if let Some(d) = out
                .get_mut(at >> 3..)
                .and_then(|d| d.first_chunk_mut::<8>())
            {
                *d = (u64::from_le_bytes(*d) | (e & 0xFFFF_FFFF) << (at & 7)).to_le_bytes();
            }
            at += (e >> 32 & 0xFF) as usize;
            let used = (e >> 40 & 0xFF) as u32;
            self.buf <<= used;
            self.bits -= used;
            self.k = (e >> 48) as usize;
        }
        self.head = at;
    }
}

pub(super) trait Word: Copy + Default {
    const SIGN: u32;
    const LIMIT: u32;
    fn get(self) -> u64;
    fn put(v: u64) -> Self;
    fn of(p: &mut Planes) -> &mut Vec<Self>;
}

impl Word for u32 {
    const SIGN: u32 = 31;
    const LIMIT: u32 = 29;
    #[inline(always)]
    fn get(self) -> u64 {
        self as u64
    }
    #[inline(always)]
    fn put(v: u64) -> Self {
        v as u32
    }
    fn of(p: &mut Planes) -> &mut Vec<Self> {
        &mut p.value
    }
}

impl Word for u64 {
    const SIGN: u32 = 63;
    // A magnitude of `m` bits is read from the 57 a stream window gives at once.
    const LIMIT: u32 = 57;
    #[inline(always)]
    fn get(self) -> u64 {
        self
    }
    #[inline(always)]
    fn put(v: u64) -> Self {
        v
    }
    fn of(p: &mut Planes) -> &mut Vec<Self> {
        &mut p.wide
    }
}

#[derive(Default)]
pub(crate) struct Planes {
    w: usize,
    h: usize,
    stride: usize,
    value: Vec<u32>,
    wide: Vec<u64>,
    is_wide: bool,
    quad: Vec<u32>,
    qctx: Vec<u16>,
    mel: Vec<u8>,
    ctx: Vec<u8>,
    exps: [Vec<u32>; 2],
    ms: Vec<u8>,
    vlc: Vec<u8>,
    sig: Vec<u8>,
    now: Vec<u8>,
    base: Vec<u8>,
    fresh: Vec<u8>,
    sign: Vec<u8>,
    refine: Vec<u8>,
}

impl Planes {
    fn reset(&mut self, w: usize, h: usize) {
        (self.w, self.h, self.stride) = (w, h, 4 * w.div_ceil(4));
        self.is_wide = false;
    }

    /// The value plane, sized but holding whatever the last block left: cleanup writes every
    /// word of it.
    fn size<W: Word>(&mut self) -> Vec<W> {
        let n = self.stride * 2 * self.h.div_ceil(2);
        let mut v = std::mem::take(W::of(self));
        v.resize(n, W::default());
        v
    }

    fn zeroed(&mut self) {
        self.is_wide = false;
        self.value.clear();
        self.value = self.size();
    }

    #[inline(always)]
    pub(crate) fn emit<'o, T: 'o>(
        &self,
        row_at: impl FnMut(usize) -> &'o mut [T],
        conv: impl Fn(u64, bool) -> T,
    ) -> u64 {
        if self.is_wide {
            self.put(&self.wide, row_at, conv)
        } else {
            self.put(&self.value, row_at, conv)
        }
    }

    /// Like [`Planes::emit`], converting 32-bit words through `word`.
    #[inline(always)]
    pub(crate) fn emit_words<'o, T: 'o>(
        &self,
        mut row_at: impl FnMut(usize) -> &'o mut [T],
        conv: impl Fn(u64, bool) -> T,
        word: impl Fn(u32) -> T,
    ) -> u64 {
        if self.is_wide {
            return self.put(&self.wide, row_at, conv);
        }
        let mut top = 0;
        for (y, v) in self
            .value
            .chunks_exact(self.stride.max(1))
            .take(self.h)
            .enumerate()
        {
            for (o, &v) in row_at(y)[..self.w].iter_mut().zip(v) {
                top = top.max(v & !(1 << 31));
                *o = word(v);
            }
        }
        top as u64
    }

    #[inline(always)]
    fn put<'o, W: Word, T: 'o>(
        &self,
        v: &[W],
        mut row_at: impl FnMut(usize) -> &'o mut [T],
        conv: impl Fn(u64, bool) -> T,
    ) -> u64 {
        let mut top = 0;
        let mag = !(1u64 << W::SIGN);
        for (y, v) in v.chunks_exact(self.stride.max(1)).take(self.h).enumerate() {
            for (o, &v) in row_at(y)[..self.w].iter_mut().zip(v) {
                let v = v.get();
                top = top.max(v & mag);
                *o = conv(v & mag, v >> W::SIGN != 0);
            }
        }
        top
    }
}

thread_local! {
    static PLANES: std::cell::RefCell<[Planes; 2]> = std::cell::RefCell::default();
}

pub(crate) fn with_decoded<R>(
    width: usize,
    height: usize,
    causal: bool,
    planes: u32,
    segments: &[Segment],
    then: impl FnOnce(&Planes) -> R,
) -> R {
    PLANES.with(|p| {
        let p = &mut p.borrow_mut()[0];
        p.reset(width, height);
        if decode(p, causal, planes, segments).is_none() {
            p.zeroed();
        }
        then(p)
    })
}

/// Width, height, vertically causal, magnitude planes and segments of one code-block.
pub(crate) type Block<'s> = (usize, usize, bool, u32, &'s [Segment]);

/// Decodes two code-blocks with their VLC streams read in lockstep, then hands each to `then`.
pub(crate) fn with_decoded_pair(blocks: [Block; 2], mut then: impl FnMut(usize, &Planes)) {
    PLANES.with(|p| {
        let p = &mut *p.borrow_mut();
        for (p, b) in p.iter_mut().zip(&blocks) {
            p.reset(b.0, b.1);
        }
        let ok = decode_pair(p, blocks);
        for (i, (p, ok)) in p.iter_mut().zip(ok).enumerate() {
            if ok.is_none() {
                p.zeroed();
            }
            then(i, p);
        }
    })
}

/// A code-block as [`with_decoded_run`] hands it over.
pub(crate) enum Decoded<'a> {
    /// `h` rows of `w` 16-bit words `stride` apart: the sign in bit 15, the value below it,
    /// or with `half` the value halved, which holds a plane more.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Words {
        w: usize,
        h: usize,
        stride: usize,
        words: &'a [u16],
        half: bool,
    },
    Planes(&'a Planes),
}

impl Decoded<'_> {
    /// Like [`Planes::emit_words`].
    #[inline(always)]
    pub(crate) fn emit_words<'o, T: 'o>(
        &self,
        mut row_at: impl FnMut(usize) -> &'o mut [T],
        conv: impl Fn(u64, bool) -> T,
        word: impl Fn(u32) -> T,
    ) -> u64 {
        match *self {
            Decoded::Planes(p) => p.emit_words(row_at, conv, word),
            Decoded::Words {
                w,
                h,
                stride,
                words,
                half,
            } => {
                let (mut top, up) = (0, half as u32);
                for (y, v) in words.chunks(stride.max(1)).take(h).enumerate() {
                    for (o, &v) in row_at(y)[..w].iter_mut().zip(v) {
                        top = top.max(v & 0x7FFF);
                        *o = word((v as u32 & 0x7FFF) << up | (v as u32 >> 15) << 31);
                    }
                }
                (top as u64) << up
            }
        }
    }
}

impl Decoded<'_> {
    /// [`Decoded::emit_words`] into rows of 16-bit samples, where a sample is no more than
    /// its word's magnitude shifted down, with the word's sign: `row_at` gives a row and
    /// that shift. `None`, with nothing written, where the words are wider or `row_at` has
    /// no such rows.
    #[inline(always)]
    pub(crate) fn emit16<'o>(
        &self,
        mut row_at: impl FnMut(usize) -> Option<(&'o mut [i16], u32)>,
    ) -> Option<u64> {
        let Decoded::Words {
            w,
            h,
            stride,
            words,
            half,
        } = *self
        else {
            return None;
        };
        let mut top = [0; 16];
        for (y, v) in words.chunks(stride.max(1)).take(h).enumerate() {
            let (o, shift) = row_at(y)?;
            // Half words go down a plane less, or up one where the rows keep the doubling.
            let (down, up) = match (half, shift) {
                (true, 0) => (0, 1),
                _ => (shift - half as u32, 0),
            };
            signed(&v[..w], &mut o[..w], down, up, &mut top);
        }
        Some((top.into_iter().max().unwrap_or(0) as u64) << half as u32)
    }
}

/// Writes words of a sign over 15 bits of magnitude as signed samples of the magnitudes
/// shifted up by `up` and then down by `down`, and raises `top` to the largest magnitudes,
/// column by column in sixteens.
#[inline(always)]
fn signed(src: &[u16], dst: &mut [i16], down: u32, up: u32, top: &mut [u16; 16]) {
    #[cfg(target_arch = "x86_64")]
    let done = match fast::available() {
        // SAFETY: `available` has seen AVX2.
        true => unsafe { fast::signed(src, dst, down, up, top) },
        false => 0,
    };
    #[cfg(target_arch = "aarch64")]
    let done = fast::signed(src, dst, down, up, top);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0;
    for (o, &v) in dst[done..].iter_mut().zip(&src[done..]) {
        let (m, s) = (v & 0x7FFF, (v as i16) >> 15);
        top[0] = top[0].max(m);
        *o = ((m << up >> down) as i16 ^ s).wrapping_sub(s);
    }
}

/// Whether [`with_decoded_run`] decodes faster than block pairs through
/// [`with_decoded_pair`] do.
pub(crate) fn runs() -> bool {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    return fast::available() || {
        #[cfg(target_arch = "x86_64")]
        let soft = fast::soft_runs();
        #[cfg(not(target_arch = "x86_64"))]
        let soft = false;
        soft
    };
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    false
}

/// Hands block `i` to its closure, or leaves the block out by not calling it.
pub(crate) type With<'a> = &'a mut dyn FnMut(usize, &mut dyn FnMut(Block));

/// Decodes `n` code-blocks and hands each to `then` with its index, in no set order.
pub(crate) fn with_decoded_run(n: usize, with: With, then: &mut dyn FnMut(usize, Decoded)) {
    let mut done = |i: usize, d: Option<Decoded>, with: With| match d {
        Some(d) => then(i, d),
        None => with(i, &mut |(w, h, causal, planes, segs)| {
            with_decoded(w, h, causal, planes, segs, |p| then(i, Decoded::Planes(p)))
        }),
    };
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    if fast::available() {
        return fast::run(n, with, &mut done);
    }
    #[cfg(target_arch = "x86_64")]
    if fast::soft_runs() {
        return fast::soft::run(n, with, &mut done);
    }
    for i in 0..n {
        done(i, None, with);
    }
}

pub fn decode_block(
    width: usize,
    height: usize,
    causal: bool,
    planes: u32,
    segments: &[Segment],
) -> BlockResult {
    with_decoded(width, height, causal, planes, segments, |p| {
        let mut out = BlockResult {
            width,
            height,
            magnitude: Vec::with_capacity(width * height),
            negative: Vec::with_capacity(width * height),
            low_plane: Vec::with_capacity(width * height),
        };
        let mut all = vec![(0, false); width * height];
        let mut rows = all.chunks_mut(width.max(1));
        p.emit(|_| rows.next().unwrap(), |v, n| (v, n));
        for (v, n) in all {
            let low = if v == 0 { 0 } else { v.trailing_zeros() };
            out.magnitude
                .push(if v == 0 { 0 } else { (v - (1 << low)) >> 1 });
            out.negative.push(n);
            out.low_plane.push(low as u8);
        }
        out
    })
}

struct Plan<'s> {
    data: &'s [u8],
    p0: u32,
    refine: &'s [u8],
    passes: u32,
    causal: bool,
}

fn plan(causal: bool, planes: u32, segments: &[Segment]) -> Option<Plan<'_>> {
    let ci = (0..segments.len())
        .step_by(2)
        .rev()
        .find(|&i| segments[i].passes > 0 && !segments[i].data.is_empty())?;
    let skipped = (ci / 2) as u32;
    if planes == 0 || planes > <u64 as Word>::LIMIT || skipped >= planes {
        return None;
    }
    let p0 = planes - 1 - skipped;
    let (refine, passes) = segments
        .get(ci + 1)
        .filter(|s| !s.data.is_empty())
        .map_or((&[][..], 0), |s| (&s.data[..], s.passes.min(2)));
    Some(Plan {
        data: &segments[ci].data,
        p0,
        refine,
        passes,
        causal,
    })
}

fn decode(p: &mut Planes, causal: bool, planes: u32, segments: &[Segment]) -> Option<()> {
    let plan = plan(causal, planes, segments)?;
    let (end, mut w) = walk(p, plan.data)?;
    simd::tuned(
        #[inline(always)]
        || w.run(),
    );
    finish(p, &plan, end)
}

fn decode_pair(p: &mut [Planes; 2], blocks: [Block; 2]) -> [Option<()>; 2] {
    let [pa, pb] = p;
    let [a, b] = blocks.map(|(_, _, causal, planes, segs)| plan(causal, planes, segs));
    let wa = a.as_ref().and_then(|a| walk(pa, a.data));
    let wb = b.as_ref().and_then(|b| walk(pb, b.data));
    let ends = match (wa, wb) {
        (Some((ea, mut x)), Some((eb, mut y))) => {
            simd::tuned(
                #[inline(always)]
                || walk_pair(&mut x, &mut y),
            );
            [Some(ea), Some(eb)]
        }
        (Some((ea, mut x)), None) => {
            x.run();
            [Some(ea), None]
        }
        (None, Some((eb, mut y))) => {
            y.run();
            [None, Some(eb)]
        }
        (None, None) => [None, None],
    };
    [
        a.zip(ends[0]).and_then(|(a, e)| finish(pa, &a, e)),
        b.zip(ends[1]).and_then(|(b, e)| finish(pb, &b, e)),
    ]
}

fn finish(p: &mut Planes, plan: &Plan, end: usize) -> Option<()> {
    let p0 = plan.p0;
    if magsgn(p, end, p0, simd::cleanup).is_none() {
        magsgn(p, end, p0, simd::scalar::cleanup::<u64>)?;
        p.is_wide = true;
    }
    if plan.passes > 0 && p0 > 0 {
        let (seg, passes, causal) = (plan.refine, plan.passes, plan.causal);
        if p.is_wide {
            refinement::<u64>(p, seg, p0 - 1, passes, causal);
        } else {
            refinement::<u32>(p, seg, p0 - 1, passes, causal);
        }
    }
    Some(())
}

static TABLES: [[u32; 2048]; 2] = [table(&VLC0, true), table(&VLC1, false)];

const fn table(src: &[[u8; 7]], initial: bool) -> [u32; 2048] {
    let mut out = [0u32; 2048];
    let mut j = src.len();
    while j > 0 {
        j -= 1;
        let e = src[j];
        let next = if initial { e[1] } else { e[1] & 0xC } as u32;
        let v = e[6] as u32
            | next << 7
            | (e[2] as u32) << 16
            | (e[1] as u32) << 20
            | (e[4] as u32) << 24
            | (e[3] as u32) << 28;
        let mut key = 0;
        while key < 16 {
            let c = if initial {
                (key & 1 | key >> 1 & 1) | (key >> 2 & 1) << 1 | (key >> 3 & 1) << 2
            } else {
                key & 1 | (key >> 2 & 1 | key >> 3 & 1) << 1 | (key >> 1 & 1) << 2
            };
            if c == e[0] as usize {
                let mut hi = 0;
                while hi < 1 << (7 - e[6]) {
                    out[key << 7 | hi << e[6] | e[5] as usize] = v;
                    hi += 1;
                }
            }
            key += 1;
        }
    }
    out
}

const UVLC: [u64; 5 * 64] = {
    const fn prefix(b: usize) -> (usize, usize) {
        match b & 7 {
            0 => (5, 3),
            4 => (3, 3),
            2 | 6 => (2, 2),
            _ => (1, 1),
        }
    }
    const fn suffix(p: usize) -> usize {
        match p {
            3 => 1,
            5 => 5,
            _ => 0,
        }
    }
    const fn entry(plen: usize, p0: usize, p1: usize, s1: usize) -> u64 {
        let (s0, s1) = (suffix(p0) as u64, s1 as u64);
        let (plen, p0, p1) = (plen as u64, p0 as u64, p1 as u64);
        (plen + s0 + s1) | plen << 8 | s0 << 16 | s1 << 24 | p0 << 32 | p1 << 40
    }
    let mut t = [0u64; 5 * 64];
    let mut b = 0;
    while b < 64 {
        let (p0, n0) = prefix(b);
        let (p1, n1) = prefix(b >> n0);
        t[64 + b] = entry(n0, p0, 0, 0);
        t[128 + b] = entry(n0, 0, p0, suffix(p0));
        t[192 + b] = entry(n0 + n1, p0, p1, suffix(p1));
        t[256 + b] = if p0 > 2 {
            entry(n0 + 1, p0, 1 + (b >> n0 & 1), 0)
        } else {
            t[192 + b]
        };
        b += 1;
    }
    t
};

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
    w: u64,
    n: u32,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        let mut r = Reader {
            buf,
            at: 0,
            w: 0,
            n: 0,
        };
        r.refill();
        r
    }

    #[inline(always)]
    fn refill(&mut self) {
        let at = self.at;
        self.w |= u64::from_le_bytes(self.buf[at..at + 8].try_into().unwrap()) << self.n;
        self.at = at + ((63 - self.n) >> 3) as usize;
        self.n |= 56;
    }

    #[inline(always)]
    fn consume(&mut self, k: u32) {
        self.w >>= k;
        self.n -= k;
    }
}

struct Vlc<'a> {
    bits: Reader<'a>,
    data: &'a [u8],
    mel: &'a mut [u8],
    runs: Mel,
    at: usize,
    table: &'static [[u32; 2048]; 2],
    left: u32,
}

impl Vlc<'_> {
    fn ahead(&mut self, n: usize) {
        if self.runs.head < self.at + n {
            self.runs.events(self.data, self.at + n, self.mel);
        }
    }

    #[inline(always)]
    fn pair<const INITIAL: bool>(&mut self, ctx: &[u16; 2], two: bool) -> [u32; 2] {
        let table = &self.table[usize::from(!INITIAL)];
        let mut ev = peek(self.mel, self.at) as u32;
        let quiet = if INITIAL {
            self.left == 0
        } else {
            (ctx[0] | ctx[1]) as u32 | self.left == 0
        };
        if quiet && two && ev & 3 == 0 {
            self.at += 2;
            return [0; 2];
        }
        let mut w = self.bits.w;
        let (mut used, mut taken) = (0, 0);
        let mut inf = [0u32; 2];
        for (k, (slot, &c)) in inf.iter_mut().zip(ctx).enumerate() {
            let live = k == 0 || two;
            let key = if INITIAL {
                self.left
            } else {
                c as u32 | self.left
            };
            let z = (key == 0 && live) as u32;
            let keep = 0u32.wrapping_sub((live && (z == 0 || ev & 1 != 0)) as u32);
            ev >>= z;
            taken += z;
            let e = table[(key as usize | (w & 0x7F) as usize) & 0x7FF] & keep;
            w >>= e & 63;
            used += e & 7;
            *slot = e >> 16;
            self.left = e & 0x780;
        }
        let mut mode = inf[0] & 1 | inf[1] << 1 & 2;
        let mut bias = 0;
        if INITIAL && mode == 3 {
            taken += 1;
            if ev & 1 != 0 {
                bias = 2;
            } else {
                mode = 4;
            }
        }
        self.at += taken as usize;
        let t = UVLC[(mode << 6) as usize | (w & 63) as usize];
        let field = |k: u32| (t >> (8 * k)) as u32 & 0xFF;
        let rest = (w >> field(1)) as u32;
        let mut u = [
            field(4) + (rest & ((1 << field(2)) - 1)),
            field(5) + (rest >> field(2) & ((1 << field(3)) - 1)),
        ];
        w >>= field(0);
        used += field(0);
        if u[0] > 32 || u[1] > 32 {
            for u in u.iter_mut().filter(|u| **u > 32) {
                *u += 4 * (w as u32 & 0xF);
                w >>= 4;
                used += 4;
            }
        }
        self.bits.consume(used);
        self.bits.refill();
        [inf[0] | (u[0] + bias) << 16, inf[1] | (u[1] + bias) << 16]
    }
}

fn contexts(ctx: &mut [u16], above: &[u32]) {
    let b = |q: usize, i: u32| above.get(q).map_or(0, |&e| (e >> (4 + i) & 1) as u16);
    for (q, c) in ctx.iter_mut().enumerate() {
        let left = if q > 0 { b(q - 1, 3) } else { 0 };
        *c = ((left | b(q, 1)) | (b(q, 3) | b(q + 1, 1)) << 1) << 7;
    }
}

pub(super) struct Stream<'a> {
    buf: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> Stream<'a> {
    fn new(buf: &'a [u8], end: usize) -> Self {
        Stream { buf, pos: 0, end }
    }

    #[inline(always)]
    fn peek(&self) -> u64 {
        peek(self.buf, self.pos)
    }

    #[inline(always)]
    pub(super) fn window(&self) -> (&'a [u8; 64], u32) {
        let win = self.buf[self.pos >> 3..][..64].try_into().unwrap();
        (win, (self.pos & 7) as u32)
    }

    #[inline(always)]
    pub(super) fn advance(&mut self, n: u32) {
        self.pos = (self.pos + n as usize).min(self.end);
    }
}

#[inline(always)]
pub(super) fn bits_at(win: &[u8; 64], bit: u32) -> u64 {
    let i = (bit >> 3) as usize & 31;
    u64::from_le_bytes(win[i..i + 8].try_into().unwrap()) >> (bit & 7)
}

#[inline(always)]
fn kappa(e: u32, above: &[u32]) -> u32 {
    let r = e >> 4 & 0xF;
    if r & r.wrapping_sub(1) == 0 {
        return 1;
    }
    above[0].max(above[1]).max(above[2].max(above[3])).max(2) - 1
}

pub(super) struct Cleanup<'a, W> {
    qh: usize,
    stride: usize,
    quad: &'a mut [u32],
    value: &'a mut [W],
    above: &'a mut [u32],
    below: &'a mut [u32],
    ms: Stream<'a>,
    p0: u32,
}

pub(super) type Pair<'a, W> = (&'a mut [W; 4], &'a mut [W; 4], &'a mut [u32; 4]);

pub(super) struct Row<'a, W> {
    pub(super) e: &'a [u32],
    pub(super) above: &'a [u32],
    pub(super) p0: u32,
    pub(super) top: &'a mut [W],
    pub(super) bottom: &'a mut [W],
    pub(super) below: &'a mut [u32],
}

impl<W: Word> Row<'_, W> {
    /// Exponent bound of the quads at `q` and `q + 1`; `None` when one does not fit `W`.
    #[inline(always)]
    pub(super) fn bounds(&self, q: usize) -> Option<[u32; 2]> {
        let u: [u32; 2] = std::array::from_fn(|k| {
            let e = self.e[q + k];
            (e >> 16) + kappa(e, &self.above[2 * (q + k)..][..4])
        });
        let bad = (0..2).any(|k| self.e[q + k] & 0xF0 != 0 && self.p0 + u[k] > W::LIMIT);
        (!bad).then(|| u.map(|u| u.min(32.max(W::LIMIT + 1))))
    }

    #[inline(always)]
    pub(super) fn zero(&mut self, q: usize, n: usize) {
        self.top[2 * q..2 * (q + n)].fill(W::default());
        self.bottom[2 * q..2 * (q + n)].fill(W::default());
        self.below[2 * q + 1..2 * (q + n) + 1].fill(0);
    }

    #[inline(always)]
    pub(super) fn out(&mut self, q: usize) -> Pair<'_, W> {
        let x = 2 * q;
        (
            (&mut self.top[x..x + 4]).try_into().unwrap(),
            (&mut self.bottom[x..x + 4]).try_into().unwrap(),
            (&mut self.below[x + 1..x + 5]).try_into().unwrap(),
        )
    }

    /// Decodes the quad pairs from `q` on; false when a magnitude does not fit `W`.
    #[inline(always)]
    pub(super) fn pairs(
        &mut self,
        ms: &mut Stream,
        mut q: usize,
        mut pair: impl FnMut([u32; 2], [u32; 2], &mut Stream, Pair<W>),
    ) -> bool {
        while q < self.e.len() {
            let e = [self.e[q], self.e[q + 1]];
            if e == [0; 2] {
                self.zero(q, 2);
            } else {
                let Some(u) = self.bounds(q) else {
                    return false;
                };
                pair(e, u, ms, self.out(q));
            }
            q += 2;
        }
        true
    }
}

#[inline(always)]
pub(super) fn rows<W: Word>(
    c: Cleanup<W>,
    mut row: impl FnMut(Row<W>, &mut Stream) -> bool,
) -> bool {
    let Cleanup {
        qh,
        stride,
        quad,
        value,
        mut above,
        mut below,
        mut ms,
        p0,
    } = c;
    let qs = stride / 2;
    for qy in 0..qh {
        let cur = &quad[qy * qs..][..qs];
        let (top, bottom) = value[2 * qy * stride..][..2 * stride].split_at_mut(stride);
        let r = Row {
            e: cur,
            above,
            p0,
            top,
            bottom,
            below,
        };
        if !row(r, &mut ms) {
            return false;
        }
        std::mem::swap(&mut above, &mut below);
    }
    true
}

struct Walk<'a> {
    vlc: Vlc<'a>,
    quad: &'a mut [u32],
    ctx: &'a mut [u16],
    qs: usize,
    qw: usize,
    at: usize,
    pq: usize,
}

impl Walk<'_> {
    /// Moves to the next row once this one is done; false when every row is done.
    #[inline(always)]
    fn ready(&mut self) -> bool {
        let qs = self.qs;
        if 2 * self.pq < qs {
            return true;
        }
        if self.at + qs >= self.quad.len() {
            return false;
        }
        contexts(self.ctx, &self.quad[self.at..][..qs]);
        self.at += qs;
        self.pq = 0;
        self.vlc.left = 0;
        self.vlc.ahead(qs);
        true
    }

    fn rest(&self) -> usize {
        self.qs / 2 - self.pq
    }

    #[inline(always)]
    fn run(&mut self) {
        while self.ready() {
            let (n, k) = (self.rest(), 2 * self.pq);
            let (out, ctx) = (&mut self.quad[self.at + k..], &self.ctx[k..]);
            let qw = self.qw.saturating_sub(k);
            if self.at == 0 {
                span::<true>(&mut self.vlc, out, ctx, qw, n);
            } else {
                span::<false>(&mut self.vlc, out, ctx, qw, n);
            }
            self.pq += n;
        }
    }
}

#[inline(always)]
fn span<const INITIAL: bool>(vlc: &mut Vlc, out: &mut [u32], ctx: &[u16], qw: usize, n: usize) {
    let quads = out[..2 * n].as_chunks_mut::<2>().0.iter_mut();
    for (o, c) in quads.zip(ctx.as_chunks::<2>().0).take(n - 1) {
        *o = vlc.pair::<INITIAL>(c, true);
    }
    let k = 2 * n - 2;
    let last = vlc.pair::<INITIAL>(ctx[k..k + 2].try_into().unwrap(), k + 1 < qw);
    out[k..k + 2].copy_from_slice(&last);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn lock<const IA: bool, const IB: bool>(
    va: &mut Vlc,
    oa: &mut [u32],
    ca: &[u16],
    wa: usize,
    vb: &mut Vlc,
    ob: &mut [u32],
    cb: &[u16],
    wb: usize,
    n: usize,
) {
    let a = oa[..2 * n]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(ca.as_chunks::<2>().0);
    let b = ob[..2 * n]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(cb.as_chunks::<2>().0);
    for ((oa, ca), (ob, cb)) in a.zip(b).take(n - 1) {
        *oa = va.pair::<IA>(ca, true);
        *ob = vb.pair::<IB>(cb, true);
    }
    let k = 2 * n - 2;
    let x = va.pair::<IA>(ca[k..k + 2].try_into().unwrap(), k + 1 < wa);
    let y = vb.pair::<IB>(cb[k..k + 2].try_into().unwrap(), k + 1 < wb);
    oa[k..k + 2].copy_from_slice(&x);
    ob[k..k + 2].copy_from_slice(&y);
}

/// Walks the VLC streams of two code-blocks one quad pair each in turn.
#[inline(always)]
fn walk_pair(a: &mut Walk, b: &mut Walk) {
    while a.ready() && b.ready() {
        let n = a.rest().min(b.rest());
        let (ka, kb) = (2 * a.pq, 2 * b.pq);
        let (oa, ca) = (&mut a.quad[a.at + ka..], &a.ctx[ka..]);
        let (ob, cb) = (&mut b.quad[b.at + kb..], &b.ctx[kb..]);
        let (wa, wb) = (a.qw.saturating_sub(ka), b.qw.saturating_sub(kb));
        let (va, vb) = (&mut a.vlc, &mut b.vlc);
        match (a.at == 0, b.at == 0) {
            (false, false) => lock::<false, false>(va, oa, ca, wa, vb, ob, cb, wb, n),
            (true, false) => lock::<true, false>(va, oa, ca, wa, vb, ob, cb, wb, n),
            (false, true) => lock::<false, true>(va, oa, ca, wa, vb, ob, cb, wb, n),
            (true, true) => lock::<true, true>(va, oa, ca, wa, vb, ob, cb, wb, n),
        }
        a.pq += n;
        b.pq += n;
    }
    a.run();
    b.run();
}

/// Unstuffs the cleanup segment and sets up its VLC walk; returns the MagSgn length with it.
fn walk<'a>(p: &'a mut Planes, data: &'a [u8]) -> Option<(usize, Walk<'a>)> {
    let lcup = data.len();
    if lcup < 2 {
        return None;
    }
    let scup = ((data[lcup - 1] as usize) << 4) + (data[lcup - 2] & 0xF) as usize;
    if scup < 2 || scup > lcup || scup > 4079 {
        return None;
    }
    let ms_end = pack_forward(&data[..lcup - scup], 0xFF, PAD, &mut p.ms);
    let d = data[lcup - 2];
    let nibble = (d >> 4) as u64;
    let n = if nibble & 7 == 7 { 3 } else { 4 };
    let src = &data[lcup - scup..lcup - 2];
    let (qs, qh) = (p.stride / 2, p.h.div_ceil(2));
    let pad = 5 * qs * qh / 2 + 16 + PAD;
    pack_backward(src, nibble & ((1 << n) - 1), n, d > 0x8F, pad, &mut p.vlc);
    p.quad.clear();
    p.quad.resize(qs * qh, 0);
    p.qctx.clear();
    p.qctx.resize(qs, 0);
    p.mel.clear();
    p.mel.resize(qs * (qh + 1) / 8 + 16, 0);
    let mut vlc = Vlc {
        bits: Reader::new(&p.vlc),
        data,
        mel: &mut p.mel,
        runs: Mel::new(lcup - scup, lcup - 1),
        at: 0,
        table: &TABLES,
        left: 0,
    };
    vlc.ahead(qs + qs / 2);
    let w = Walk {
        vlc,
        quad: &mut p.quad,
        ctx: &mut p.qctx,
        qs,
        qw: p.w.div_ceil(2),
        at: 0,
        pq: 0,
    };
    Some((ms_end, w))
}

#[inline(never)]
fn magsgn<W: Word>(
    p: &mut Planes,
    end: usize,
    p0: u32,
    kernel: fn(Cleanup<W>) -> bool,
) -> Option<()> {
    let qs = p.stride / 2;
    for e in p.exps.iter_mut() {
        e.clear();
        e.resize(2 * qs + 16, 0);
    }
    let mut value = p.size::<W>();
    let [above, below] = &mut p.exps;
    let c = Cleanup {
        qh: p.h.div_ceil(2),
        stride: p.stride,
        quad: &mut p.quad,
        value: &mut value,
        above,
        below,
        ms: Stream::new(&p.ms, end),
        p0,
    };
    let ok = kernel(c);
    *W::of(p) = value;
    ok.then_some(())
}

#[inline(never)]
fn refinement<W: Word>(p: &mut Planes, data: &[u8], plane: u32, passes: u32, causal: bool) {
    let (w, h, stride) = (p.w, p.h, p.stride);
    let ns = h.div_ceil(4);
    let mut value = std::mem::take(W::of(p));
    stripes(p);
    for v in [
        &mut p.now,
        &mut p.base,
        &mut p.fresh,
        &mut p.sign,
        &mut p.refine,
    ] {
        v.clear();
        v.resize(w, 0);
    }
    p.ctx.clear();
    p.ctx.resize(w + 8, 0);
    let end = pack_forward(data, 0, PAD, &mut p.ms);
    let mut spp = Stream::new(&p.ms, end);
    let end = if passes > 1 {
        pack_backward(data, 0, 0, true, PAD, &mut p.vlc)
    } else {
        0
    };
    let mut mrp = Stream::new(&p.vlc, end);
    let step = ((passes > 1) as u64) << plane;
    for s in 0..ns {
        let rows = (h - 4 * s).min(4);
        let sig = &p.sig[s * w..][..w];
        let below = (!causal && s + 1 < ns).then(|| &p.sig[(s + 1) * w..][..w]);
        let valid = (1u8 << rows) - 1;
        columns(&mut p.ctx, &mut p.base, &p.now, sig, below, valid);
        spp_stripe(
            &p.base,
            sig,
            &mut p.now,
            &mut p.fresh,
            &mut p.sign,
            &mut spp,
        );
        if passes > 1 {
            for (r, &o) in p.refine.iter_mut().zip(sig) {
                *r = DEP[o as usize][mrp.peek() as usize & 0xF];
                mrp.advance(o.count_ones());
            }
        }
        for (r, row) in value[4 * s * stride..]
            .chunks_mut(stride)
            .take(rows)
            .enumerate()
        {
            let cols = sig.iter().zip(&p.refine).zip(p.fresh.iter().zip(&p.sign));
            for (v, ((&o, &d), (&f, &g))) in row.iter_mut().zip(cols) {
                let bit = |b: u8| (b >> r & 1) as u64;
                let keep = v
                    .get()
                    .wrapping_sub(bit(o) * step)
                    .wrapping_add(bit(d) << (plane + 1));
                let set = 0u64.wrapping_sub(bit(f));
                *v = W::put(set & (3 << plane | bit(g) << W::SIGN) | !set & keep);
            }
        }
    }
    *W::of(p) = value;
}

fn stripes(p: &mut Planes) {
    let (w, h) = (p.w, p.h);
    let qw = w.div_ceil(2);
    p.sig.clear();
    p.sig.resize(h.div_ceil(4) * w, 0);
    for (qy, quads) in p.quad.chunks_exact(p.stride / 2).enumerate() {
        let quads = &quads[..qw];
        let rows = if 2 * qy + 1 < h { 3 } else { 1 };
        let (sh, sig) = (2 * (qy & 1), &mut p.sig[(qy / 2) * w..][..w]);
        for (q, &e) in quads.iter().enumerate() {
            let r = e >> 4 & 0xF;
            sig[2 * q] |= ((r & rows) << sh) as u8;
            if 2 * q + 1 < w {
                sig[2 * q + 1] |= ((r >> 2 & rows) << sh) as u8;
            }
        }
    }
}

fn columns(
    cw: &mut [u8],
    base: &mut [u8],
    now: &[u8],
    sig: &[u8],
    below: Option<&[u8]>,
    valid: u8,
) {
    for ((c, &n), &g) in cw[1..].iter_mut().zip(now).zip(sig) {
        *c = n >> 3 & 1 | g << 1;
    }
    if let Some(below) = below {
        for (c, &g) in cw[1..].iter_mut().zip(below) {
            *c |= (g & 1) << 5;
        }
    }
    for ((b, c), &g) in base.iter_mut().zip(cw.windows(3)).zip(sig) {
        let lr = c[0] | c[2];
        *b = (lr | lr >> 1 | lr >> 2 | c[1] | c[1] >> 2) & 0xF | (!g & valid) << 4;
    }
}

fn spp_stripe(
    base: &[u8],
    sig: &[u8],
    now: &mut [u8],
    fresh: &mut [u8],
    sign: &mut [u8],
    spp: &mut Stream,
) {
    let mut near = 0;
    let groups = base.chunks(4).zip(sig.chunks(4)).zip(
        now.chunks_mut(4)
            .zip(fresh.chunks_mut(4).zip(sign.chunks_mut(4))),
    );
    for ((base, sig), (now, (fresh, sign))) in groups {
        let mut win = spp.peek();
        let mut used = 0;
        for ((&b, &g), (n, f)) in base
            .iter()
            .zip(sig)
            .zip(now.iter_mut().zip(fresh.iter_mut()))
        {
            let t = SPP[(b | near) as usize | (win as usize & 0xF) << 8];
            let new = t & 0xF;
            win >>= t >> 4;
            used += (t >> 4) as u32;
            *f = new;
            *n = g | new;
            near = (new | new << 1 | new >> 1) & 0xF;
        }
        for (&f, g) in fresh.iter().zip(sign) {
            *g = DEP[f as usize][win as usize & 0xF];
            win >>= f.count_ones();
            used += f.count_ones();
        }
        spp.advance(used);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect()
    }

    #[test]
    fn signed_rows_match_single_words() {
        for (w, seed) in (0..100).zip(1..) {
            let words = noise(2 * w, seed);
            let src: Vec<u16> = words
                .chunks(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            for (down, up) in [(0, 0), (0, 1), (3, 0), (9, 0)] {
                let mut dst = vec![0; w];
                let mut top = [0; 16];
                crate::decode::simd::wide(|| signed(&src, &mut dst, down, up, &mut top));
                let mag = |v: u16| v & 0x7FFF;
                let want: Vec<i16> = (src.iter())
                    .map(|&v| {
                        ((mag(v) << up >> down) as i16).wrapping_mul(1 - 2 * (v >> 15) as i16)
                    })
                    .collect();
                assert_eq!(dst, want, "w {w} down {down} up {up}");
                assert_eq!(
                    top.into_iter().max(),
                    src.iter().map(|&v| mag(v)).max().or(Some(0))
                );
            }
        }
    }

    fn cleanup<W: Word>(
        p: &mut Planes,
        data: &[u8],
        p0: u32,
        kernel: fn(Cleanup<W>) -> bool,
    ) -> Option<()> {
        let (end, mut w) = walk(p, data)?;
        w.run();
        magsgn(p, end, p0, kernel)
    }

    fn block(seed: u32) -> (usize, usize, Vec<Segment>) {
        let (w, h) = (1 + (seed as usize * 7) % 64, 1 + (seed as usize * 13) % 64);
        let mut data = noise(64 + (seed as usize * 37) % 900, seed);
        let scup = 2 + (seed as usize * 11) % (data.len() - 2).min(200);
        let n = data.len();
        data[n - 1] = (scup >> 4) as u8;
        data[n - 2] = data[n - 2] & 0xF0 | (scup & 0xF) as u8;
        let mut segs = vec![Segment { passes: 1, data }];
        if seed.is_multiple_of(3) {
            let data = noise(40 + seed as usize % 300, seed ^ 0x55);
            segs.push(Segment {
                passes: 1 + seed % 2,
                data,
            });
        }
        (w, h, segs)
    }

    #[test]
    fn lockstep_matches_single() {
        let mut one = Planes::default();
        let mut two: [Planes; 2] = Default::default();
        for seed in 0..300u32 {
            let blocks = [block(seed), block(seed.wrapping_mul(31) + 7)];
            let planes = [3, 9, 15, 30][seed as usize % 4];
            let causal = seed.is_multiple_of(5);
            let job = |i: usize| -> Block {
                let (w, h, ref s) = blocks[i];
                (w, h, causal, planes, s)
            };
            for (p, i) in two.iter_mut().zip(0..) {
                p.reset(job(i).0, job(i).1);
            }
            let got = decode_pair(&mut two, [job(0), job(1)]);
            for (i, (p, got)) in two.iter().zip(got).enumerate() {
                let (w, h, c, n, s) = job(i);
                one.reset(w, h);
                assert_eq!(decode(&mut one, c, n, s), got, "seed {seed} block {i}");
                if got.is_some() {
                    assert_eq!(p.is_wide, one.is_wide, "seed {seed} block {i}");
                    let same = if p.is_wide {
                        p.wide == one.wide
                    } else {
                        p.value == one.value
                    };
                    assert!(same, "seed {seed} block {i}");
                }
            }
        }
    }

    type Coded = (usize, usize, bool, u32, Vec<Segment>);

    /// Decodes `blocks` as a run and checks every one against its decode alone.
    fn run_agrees(blocks: &[Coded]) {
        let job = |i: usize| -> Block {
            let (w, h, causal, planes, ref s) = blocks[i];
            (w, h, causal, planes, s)
        };
        let mut one = Planes::default();
        let mut seen = 0;
        with_decoded_run(blocks.len(), &mut |i, f| f(job(i)), &mut |i, d| {
            let (w, h, c, n, s) = job(i);
            one.reset(w, h);
            if decode(&mut one, c, n, s).is_none() {
                one.zeroed();
            }
            let (mut got, mut want) = (vec![(0, false); w * h], vec![(0, false); w * h]);
            let mut rows = got.chunks_mut(w);
            d.emit_words(
                |_| rows.next().unwrap(),
                |v, n| (v, n),
                |v| (v as u64 & !(1 << 31), v >> 31 != 0),
            );
            let mut rows = want.chunks_mut(w);
            one.emit(|_| rows.next().unwrap(), |v, n| (v, n));
            assert!(got == want, "block {i} {w}x{h} planes {n} causal {c}");
            seen += 1;
        });
        assert_eq!(seen, blocks.len());
    }

    #[test]
    fn run_matches_single() {
        let blocks: Vec<Coded> = (0..600u32)
            .map(|i| {
                let (w, h, s) = block(i);
                (w, h, i % 5 == 0, [3, 9, 15, 30][i as usize % 4], s)
            })
            .collect();
        run_agrees(&blocks);
    }

    #[test]
    fn cleanup_kernel_matches_scalar() {
        let (mut got, mut want) = (Planes::default(), Planes::default());
        for seed in 0..400u32 {
            let (w, h) = (1 + (seed as usize * 7) % 64, 1 + (seed as usize * 13) % 64);
            let mut data = noise(64 + (seed as usize * 37) % 900, seed);
            let scup = 2 + (seed as usize * 11) % (data.len() - 2).min(200);
            let n = data.len();
            data[n - 1] = (scup >> 4) as u8;
            data[n - 2] = data[n - 2] & 0xF0 | (scup & 0xF) as u8;
            let p0 = [0, 1, 5, 14][seed as usize % 4];
            got.reset(w, h);
            want.reset(w, h);
            let a = cleanup(&mut got, &data, p0, simd::cleanup);
            let b = cleanup(&mut want, &data, p0, simd::scalar::cleanup::<u32>);
            assert_eq!(a, b, "seed {seed}");
            if a.is_some() {
                assert!(got.value == want.value, "seed {seed} {w}x{h}");
                cleanup(&mut want, &data, p0, simd::scalar::cleanup::<u64>).unwrap();
                let wide = want.wide.iter().map(|&v| v as u32 | (v >> 32) as u32);
                assert!(wide.eq(want.value.iter().copied()), "seed {seed} wide");
            }
        }
    }
}
