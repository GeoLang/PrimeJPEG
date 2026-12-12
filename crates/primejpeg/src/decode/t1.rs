//! Classic EBCOT code-block decoding (Annex D).

use super::geom::Orientation;
use super::mq::{CX_RUN, CX_UNIFORM, Ctx, Mq, RawDecoder, fresh_contexts};
use super::t2::Segment;
use crate::codestream::BlockStyle;

/// Decoded code-block.
#[derive(Debug)]
pub struct BlockResult {
    /// Width.
    pub width: usize,
    /// Height.
    pub height: usize,
    /// Magnitudes in raster order.
    pub magnitude: Vec<u64>,
    /// Sign of each sample.
    pub negative: Vec<bool>,
    /// Lowest bit-plane decoded for each sample, used for reconstruction rounding.
    pub low_plane: Vec<u8>,
}

// A flag word holds a column of four samples of a stripe, three bits apart. Shifted down by three
// times its row, a sample finds its eight neighbours' significance in bits 0 to 8 (NW, N, NE, W,
// itself, E, SW, S, SE), its sign at `CHI`, whether it has been refined at `MU`, and whether this
// bit-plane's significance pass has visited it at `PI`. The signs of the samples above and below
// the column sit in bits 18 and 31.
const SIG: u32 = 1 << 4;
// The eight neighbours.
const NB: u32 = 0x1EF;
const CHI: u32 = 19;
const MU: u32 = 1 << 20;
const PI: u32 = 1 << 21;
const PI_ALL: u32 = PI | PI << 3 | PI << 6 | PI << 9;
const SIG_ALL: u32 = SIG | SIG << 3 | SIG << 6 | SIG << 9;
// The sample's index in an entry of the refinement list; the context is in the two bits above.
const IDX: u32 = (1 << 30) - 1;

const fn bit(m: u32, k: u32) -> u32 {
    (m >> k) & 1
}

/// The zero-coding context of a neighbourhood `m` in a band of orientation `o` (T.800 Table D.1).
const fn zc_entry(o: usize, m: u32) -> u8 {
    let (mut h, mut v) = (bit(m, 3) + bit(m, 5), bit(m, 1) + bit(m, 7));
    let d = bit(m, 0) + bit(m, 2) + bit(m, 6) + bit(m, 8);
    if o == 3 {
        let hv = if h + v > 2 { 2 } else { h + v } as u8;
        return match d {
            0 => hv,
            1 => 3 + hv,
            2 if hv == 0 => 6,
            2 => 7,
            _ => 8,
        };
    }
    if o == 1 {
        (h, v) = (v, h);
    }
    match (h, v, d) {
        (2, _, _) => 8,
        (1, 1.., _) => 7,
        (1, 0, 1..) => 6,
        (1, 0, 0) => 5,
        (0, 2, _) => 4,
        (0, 1, _) => 3,
        (0, 0, 2..) => 2,
        (0, 0, 1) => 1,
        _ => 0,
    }
}

const fn zc_tables() -> [[u8; 512]; 4] {
    let mut t = [[0u8; 512]; 4];
    let mut o = 0;
    while o < 4 {
        let mut m = 0;
        while m < 512 {
            t[o][m] = zc_entry(o, m as u32);
            m += 1;
        }
        o += 1;
    }
    t
}

/// What a neighbour adds to a sign context: nothing, or its sign (T.800 Table D.2).
const fn contribution(lu: u32, sig: u32, chi: u32) -> i32 {
    if bit(lu, sig) == 0 {
        0
    } else if bit(lu, chi) == 0 {
        1
    } else {
        -1
    }
}

/// Sign contexts by neighbourhood, with the bit to XOR into the decoded sign on top (T.800 Table
/// D.3).
const fn sc_table() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut lu = 0;
    while lu < 256 {
        let h = contribution(lu, 3, 0) + contribution(lu, 5, 2);
        let v = contribution(lu, 1, 4) + contribution(lu, 7, 6);
        t[lu as usize] = match (h.signum(), v.signum()) {
            (1, 1) => 13,
            (1, 0) => 12,
            (1, -1) => 11,
            (0, 1) => 10,
            (0, 0) => 9,
            (0, -1) => 10 | 0x80,
            (-1, 1) => 11 | 0x80,
            (-1, 0) => 12 | 0x80,
            _ => 13 | 0x80,
        };
        lu += 1;
    }
    t
}

pub(crate) static ZC: [[u8; 512]; 4] = zc_tables();
pub(crate) static SC: [u8; 256] = sc_table();

/// What a coding pass does with each decision as it scans: a decoder reads them, an encoder writes
/// them. `i` is the sample's index, `plane` the bit-plane.
pub(crate) trait Coder {
    /// A decision in context `cx`: whether the sample's bit at `plane` is set.
    fn bit(&mut self, cx: u8, i: usize, plane: u32) -> u32;
    /// The sign of a sample that has just become significant; `lut` is its `SC` entry.
    fn sign(&mut self, lut: u8, i: usize) -> u32;
    /// The run-length decision of a column with nothing significant in or around it: none if its
    /// four samples stay so, else the first row that does not (T.800 D.3.4).
    fn run(&mut self, i: usize, plane: u32) -> Option<u32>;
    /// The sample has become significant at `plane`.
    fn found(&mut self, i: usize, plane: u32);
    /// The sample's magnitude bit at `plane`.
    fn refined(&mut self, i: usize, plane: u32, bit: u32);

    /// Takes up to so many columns whose run-length decision is "none" at once; returns how many.
    fn skip(&mut self, _: usize) -> usize {
        0
    }

    /// The magnitude refinement pass over the samples of `list` (T.800 D.3.3).
    fn refine(&mut self, list: &[u32], plane: u32) {
        for &e in list {
            let i = (e & IDX) as usize;
            let b = self.bit(14 + (e >> 30) as u8, i, plane);
            self.refined(i, plane, b);
        }
    }
}

#[derive(Default)]
/// The state the three passes of a code-block share, and the scan itself (T.800 Annex D): the same
/// code drives the decoder and the encoder through [`Coder`].
pub(crate) struct Flags {
    pub(crate) w: usize,
    pub(crate) h: usize,
    stride: usize,
    causal: bool,
    zc: usize,
    /// A flag word a column of each stripe, with a column to spare on either side and a stripe
    /// above and below.
    words: Vec<u32>,
    /// A bit a flag word that has anything significant in or beside it: the significance and
    /// refinement passes go from one to the next.
    nz: Vec<u64>,
    list: Vec<u32>,
}

impl Flags {
    pub(crate) fn reset(&mut self, w: usize, h: usize, orientation: Orientation, causal: bool) {
        self.w = w;
        self.h = h;
        self.stride = w + 2;
        self.causal = causal;
        self.zc = match orientation {
            Orientation::Ll => 0,
            Orientation::Hl => 1,
            Orientation::Lh => 2,
            Orientation::Hh => 3,
        };
        self.words.clear();
        self.words.resize(self.stride * (h.div_ceil(4) + 2), 0);
        self.nz.clear();
        self.nz.resize(self.words.len() / 64 + 2, 0);
    }

    pub(crate) fn negative(&self, x: usize, y: usize) -> bool {
        bit(
            self.words[(y / 4 + 1) * self.stride + x + 1],
            CHI + 3 * (y % 4) as u32,
        ) != 0
    }

    /// Stripe `s`: its first flag word, its first sample and its rows. Samples lie a column of four
    /// after another.
    fn columns(&self, s: usize) -> (usize, usize, u32) {
        let rows = (self.h - 4 * s).min(4) as u32;
        ((s + 1) * self.stride + 1, s * self.w * 4, rows)
    }

    #[inline(always)]
    fn touch(&mut self, fp: usize) {
        let (k, sh) = ((fp - 1) / 64, (fp - 1) % 64);
        self.nz[k] |= 7 << sh;
        self.nz[k + 1] |= 3 >> (63 - sh);
    }

    #[inline(always)]
    fn next(&self, fp: usize, end: usize) -> usize {
        let mut p = fp;
        while p < end {
            let m = self.nz[p / 64] >> (p % 64);
            if m != 0 {
                return p + m.trailing_zeros() as usize;
            }
            p = (p | 63) + 1;
        }
        end
    }

    #[inline(always)]
    fn gap(&self, fp: usize, end: usize) -> usize {
        let m = self.nz[fp / 64] >> (fp % 64);
        (m.trailing_zeros() as usize)
            .min(64 - fp % 64)
            .min(end - fp)
    }

    #[inline(always)]
    /// Makes row `ci` of column `fp` significant in its own word `f` and in its neighbours'. A
    /// causal block tells the stripe above nothing (T.800 D.7).
    fn mark(&mut self, f: &mut u32, fp: usize, ci: u32, neg: u32) {
        let sh = 3 * ci;
        let s = self.stride;
        self.touch(fp);
        if ci == 0 && !self.causal {
            self.touch(fp - s);
        }
        if ci == 3 {
            self.touch(fp + s);
        }
        let fl = &mut self.words;
        fl[fp - 1] |= (1 << 5) << sh;
        *f |= ((neg << CHI) | SIG) << sh;
        fl[fp + 1] |= (1 << 3) << sh;
        if ci == 0 && !self.causal {
            fl[fp - s] |= (neg << 31) | (1 << 16);
            fl[fp - s - 1] |= 1 << 17;
            fl[fp - s + 1] |= 1 << 15;
        }
        if ci == 3 {
            fl[fp + s] |= (neg << 18) | (1 << 1);
            fl[fp + s - 1] |= 1 << 2;
            fl[fp + s + 1] |= 1;
        }
    }

    #[inline(always)]
    /// A sample has turned significant: its sign is coded and its neighbours are told.
    fn newly<C: Coder>(
        &mut self,
        c: &mut C,
        f: &mut u32,
        fp: usize,
        i: usize,
        ci: u32,
        plane: u32,
    ) {
        let sh = 3 * ci;
        let (w, e) = (self.words[fp - 1], self.words[fp + 1]);
        let mut lu = (*f >> sh) & 0xAA;
        lu |= (w >> (CHI + sh)) & 1;
        lu |= (e >> (CHI - 2 + sh)) & 4;
        lu |= (*f >> if ci == 0 { 14 } else { 12 + sh }) & 16;
        lu |= (*f >> (16 + sh)) & 64;
        let neg = c.sign(SC[lu as usize], i);
        c.found(i, plane);
        self.mark(f, fp, ci, neg);
    }

    #[inline(always)]
    fn sig_step<C: Coder>(
        &mut self,
        c: &mut C,
        f: &mut u32,
        fp: usize,
        i: usize,
        ci: u32,
        plane: u32,
    ) {
        let fs = *f >> (3 * ci);
        if fs & (SIG | PI) != 0 || fs & NB == 0 {
            return;
        }
        if c.bit(ZC[self.zc][(fs & 0x1FF) as usize], i, plane) == 1 {
            self.newly(c, f, fp, i, ci, plane);
        }
        *f |= PI << (3 * ci);
    }

    #[inline(always)]
    fn clean_step<C: Coder>(
        &mut self,
        c: &mut C,
        f: &mut u32,
        fp: usize,
        i: usize,
        ci: u32,
        plane: u32,
    ) {
        let fs = *f >> (3 * ci);
        if fs & (SIG | PI) == 0 && c.bit(ZC[self.zc][(fs & 0x1FF) as usize], i, plane) == 1 {
            self.newly(c, f, fp, i, ci, plane);
        }
    }

    #[inline(always)]
    fn sig_column<C: Coder>(&mut self, c: &mut C, fp: usize, i: usize, rows: u32, plane: u32) {
        let mut f = self.words[fp];
        if f == 0 {
            return;
        }
        if rows == 4 {
            self.sig_step(c, &mut f, fp, i, 0, plane);
            self.sig_step(c, &mut f, fp, i + 1, 1, plane);
            self.sig_step(c, &mut f, fp, i + 2, 2, plane);
            self.sig_step(c, &mut f, fp, i + 3, 3, plane);
        } else {
            for ci in 0..rows {
                self.sig_step(c, &mut f, fp, i + ci as usize, ci, plane);
            }
        }
        self.words[fp] = f;
    }

    #[inline(always)]
    /// The significance propagation pass (T.800 D.3.1).
    pub(crate) fn significance<C: Coder>(&mut self, c: &mut C, plane: u32) {
        for s in 0..self.h.div_ceil(4) {
            let (f0, d0, rows) = self.columns(s);
            let end = f0 + self.w;
            let mut fp = self.next(f0, end);
            while fp < end {
                self.sig_column(c, fp, d0 + 4 * (fp - f0), rows, plane);
                fp = self.next(fp + 1, end);
            }
        }
    }

    #[inline(always)]
    /// The magnitude refinement pass (T.800 D.3.3): the samples due are listed with their contexts
    /// first, then coded in one go.
    pub(crate) fn refinement<C: Coder>(&mut self, c: &mut C, plane: u32) {
        let mut list = std::mem::take(&mut self.list);
        let need = self.w * self.h.div_ceil(4) * 4 + 4;
        if list.len() < need {
            list.resize(need, 0);
        }
        let mut n = 0;
        for s in 0..self.h.div_ceil(4) {
            let (f0, d0, rows) = self.columns(s);
            let live = SIG_ALL & ((1 << (3 * rows + 2)) - 1);
            let end = f0 + self.w;
            let mut fp = self.next(f0, end);
            while fp < end {
                let f = self.words[fp];
                let m = f & !(f >> 17) & live;
                if m != 0 {
                    let i = (d0 + 4 * (fp - f0)) as u32;
                    for ci in 0..4 {
                        let fs = f >> (3 * ci);
                        let k = if fs & MU != 0 {
                            2
                        } else {
                            (fs & NB != 0) as u32
                        };
                        list[n] = (i + ci) | k << 30;
                        n += (m >> (3 * ci + 4) & 1) as usize;
                    }
                    self.words[fp] = f | m << 16;
                }
                fp = self.next(fp + 1, end);
            }
        }
        c.refine(&list[..n], plane);
        self.list = list;
    }

    #[inline(always)]
    /// The cleanup pass (T.800 D.3.4).
    pub(crate) fn cleanup<C: Coder>(&mut self, c: &mut C, plane: u32) {
        for s in 0..self.h.div_ceil(4) {
            let (f0, d0, rows) = self.columns(s);
            let end = f0 + self.w;
            let mut fp = f0;
            while fp < end {
                if rows == 4 {
                    let n = self.gap(fp, end);
                    if n > 0 {
                        fp += c.skip(n);
                        if fp == end {
                            break;
                        }
                    }
                }
                let i = d0 + 4 * (fp - f0);
                let mut f = self.words[fp];
                let mut from = 0;
                if rows == 4 && f == 0 {
                    let Some(r) = c.run(i, plane) else {
                        fp += 1;
                        continue;
                    };
                    self.newly(c, &mut f, fp, i + r as usize, r, plane);
                    from = r + 1;
                }
                if rows == 4 && from == 0 {
                    self.clean_step(c, &mut f, fp, i, 0, plane);
                    self.clean_step(c, &mut f, fp, i + 1, 1, plane);
                    self.clean_step(c, &mut f, fp, i + 2, 2, plane);
                    self.clean_step(c, &mut f, fp, i + 3, 3, plane);
                } else {
                    for ci in from..rows {
                        self.clean_step(c, &mut f, fp, i + ci as usize, ci, plane);
                    }
                }
                self.words[fp] = f & !PI_ALL;
                fp += 1;
            }
        }
    }

    /// The cleanup pass of a block of one pass, decoded on its own. Nothing turns significant
    /// before its turn, so a sample sees only the neighbours before it and no flag word is
    /// written that no later sample reads; a zero flag word is a column with nothing
    /// significant in or beside it, so no bitmap of live columns is kept. A column's word and
    /// its neighbours' stay in registers while its rows are decoded.
    fn clean_one(&mut self, mq: Mq<'_, true>) {
        let (w, s, h) = (self.w, self.stride, self.h);
        let mut o = One {
            mq,
            cx: fresh_contexts(),
            zc: &ZC[self.zc],
            s,
        };
        let words = &mut self.words[..];
        assert!(s == w + 2 && words.len() >= s * (h.div_ceil(4) + 2));
        let p = words.as_mut_ptr();
        for st in 0..h.div_ceil(4) {
            let rows = (h - 4 * st).min(4) as u32;
            let end = (st + 1) * s + 1 + w;
            let mut fp = (st + 1) * s + 1;
            // SAFETY: a column `fp` of stripe `st` lies in `(st + 1) * s + 1..end`, so every
            // word read or written here and in `One`, `fp - 1` up to `fp + s + 1`, lies within
            // the `s * (stripes + 2)` words checked above.
            unsafe {
                let (mut west, mut f) = (*p.add(fp - 1), *p.add(fp));
                while fp < end {
                    let mut east = *p.add(fp + 1);
                    let mut from = 0;
                    if rows == 4 && f == 0 {
                        let mut z = 1;
                        while z < 64 && fp + z < end && *p.add(fp + z) == 0 {
                            z += 1;
                        }
                        let k = o.mq.zeros(o.cx[CX_RUN], z as u32) as usize;
                        if k > 0 {
                            fp += k;
                            if fp == end {
                                break;
                            }
                            (west, f) = (0, *p.add(fp));
                            if k == z {
                                continue;
                            }
                            east = *p.add(fp + 1);
                        }
                        if o.mq.decode(&mut o.cx[CX_RUN]) == 0 {
                            (west, f) = (0, east);
                            fp += 1;
                            continue;
                        }
                        let hi = o.mq.decode(&mut o.cx[CX_UNIFORM]);
                        let r = (hi << 1) | o.mq.decode(&mut o.cx[CX_UNIFORM]);
                        // Nothing beside it is significant: the sign's context is the plain one.
                        let neg = o.mq.decode(&mut o.cx[SC[0] as usize]);
                        o.turn(p, (&mut f, &mut east), fp, r, neg);
                        from = r + 1;
                    }
                    if rows == 4 && from == 0 {
                        o.sample(p, (&mut f, west, &mut east), fp, 0);
                        o.sample(p, (&mut f, west, &mut east), fp, 1);
                        o.sample(p, (&mut f, west, &mut east), fp, 2);
                        o.sample(p, (&mut f, west, &mut east), fp, 3);
                    } else {
                        for ci in from..rows {
                            o.sample(p, (&mut f, west, &mut east), fp, ci);
                        }
                    }
                    *p.add(fp) = f;
                    (west, f) = (f, east);
                    fp += 1;
                }
            }
        }
    }
}

/// What [`Flags::clean_one`] keeps in registers: the decoder, its contexts, the zero-coding
/// table of the band and the stride of the flag words.
struct One<'a> {
    mq: Mq<'a, true>,
    cx: Ctx,
    zc: &'static [u8; 512],
    s: usize,
}

impl One<'_> {
    /// Row `ci` of column `fp` turns significant: its own word, the word of the column east of
    /// it and, from the last row, the words of the stripe below are told.
    ///
    /// # Safety
    /// The flag words at `p` hold `fp - 1` up to `fp + s + 1`.
    #[inline(always)]
    unsafe fn turn(
        &self,
        p: *mut u32,
        (f, east): (&mut u32, &mut u32),
        fp: usize,
        ci: u32,
        neg: u32,
    ) {
        *f |= ((neg << CHI) | SIG) << (3 * ci);
        *east |= (1 << 3) << (3 * ci);
        if ci == 3 {
            // SAFETY: the caller's bounds.
            unsafe {
                *p.add(fp + self.s) |= (neg << 18) | (1 << 1);
                *p.add(fp + self.s - 1) |= 1 << 2;
                *p.add(fp + self.s + 1) |= 1;
            }
        }
    }

    /// Row `ci` of column `fp`, with the word of the column west of it.
    ///
    /// # Safety
    /// As for [`One::turn`].
    #[inline(always)]
    unsafe fn sample(
        &mut self,
        p: *mut u32,
        (f, west, east): (&mut u32, u32, &mut u32),
        fp: usize,
        ci: u32,
    ) {
        let sh = 3 * ci;
        let fs = *f >> sh;
        let k = self.zc[(fs & 0x1FF) as usize];
        if self.mq.decode(&mut self.cx[k as usize & 31]) == 0 {
            return;
        }
        // East and south have not had their turn: only north and west tell the sign.
        let mut lu = fs & 0xA;
        lu |= (west >> (CHI + sh)) & 1;
        lu |= (*f >> if ci == 0 { 14 } else { 12 + sh }) & 16;
        let t = SC[lu as usize];
        let neg = self.mq.decode(&mut self.cx[(t & 31) as usize]) ^ (t >> 7) as u32;
        // SAFETY: the caller's bounds.
        unsafe { self.turn(p, (f, east), fp, ci, neg) };
    }
}

/// A source of decisions: the arithmetic decoder, or raw bits in bypass passes.
trait Bits: Copy {
    fn bit(&mut self, cx: &mut Ctx, k: u8) -> u32;
    fn sign(&mut self, cx: &mut Ctx, lut: u8) -> u32;

    fn skip(&mut self, _: &Ctx, _: usize) -> usize {
        0
    }

    #[inline(always)]
    fn refine(&mut self, cx: &mut Ctx, list: &[u32], data: &mut [u64], plane: u32) {
        for &e in list {
            let b = self.bit(cx, 14 + (e >> 30) as u8) as u64;
            let d = &mut data[(e & IDX) as usize];
            *d = d.wrapping_add(b << (plane + 1)).wrapping_sub(1 << plane);
        }
    }
}

impl<const LEAN: bool> Bits for Mq<'_, LEAN> {
    #[inline(always)]
    fn bit(&mut self, cx: &mut Ctx, k: u8) -> u32 {
        self.decode(&mut cx[(k & 31) as usize])
    }

    #[inline(always)]
    fn sign(&mut self, cx: &mut Ctx, lut: u8) -> u32 {
        self.decode(&mut cx[(lut & 0x1F) as usize]) ^ (lut >> 7) as u32
    }

    #[inline(always)]
    fn skip(&mut self, cx: &Ctx, n: usize) -> usize {
        self.zeros(cx[CX_RUN], n as u32) as usize
    }

    #[inline(always)]
    fn refine(&mut self, cx: &mut Ctx, list: &[u32], data: &mut [u64], plane: u32) {
        let [mut w0, mut w1, mut w2] = [cx[14], cx[15], cx[16]];
        for &e in list {
            let k = e >> 30;
            let mut w = if k == 0 {
                w0
            } else if k == 1 {
                w1
            } else {
                w2
            };
            let b = self.decode(&mut w) as u64;
            w0 = if k == 0 { w } else { w0 };
            w1 = if k == 1 { w } else { w1 };
            w2 = if k == 2 { w } else { w2 };
            let d = &mut data[(e & IDX) as usize];
            *d = d.wrapping_add(b << (plane + 1)).wrapping_sub(1 << plane);
        }
        [cx[14], cx[15], cx[16]] = [w0, w1, w2];
    }
}

impl Bits for RawDecoder<'_> {
    #[inline(always)]
    fn bit(&mut self, _: &mut Ctx, _: u8) -> u32 {
        self.decode()
    }

    #[inline(always)]
    fn sign(&mut self, _: &mut Ctx, _: u8) -> u32 {
        self.decode()
    }
}

/// The decoder's side of the passes. A sample is kept as twice its magnitude with the mid-point of
/// what is not yet decoded added.
struct Dec<'a, B> {
    b: B,
    cx: &'a mut Ctx,
    data: &'a mut [u64],
}

impl<B: Bits> Coder for Dec<'_, B> {
    #[inline(always)]
    fn bit(&mut self, cx: u8, _: usize, _: u32) -> u32 {
        self.b.bit(self.cx, cx)
    }

    #[inline(always)]
    fn sign(&mut self, lut: u8, _: usize) -> u32 {
        self.b.sign(self.cx, lut)
    }

    #[inline(always)]
    fn run(&mut self, _: usize, _: u32) -> Option<u32> {
        if self.b.bit(self.cx, CX_RUN as u8) == 0 {
            return None;
        }
        let hi = self.b.bit(self.cx, CX_UNIFORM as u8);
        Some((hi << 1) | self.b.bit(self.cx, CX_UNIFORM as u8))
    }

    #[inline(always)]
    fn found(&mut self, i: usize, plane: u32) {
        self.data[i] = 3 << plane;
    }

    #[inline(always)]
    fn refined(&mut self, i: usize, plane: u32, bit: u32) {
        if bit == 1 {
            self.data[i] += 1 << plane;
        } else {
            self.data[i] -= 1 << plane;
        }
    }

    #[inline(always)]
    fn skip(&mut self, n: usize) -> usize {
        self.b.skip(self.cx, n)
    }

    #[inline(always)]
    fn refine(&mut self, list: &[u32], plane: u32) {
        self.b.refine(self.cx, list, self.data, plane);
    }
}

#[derive(Default)]
/// A code-block being decoded: flags and samples, or for a block of one pass the plane of
/// that pass, every sample its flags call significant being worth three times it.
pub(crate) struct Planes {
    flags: Flags,
    data: Vec<u64>,
    flat: Option<u32>,
}

impl Planes {
    fn value(&self, x: usize, y: usize) -> u64 {
        match self.flat {
            Some(plane) => {
                let f = &self.flags;
                let w = f.words[(y / 4 + 1) * f.stride + x + 1];
                (w >> (4 + 3 * (y % 4) as u32) & 1) as u64 * (3 << plane)
            }
            None => self.data[((y / 4) * self.flags.w + x) * 4 + y % 4],
        }
    }

    #[inline(always)]
    /// Hands the samples out row by row through `conv`, which makes a value of a magnitude and a
    /// sign; returns the largest magnitude.
    pub(crate) fn emit<'o, T: 'o + Copy>(
        &self,
        mut row_at: impl FnMut(usize) -> &'o mut [T],
        conv: impl Fn(u64, bool) -> T,
    ) -> u64 {
        let mut top = 0;
        let f = &self.flags;
        if let Some(plane) = self.flat {
            let v = 3u64 << plane;
            // Nothing, or the plane's value with its sign: three values in all.
            let (zero, pos, neg) = (conv(0, false), conv(v, false), conv(v, true));
            for s in 0..f.h.div_ceil(4) {
                let (f0, _, rows) = f.columns(s);
                let words = &f.words[f0..f0 + f.w];
                for k in 0..rows {
                    let mut any = 0;
                    for (o, &w) in row_at(4 * s + k as usize)[..f.w].iter_mut().zip(words) {
                        let on = w >> (4 + 3 * k) & 1;
                        any |= on;
                        let signed = if bit(w, CHI + 3 * k) != 0 { neg } else { pos };
                        *o = if on != 0 { signed } else { zero };
                    }
                    top = top.max(any as u64 * v);
                }
            }
            return top;
        }
        for s in 0..f.h.div_ceil(4) {
            let (f0, d0, rows) = f.columns(s);
            let words = &f.words[f0..f0 + f.w];
            let data = &self.data[d0..d0 + 4 * f.w];
            for k in 0..rows as usize {
                let sh = CHI + 3 * k as u32;
                for ((o, &w), d) in row_at(4 * s + k)[..f.w]
                    .iter_mut()
                    .zip(words)
                    .zip(data.as_chunks::<4>().0)
                {
                    top = top.max(d[k]);
                    *o = conv(d[k], bit(w, sh) != 0);
                }
            }
        }
        top
    }

    #[inline(always)]
    fn passes<B: Bits>(&mut self, b: &mut B, cx: &mut Ctx, kind: Pass, plane: u32) {
        let mut d = Dec {
            b: *b,
            cx,
            data: &mut self.data,
        };
        match kind {
            Pass::Significance => self.flags.significance(&mut d, plane),
            Pass::Refinement => self.flags.refinement(&mut d, plane),
            Pass::Cleanup => self.flags.cleanup(&mut d, plane),
        }
        *b = d.b;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Significance,
    Refinement,
    Cleanup,
}

/// Decodes an EBCOT code-block with the Part 1 bypass start.
pub fn decode_block(
    width: usize,
    height: usize,
    orientation: Orientation,
    style: BlockStyle,
    planes: u32,
    segments: &[Segment],
) -> BlockResult {
    decode_block_with(width, height, orientation, style, 10, planes, segments)
}

thread_local! {
    static PLANES: std::cell::RefCell<Planes> = std::cell::RefCell::new(Planes::default());
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn with_decoded<R>(
    width: usize,
    height: usize,
    orientation: Orientation,
    style: BlockStyle,
    bypass_start: u32,
    planes: u32,
    segments: &[Segment],
    then: impl FnOnce(&Planes) -> R,
) -> R {
    PLANES.with(|p| {
        let mut p = p.borrow_mut();
        p.flags
            .reset(width, height, orientation, style.vertical_causal());
        p.flat = (one(segments)).then(|| planes.saturating_sub(1));
        if p.flat.is_none() {
            p.data.clear();
            p.data.resize(width * height.div_ceil(4) * 4, 0);
        }
        run_passes(&mut p, style, bypass_start, planes, segments);
        then(&p)
    })
}

/// Decodes an EBCOT code-block; `bypass_start` is the first raw pass under bypass.
pub fn decode_block_with(
    width: usize,
    height: usize,
    orientation: Orientation,
    style: BlockStyle,
    bypass_start: u32,
    planes: u32,
    segments: &[Segment],
) -> BlockResult {
    with_decoded(
        width,
        height,
        orientation,
        style,
        bypass_start,
        planes,
        segments,
        |p| {
            let n = width * height;
            let mut out = BlockResult {
                width,
                height,
                magnitude: Vec::with_capacity(n),
                negative: Vec::with_capacity(n),
                low_plane: Vec::with_capacity(n),
            };
            for y in 0..height {
                for x in 0..width {
                    let v = p.value(x, y);
                    if v == 0 {
                        out.magnitude.push(0);
                        out.negative.push(false);
                        out.low_plane.push(0);
                        continue;
                    }
                    let low = v.trailing_zeros();
                    out.magnitude.push((v - (1 << low)) >> 1);
                    out.negative.push(p.flags.negative(x, y));
                    out.low_plane.push(low as u8);
                }
            }
            out
        },
    )
}

/// Whether the segments hold one pass: the top plane's cleanup alone, where nearly every
/// decision is the likely one. Bi-level pictures and flat graphics are made of such blocks.
fn one(segments: &[Segment]) -> bool {
    segments.iter().map(|s| s.passes).sum::<u32>() == 1
}

fn run_passes(
    g: &mut Planes,
    style: BlockStyle,
    bypass_start: u32,
    planes: u32,
    segments: &[Segment],
) {
    super::simd::bits(
        #[inline(always)]
        || match g.flat.is_some() {
            true => one_pass(g, planes, segments),
            false => passes(g, style, bypass_start, planes, segments),
        },
    )
}

#[inline(always)]
/// Decodes a block of one pass: the top plane's cleanup, always arithmetic coded.
fn one_pass(g: &mut Planes, planes: u32, segments: &[Segment]) {
    let Some(seg) = segments.iter().find(|s| s.passes == 1) else {
        return;
    };
    if (1..=63).contains(&planes) {
        g.flags.clean_one(Mq::new(&seg.data));
    }
}

#[inline(always)]
/// Decodes the passes of every codeword segment in turn: a cleanup pass at the top bit-plane, then
/// three passes a plane (T.800 D.3).
fn passes(g: &mut Planes, style: BlockStyle, bypass_start: u32, planes: u32, segments: &[Segment]) {
    let mut ctx = fresh_contexts();
    let total: u32 = segments.iter().map(|s| s.passes).sum();
    if planes == 0 || planes > 63 || total == 0 {
        return;
    }
    let mut pass_no = 0u32;
    'segs: for seg in segments {
        let mut mq = Mq::<false>::new(&seg.data);
        let mut raw: Option<RawDecoder> = None;
        let mut mq_open = false;
        for _ in 0..seg.passes {
            let (kind, plane) = if pass_no == 0 {
                (Pass::Cleanup, planes - 1)
            } else {
                let k = pass_no - 1;
                let drop = 1 + k / 3;
                if drop >= planes {
                    break 'segs;
                }
                let kind = [Pass::Significance, Pass::Refinement, Pass::Cleanup][(k % 3) as usize];
                (kind, planes - 1 - drop)
            };
            if style.bypass() && pass_no >= bypass_start && kind != Pass::Cleanup {
                if raw.is_none() || mq_open {
                    raw = Some(RawDecoder::new(&seg.data));
                    mq_open = false;
                }
                g.passes(
                    raw.as_mut().expect("raw decoder open"),
                    &mut ctx,
                    kind,
                    plane,
                );
            } else {
                if !mq_open {
                    if raw.take().is_some() {
                        mq = Mq::<false>::new(&seg.data);
                    }
                    mq_open = true;
                }
                g.passes(&mut mq, &mut ctx, kind, plane);
                if kind == Pass::Cleanup && style.segmentation_symbols() {
                    for _ in 0..4 {
                        mq.decode(&mut ctx[CX_UNIFORM]);
                    }
                }
            }
            if style.reset() {
                ctx = fresh_contexts();
            }
            pass_no += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_pass_scan_decodes_as_the_general_passes() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let orientations = [
            Orientation::Ll,
            Orientation::Hl,
            Orientation::Lh,
            Orientation::Hh,
        ];
        for (w, h) in [(1, 1), (3, 5), (16, 4), (17, 9), (64, 64), (33, 2), (5, 63)] {
            for o in orientations {
                for style in [BlockStyle(0), BlockStyle(0x08)] {
                    // Sparse bytes give long runs, dense ones busy contexts.
                    for mask in [0x03u8, 0xFF] {
                        let data: Vec<u8> = (0..64).map(|_| next() as u8 & mask).collect();
                        let segs = [Segment { passes: 1, data }];
                        let mut general = Planes::default();
                        general.flags.reset(w, h, o, style.vertical_causal());
                        general.data.resize(w * h.div_ceil(4) * 4, 0);
                        passes(&mut general, style, 10, 3, &segs);
                        with_decoded(w, h, o, style, 10, 3, &segs, |flat| {
                            assert_eq!(flat.flat, Some(2));
                            for y in 0..h {
                                for x in 0..w {
                                    let at = (x, y, w, h, style.0, mask);
                                    assert_eq!(flat.value(x, y), general.value(x, y), "{at:?}");
                                    let neg = flat.value(x, y) != 0 && flat.flags.negative(x, y);
                                    let was =
                                        general.value(x, y) != 0 && general.flags.negative(x, y);
                                    assert_eq!(neg, was, "{at:?}");
                                }
                            }
                        });
                    }
                }
            }
        }
    }
}
