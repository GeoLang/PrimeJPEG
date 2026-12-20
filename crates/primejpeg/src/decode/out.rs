//! Synthesised lines to output samples.

use super::dwt::{self, Chain, Madd, Rows};
use super::fixed::{self, Fix, Fix53, mulhrs, q15};
use super::geom::{Band, Rect};
use super::image::{BlockDecode, Image, Lazy, OutputSpec, Samples, Whole};
use super::simd::wide;
use super::stream::TileRow;
use super::xfer::Window;
use rayon::prelude::*;

pub(super) trait Coef: dwt::Fast {
    /// Panels a thread's share of a tile row is cut into: lifting floats costs enough that
    /// narrower panels, more of them than threads, keep fast and slow cores evenly busy.
    const PANELS: usize = 1;
    /// `b` for a band of `band`, its step scaled as these samples are.
    #[inline(always)]
    fn fold(b: BlockDecode, band: &Band) -> BlockDecode {
        super::image::folded::<Self>(b, band)
    }
    fn conv(b: &BlockDecode) -> impl Fn(u64, bool) -> Self;
    /// Like `conv` for a word with the sign in bit 31 and the value below it.
    fn word(b: &BlockDecode) -> impl Fn(u32) -> Self;
    fn out(v: Self, f: &Fuse) -> i32;
    fn rct(v: [Self; 3]) -> [Self; 3];
    #[inline(always)]
    fn put(dst: &mut [i32], src: &[Self], f: &Fuse) {
        for (o, &v) in dst.iter_mut().zip(src) {
            *o = Self::out(v, f);
        }
    }
    /// Packs up to `n` pixel pairs of 8-bit gray or RGB from the low and high halves of the
    /// last level, as [`pack8`] would one by one; returns how many pairs it did.
    #[inline(always)]
    fn pairs8(
        _out: &mut [u8],
        _lo: &[&[Self]],
        _hi: &[&[Self]],
        _f: &[Fuse],
        _mct: bool,
        _n: usize,
    ) -> usize {
        0
    }
    /// Writes up to `n` sample pairs from the low and high halves `lo` and `hi` into planar
    /// `i32` rows `out` (with MCT across three components when `mct` is true), as [`Coef::out`]
    /// and [`Coef::rct`] would; returns how many pairs it wrote.
    #[inline(always)]
    fn pairs32(
        _out: &mut [&mut [i32]],
        _lo: &[&[Self]],
        _hi: &[&[Self]],
        _f: &[Fuse],
        _mct: bool,
        _n: usize,
    ) -> usize {
        0
    }
    /// Up to `n` sample pairs of one component as 16-bit words from the low and high halves
    /// of the last level, as [`Coef::out`] would give them one by one; returns the pairs done.
    #[inline(always)]
    fn pairs16(_out: &mut [u16], _lo: &[Self], _hi: &[Self], _f: &Fuse, _n: usize) -> usize {
        0
    }
    /// [`Coef::pairs8`] for pixels of three samples of two bytes each, the high byte first
    /// when `big`.
    #[inline(always)]
    fn pairs48(
        _out: &mut [u8],
        _lo: [&[Self]; 3],
        _hi: [&[Self]; 3],
        _f: &[Fuse],
        _mct: bool,
        _big: bool,
        _n: usize,
    ) -> usize {
        0
    }
    /// Dequantises raw 16-bit words into `dst` as [`Coef::conv`] would one by one, where
    /// that takes no more than a product, and says whether the words were all zero; `None`
    /// when it takes more and nothing was done.
    #[inline(always)]
    fn scale16(_src: &[i16], _dst: &mut [Self], _b: &BlockDecode) -> Option<bool> {
        None
    }
    /// [`Coef::scale16`] of 32-bit words, a run at a time where all of a run's words fit 16
    /// bits and one at a time where they do not; `None` where there is no `scale16`.
    #[inline(always)]
    fn scale32(src: &[i32], dst: &mut [Self], b: &BlockDecode) -> Option<bool> {
        const RUN: usize = 64;
        let conv = Self::conv(b);
        let (mut zero, mut narrow) = (true, [0i16; RUN]);
        for (s, d) in src.chunks(RUN).zip(dst.chunks_mut(RUN)) {
            let n = s.len().min(d.len());
            let (s, d) = (&s[..n], &mut d[..n]);
            // Bounds and narrowing over the whole run, which vectorise; a test that stops at
            // the first word too wide does not.
            let (lo, hi) = s.iter().fold((0, 0), |(lo, hi), &v| (v.min(lo), v.max(hi)));
            if lo >= i16::MIN as i32 && hi <= i16::MAX as i32 {
                for (o, &v) in narrow.iter_mut().zip(s) {
                    *o = v as i16;
                }
                zero &= Self::scale16(&narrow[..n], d, b)?;
            } else {
                for (o, &v) in d.iter_mut().zip(s) {
                    *o = conv(v.unsigned_abs() as u64, v < 0);
                }
                zero &= s.iter().all(|&v| v == 0);
            }
        }
        Some(zero)
    }
    /// `row` as 16-bit samples and the shift that takes a decoded word's magnitude to one,
    /// where a sample is that magnitude with the word's sign and no more.
    #[inline(always)]
    fn words16(_row: &mut [Self]) -> Option<(&mut [i16], u32)> {
        None
    }
    #[inline(always)]
    fn mct(a: &mut [Self], b: &mut [Self], c: &mut [Self]) {
        for ((a, b), c) in a.iter_mut().zip(b.iter_mut()).zip(c.iter_mut()) {
            [*a, *b, *c] = Self::rct([*a, *b, *c]);
        }
    }
    /// Whether samples of 16 bits hold what the colour transform, where there is one, makes
    /// of components within `r`.
    #[inline(always)]
    fn narrow(_r: &[u64], _mct: bool) -> bool {
        true
    }
    /// Rows of 32-bit float samples times `gain` as samples of this type, rounded to
    /// nearest and cut to what the type holds; returns whether they all came out zero.
    #[inline(always)]
    fn lower(_src: &[f32], _dst: &mut [Self], _gain: f32) -> bool {
        false
    }
}

impl Coef for i32 {
    #[inline(always)]
    fn pairs8(
        out: &mut [u8],
        lo: &[&[i32]],
        hi: &[&[i32]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        ))]
        if vectors()
            && let Some(k) = byte_bounds(f)
        {
            // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
            return unsafe { pack::pairs_i32(out, lo, hi, k, mct, n) };
        }
        let _ = (out, lo, hi, f, mct, n);
        0
    }
    #[inline(always)]
    fn pairs32(
        out: &mut [&mut [i32]],
        lo: &[&[i32]],
        hi: &[&[i32]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if vectors()
            && let Some(k) = early_bounds(f)
        {
            // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
            return unsafe { pack::pairs32_i32(out, lo, hi, k, mct, n) };
        }
        let _ = (out, lo, hi, f, mct, n);
        0
    }
    #[inline(always)]
    fn pairs16(out: &mut [u16], lo: &[i32], hi: &[i32], f: &Fuse, n: usize) -> usize {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        ))]
        if vectors()
            && let (Some(k), Some([_, min, max])) = (f.early, f.int)
            && 0 <= min
            && max <= 65535
        {
            // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
            return unsafe { pack::pairs16_i32(out, lo, hi, k, n) };
        }
        let _ = (out, lo, hi, f, n);
        0
    }
    #[inline(always)]
    fn word(_: &BlockDecode) -> impl Fn(u32) -> i32 {
        |w| {
            let s = w as i32 >> 31;
            ((w << 1 >> 2) as i32 ^ s).wrapping_sub(s)
        }
    }
    fn conv(_: &BlockDecode) -> impl Fn(u64, bool) -> i32 {
        |v, neg| {
            let m = (v >> 1) as i64;
            (if neg { -m } else { m }) as i32
        }
    }
    #[inline(always)]
    fn out(v: i32, f: &Fuse) -> i32 {
        match f.early {
            // Clamping before the shift is exact and cannot overflow.
            Some([whole, lo, hi]) => v.clamp(lo, hi) + whole,
            None => (v as i64 + f.whole).clamp(f.lo, f.hi) as i32,
        }
    }
    #[inline(always)]
    fn rct([a, b, c]: [i32; 3]) -> [i32; 3] {
        let g = a.wrapping_sub(b.wrapping_add(c) >> 2);
        [c.wrapping_add(g), g, b.wrapping_add(g)]
    }
}

/// Reversible samples of components of 30 bits and more.
impl Coef for i64 {
    #[inline(always)]
    fn word(_: &BlockDecode) -> impl Fn(u32) -> i64 {
        |w| {
            let m = (w << 1 >> 2) as i64;
            if w >> 31 != 0 { -m } else { m }
        }
    }
    fn conv(_: &BlockDecode) -> impl Fn(u64, bool) -> i64 {
        |v, neg| {
            let m = (v >> 1) as i64;
            if neg { -m } else { m }
        }
    }
    #[inline(always)]
    fn out(v: i64, f: &Fuse) -> i32 {
        v.saturating_add(f.whole).clamp(f.lo, f.hi) as i32
    }
    #[inline(always)]
    fn rct([a, b, c]: [i64; 3]) -> [i64; 3] {
        let g = a.wrapping_sub(b.wrapping_add(c) >> 2);
        [c.wrapping_add(g), g, b.wrapping_add(g)]
    }
}

impl Coef for i16 {
    #[inline(always)]
    fn pairs8(
        out: &mut [u8],
        lo: &[&[i16]],
        hi: &[&[i16]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        ))]
        if vectors() {
            let k = byte_bounds(f).filter(|k| k.iter().all(|k| i16::try_from(k[0]).is_ok()));
            if let Some(k) = k {
                // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
                return unsafe { pack::pairs_i16(out, lo, hi, k, mct, n) };
            }
        }
        let _ = (out, lo, hi, f, mct, n);
        0
    }
    #[inline(always)]
    fn pairs32(
        out: &mut [&mut [i32]],
        lo: &[&[i16]],
        hi: &[&[i16]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if vectors()
            && let Some(k) = early_bounds(f)
        {
            // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
            return unsafe { pack::pairs32_i16(out, lo, hi, k, mct, n) };
        }
        let _ = (out, lo, hi, f, mct, n);
        0
    }
    #[inline(always)]
    fn pairs16(out: &mut [u16], lo: &[i16], hi: &[i16], f: &Fuse, n: usize) -> usize {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        ))]
        if vectors()
            && let Some(k) = f.int.filter(|k| 0 <= k[1] && k[2] <= 32767)
            && let Ok(whole) = i16::try_from(k[0])
        {
            let k = [whole, k[1] as i16, k[2] as i16];
            // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
            return unsafe { pack::pairs16_i16(out, lo, hi, k, n) };
        }
        let _ = (out, lo, hi, f, n);
        0
    }
    #[inline(always)]
    fn word(_: &BlockDecode) -> impl Fn(u32) -> i16 {
        |w| {
            let s = (w as i32 >> 31) as i16;
            ((w << 1 >> 2) as i16 ^ s).wrapping_sub(s)
        }
    }
    #[inline(always)]
    fn words16(row: &mut [i16]) -> Option<(&mut [i16], u32)> {
        Some((row, 1))
    }
    fn conv(_: &BlockDecode) -> impl Fn(u64, bool) -> i16 {
        |v, neg| {
            let m = (v >> 1) as i16;
            if neg { m.wrapping_neg() } else { m }
        }
    }
    #[inline(always)]
    fn out(v: i16, f: &Fuse) -> i32 {
        i32::out(v.into(), f)
    }
    #[inline(always)]
    fn rct([a, b, c]: [i16; 3]) -> [i16; 3] {
        let g = a.wrapping_sub(b.wrapping_add(c) >> 2);
        [c.wrapping_add(g), g, b.wrapping_add(g)]
    }
    #[inline(always)]
    fn narrow(r: &[u64], mct: bool) -> bool {
        let max = i16::MAX as u64;
        r.iter().all(|&b| b <= max)
            && (!mct || r[1] + r[2] <= max && r[0] + (r[1] + r[2]) / 4 + r[1].max(r[2]) <= max)
    }
}

/// Inverse irreversible colour transform multipliers in units of 2^-15, the two above one
/// less the whole they add.
const ICT: [i16; 4] = [q15(0.402), q15(0.34413), q15(0.71414), q15(0.772)];

/// One over the unit of fixed samples, in units of 2^-15.
const PER: i16 = (32768 / fixed::UNIT) as i16;

/// The step of fixed samples as a shift up and a multiplier in units of 2^-15, where
/// dequantising is no more than that product.
fn plain(b: &BlockDecode) -> Option<(u32, i16)> {
    let step = 0.5 * b.delta;
    // The least shift that takes the step under one, from its exponent.
    let exp = (step.to_bits() >> 52 & 0x7FF) as i32 - 1023;
    let sh = (exp + 1).max(0) as u32;
    let m = (step * (1u64 << 15u32.saturating_sub(sh)) as f64 + 0.5).min(32767.0) as i16;
    (b.nz == 0.0 && step.is_normal() && step > 0.0 && sh <= 14).then_some((sh, m))
}

impl Coef for Fix {
    #[inline(always)]
    fn pairs8(
        out: &mut [u8],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        ))]
        if vectors() {
            let k = byte_bounds(f).filter(|k| k.iter().all(|k| i16::try_from(k[0]).is_ok()));
            if let Some(k) = k {
                // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
                return unsafe { pack::pairs_fix(out, lo, hi, k, mct, n) };
            }
        }
        let _ = (out, lo, hi, f, mct, n);
        0
    }
    #[inline(always)]
    fn pairs32(
        out: &mut [&mut [i32]],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if vectors()
            && let Some(k) = fix_int_bounds(f)
        {
            // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
            return unsafe { pack::pairs32_fix(out, lo, hi, k, mct, n) };
        }
        let _ = (out, lo, hi, f, mct, n);
        0
    }
    #[inline(always)]
    fn word(b: &BlockDecode) -> impl Fn(u32) -> Fix {
        let conv = Self::conv(b);
        move |w| conv((w << 1 >> 1) as u64, w >> 31 != 0)
    }
    fn conv(b: &BlockDecode) -> impl Fn(u64, bool) -> Fix {
        let (nz, delta, plain) = (b.nz, b.delta, plain(b));
        // Words past 16 bits: the step as a multiplier of about 30 bits and a shift, so that
        // the product of a word under 2^31 fits 64 bits.
        let wide = plain.map(|_| {
            let step = 0.5 * delta;
            let sh = (30 - (step.to_bits() >> 52 & 0x7FF) as i32 + 1023).clamp(1, 62) as u32;
            ((step * (1u64 << sh) as f64).round() as i64, sh)
        });
        move |v, neg| match plain {
            // As `scale16` has the words that fit it, so that it makes no difference
            // which of the two a word goes through.
            Some((sh, m)) if v <= i16::MAX as u64 => {
                let s = if neg { -(v as i16) } else { v as i16 };
                Fix(mulhrs(s.wrapping_shl(sh), m))
            }
            _ if v == 0 => Fix(0),
            _ if v < 1 << 31 && wide.is_some() => {
                let (m, sh) = wide.expect("checked");
                let x = ((v as i64 * m + (1 << (sh - 1))) >> sh).min(i16::MAX as i64) as i16;
                Fix(if neg { -x } else { x })
            }
            _ => {
                let x = (v as f64 * 0.5 - nz) * delta;
                Fix((if neg { -x } else { x }).round() as i16)
            }
        }
    }
    #[inline(always)]
    fn scale16(src: &[i16], dst: &mut [Fix], b: &BlockDecode) -> Option<bool> {
        let (sh, m) = plain(b)?;
        let dst = fixed::raw_mut(dst);
        let n = src.len().min(dst.len());
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        ))]
        let (done, mut any) = match vectors() {
            false => (0, 0),
            // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
            true => unsafe { pack::scale_fix(&src[..n], &mut dst[..n], sh, m) },
        };
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        )))]
        let (done, mut any) = (0, 0);
        for (d, &s) in dst[done..n].iter_mut().zip(&src[done..n]) {
            any |= s;
            *d = mulhrs(s.wrapping_shl(sh), m);
        }
        Some(any == 0)
    }
    #[inline(always)]
    fn out(v: Fix, f: &Fuse) -> i32 {
        (mulhrs(v.0, PER) as i64 + f.whole).clamp(f.lo, f.hi) as i32
    }
    /// Sums saturate, and a sum that does lands, with what is still added to it, a quarter
    /// of the range or more outside zero: far beyond where 8-bit samples are clamped.
    #[inline(always)]
    fn rct([y, cb, cr]: [Fix; 3]) -> [Fix; 3] {
        let (y, cb, cr) = (y.0, cb.0, cr.0);
        [
            y.saturating_add(cr).saturating_add(mulhrs(cr, ICT[0])),
            y.saturating_sub(mulhrs(cb, ICT[1]))
                .saturating_sub(mulhrs(cr, ICT[2])),
            y.saturating_add(cb).saturating_add(mulhrs(cb, ICT[3])),
        ]
        .map(Fix)
    }
    #[inline(always)]
    fn lower(src: &[f32], dst: &mut [Fix], gain: f32) -> bool {
        let dst = fixed::raw_mut(dst);
        let n = src.len().min(dst.len());
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        ))]
        let (done, mut any) = match vectors() {
            false => (0, 0),
            // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
            true => unsafe { pack::lower_fix(&src[..n], &mut dst[..n], gain) },
        };
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        )))]
        let (done, mut any) = (0, 0);
        for (d, &s) in dst[done..n].iter_mut().zip(&src[done..n]) {
            *d = (s * gain).round_ties_even() as i16;
            any |= *d;
        }
        any == 0
    }
}

/// Rows of [`Fix53`] as the rows of [`Fix`] they are, sample for sample.
fn fixes<'r>(rows: &'r [&[Fix53]]) -> &'r [&'r [Fix]] {
    // SAFETY: both are an `i16` and nothing else, so slices of them, and slices of those
    // slices, have one layout.
    unsafe { &*(rows as *const [&[Fix53]] as *const [&[Fix]]) }
}

/// The 16-bit irreversible 5/3 samples convert and come out as [`Fix`] does; only their
/// lifting differs.
impl Coef for Fix53 {
    #[inline(always)]
    fn fold(b: BlockDecode, band: &Band) -> BlockDecode {
        let mut b = super::image::folded::<Self>(b, band);
        b.delta *= fixed::UNIT as f64;
        b
    }
    #[inline(always)]
    fn pairs8(
        out: &mut [u8],
        lo: &[&[Fix53]],
        hi: &[&[Fix53]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        Fix::pairs8(out, fixes(lo), fixes(hi), f, mct, n)
    }
    #[inline(always)]
    fn pairs32(
        out: &mut [&mut [i32]],
        lo: &[&[Fix53]],
        hi: &[&[Fix53]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        Fix::pairs32(out, fixes(lo), fixes(hi), f, mct, n)
    }
    #[inline(always)]
    fn word(b: &BlockDecode) -> impl Fn(u32) -> Fix53 {
        let word = Fix::word(b);
        move |w| Fix53(word(w).0)
    }
    fn conv(b: &BlockDecode) -> impl Fn(u64, bool) -> Fix53 {
        let conv = Fix::conv(b);
        move |v, neg| Fix53(conv(v, neg).0)
    }
    #[inline(always)]
    fn scale16(src: &[i16], dst: &mut [Fix53], b: &BlockDecode) -> Option<bool> {
        // SAFETY: as in `fixes`.
        let dst = unsafe { &mut *(dst as *mut [Fix53] as *mut [Fix]) };
        Fix::scale16(src, dst, b)
    }
    #[inline(always)]
    fn out(v: Fix53, f: &Fuse) -> i32 {
        Fix::out(Fix(v.0), f)
    }
    #[inline(always)]
    fn rct([y, cb, cr]: [Fix53; 3]) -> [Fix53; 3] {
        Fix::rct([Fix(y.0), Fix(cb.0), Fix(cr.0)]).map(|v| Fix53(v.0))
    }
}

/// The irreversible 5/3 kernel's samples convert and come out as plain single floats do.
impl Coef for dwt::Irr53s {
    #[inline(always)]
    fn word(b: &BlockDecode) -> impl Fn(u32) -> Self {
        let f = f32::word(b);
        move |w| Self(f(w))
    }
    fn conv(b: &BlockDecode) -> impl Fn(u64, bool) -> Self {
        let f = f32::conv(b);
        move |v, neg| Self(f(v, neg))
    }
    #[inline(always)]
    fn out(v: Self, f: &Fuse) -> i32 {
        f32::out(v.0, f)
    }
    #[inline(always)]
    fn rct([y, cb, cr]: [Self; 3]) -> [Self; 3] {
        f32::rct([y.0, cb.0, cr.0]).map(Self)
    }
    #[inline(always)]
    fn scale16(src: &[i16], dst: &mut [Self], b: &BlockDecode) -> Option<bool> {
        f32::scale16(src, dwt::Irr53s::plain(dst), b)
    }
    #[inline(always)]
    fn pairs8(
        out: &mut [u8],
        lo: &[&[Self]],
        hi: &[&[Self]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        let l: [&[f32]; 3] = std::array::from_fn(|j| lo.get(j).map_or(&[][..], |v| floats(v)));
        let h: [&[f32]; 3] = std::array::from_fn(|j| hi.get(j).map_or(&[][..], |v| floats(v)));
        pairs_f32(out, &l[..lo.len()], &h[..hi.len()], f, mct, n)
    }
    #[inline(always)]
    fn pairs32(
        out: &mut [&mut [i32]],
        lo: &[&[Self]],
        hi: &[&[Self]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        let l: [&[f32]; 3] = std::array::from_fn(|j| lo.get(j).map_or(&[][..], |v| floats(v)));
        let h: [&[f32]; 3] = std::array::from_fn(|j| hi.get(j).map_or(&[][..], |v| floats(v)));
        pairs32_f32(out, &l[..lo.len()], &h[..hi.len()], f, mct, n)
    }
    #[inline(always)]
    fn pairs16(out: &mut [u16], lo: &[Self], hi: &[Self], f: &Fuse, n: usize) -> usize {
        pairs16_f32(out, floats(lo), floats(hi), f, n)
    }
    #[inline(always)]
    fn pairs48(
        out: &mut [u8],
        lo: [&[Self]; 3],
        hi: [&[Self]; 3],
        f: &[Fuse],
        mct: bool,
        big: bool,
        n: usize,
    ) -> usize {
        pairs48_f32(out, lo.map(floats), hi.map(floats), f, mct, big, n)
    }
}

/// The stand-in for single floats where a multiply-add is not rounded once by the processor:
/// its samples convert and come out as plain single floats do.
#[cfg(target_arch = "x86_64")]
impl Coef for dwt::Soft {
    const PANELS: usize = 2;
    #[inline(always)]
    fn word(b: &BlockDecode) -> impl Fn(u32) -> Self {
        let f = f32::word(b);
        move |w| Self(f(w))
    }
    fn conv(b: &BlockDecode) -> impl Fn(u64, bool) -> Self {
        let f = f32::conv(b);
        move |v, neg| Self(f(v, neg))
    }
    #[inline(always)]
    fn out(v: Self, f: &Fuse) -> i32 {
        f32::out(v.0, f)
    }
    #[inline(always)]
    fn rct([y, cb, cr]: [Self; 3]) -> [Self; 3] {
        let (y, cb, cr) = (y.0, cb.0, cr.0);
        [
            dwt::once(cr, 1.402, y),
            dwt::once(cr, -0.71414, dwt::once(cb, -0.34413, y)),
            dwt::once(cb, 1.772, y),
        ]
        .map(Self)
    }
    #[inline(always)]
    fn scale16(src: &[i16], dst: &mut [Self], b: &BlockDecode) -> Option<bool> {
        f32::scale16(src, dwt::Soft::plain(dst), b)
    }
    #[inline(always)]
    fn pairs8(
        out: &mut [u8],
        lo: &[&[Self]],
        hi: &[&[Self]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        let l: [&[f32]; 3] =
            std::array::from_fn(|j| lo.get(j).map_or(&[][..], |v| dwt::Soft::floats(v)));
        let h: [&[f32]; 3] =
            std::array::from_fn(|j| hi.get(j).map_or(&[][..], |v| dwt::Soft::floats(v)));
        pairs_f32(out, &l[..lo.len()], &h[..hi.len()], f, mct, n)
    }
    #[inline(always)]
    fn pairs32(
        out: &mut [&mut [i32]],
        lo: &[&[Self]],
        hi: &[&[Self]],
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> usize {
        let l: [&[f32]; 3] =
            std::array::from_fn(|j| lo.get(j).map_or(&[][..], |v| dwt::Soft::floats(v)));
        let h: [&[f32]; 3] =
            std::array::from_fn(|j| hi.get(j).map_or(&[][..], |v| dwt::Soft::floats(v)));
        pairs32_f32(out, &l[..lo.len()], &h[..hi.len()], f, mct, n)
    }
    #[inline(always)]
    fn pairs16(out: &mut [u16], lo: &[Self], hi: &[Self], f: &Fuse, n: usize) -> usize {
        pairs16_f32(out, dwt::Soft::floats(lo), dwt::Soft::floats(hi), f, n)
    }
    #[inline(always)]
    fn pairs48(
        out: &mut [u8],
        lo: [&[Self]; 3],
        hi: [&[Self]; 3],
        f: &[Fuse],
        mct: bool,
        big: bool,
        n: usize,
    ) -> usize {
        let (lo, hi) = (lo.map(dwt::Soft::floats), hi.map(dwt::Soft::floats));
        pairs48_f32(out, lo, hi, f, mct, big, n)
    }
}

/// Samples of the irreversible 5/3 kernel as the plain floats they are.
fn floats(v: &[dwt::Irr53s]) -> &[f32] {
    // SAFETY: Irr53s is a transparent f32, so the slices have one layout.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) }
}

macro_rules! float {
    ($($t:ty: $out:expr, $pairs:expr, $pairs16:expr, $pairs32:expr, $pairs48:expr),*) => {$(
        impl Coef for $t {
            const PANELS: usize = 2;
            #[inline(always)]
            fn word(b: &BlockDecode) -> impl Fn(u32) -> $t {
                let (nz, delta) = (b.nz as $t, b.delta as $t);
                move |w| {
                    let v = (w << 1 >> 1) as i32;
                    let x = v as $t * 0.5 - nz;
                    let x = (if (w as i32) < 0 { -x } else { x }) * delta;
                    if v == 0 {
                        0.0
                    } else {
                        x
                    }
                }
            }
            fn conv(b: &BlockDecode) -> impl Fn(u64, bool) -> $t {
                let (nz, delta) = (b.nz as $t, b.delta as $t);
                move |v, neg| {
                    let x = v as $t * 0.5 - nz;
                    let x = (if neg { -x } else { x }) * delta;
                    if v == 0 {
                        0.0
                    } else {
                        x
                    }
                }
            }
            #[inline(always)]
            fn scale16(src: &[i16], dst: &mut [$t], b: &BlockDecode) -> Option<bool> {
                if b.nz != 0.0 {
                    return None;
                }
                let step = (0.5 * b.delta) as $t;
                let mut any = 0;
                for (d, &s) in dst.iter_mut().zip(src) {
                    any |= s;
                    *d = s as $t * step;
                }
                Some(any == 0)
            }
            #[inline(always)]
            fn out(v: $t, f: &Fuse) -> i32 {
                $out(v, f)
            }
            #[inline(always)]
            fn pairs8(
                out: &mut [u8],
                lo: &[&[$t]],
                hi: &[&[$t]],
                f: &[Fuse],
                mct: bool,
                n: usize,
            ) -> usize {
                $pairs(out, lo, hi, f, mct, n)
            }
            #[inline(always)]
            fn pairs16(out: &mut [u16], lo: &[$t], hi: &[$t], f: &Fuse, n: usize) -> usize {
                $pairs16(out, lo, hi, f, n)
            }
            #[inline(always)]
            fn pairs32(
                out: &mut [&mut [i32]],
                lo: &[&[$t]],
                hi: &[&[$t]],
                f: &[Fuse],
                mct: bool,
                n: usize,
            ) -> usize {
                $pairs32(out, lo, hi, f, mct, n)
            }
            #[inline(always)]
            fn pairs48(
                out: &mut [u8],
                lo: [&[$t]; 3],
                hi: [&[$t]; 3],
                f: &[Fuse],
                mct: bool,
                big: bool,
                n: usize,
            ) -> usize {
                $pairs48(out, lo, hi, f, mct, big, n)
            }
            #[inline(always)]
            fn rct([y, cb, cr]: [$t; 3]) -> [$t; 3] {
                [
                    cr.madd(1.402, y),
                    cr.madd(-0.71414, cb.madd(-0.34413, y)),
                    cb.madd(1.772, y),
                ]
            }
        }
    )*};
}

/// `x` rounded half away from zero. WebAssembly has no instruction for it and calls a routine
/// instead; it has one that drops the fraction, which after adding the largest number under a
/// half gives the same for every `x` there is.
#[inline(always)]
fn round(x: f32) -> f32 {
    #[cfg(target_arch = "wasm32")]
    return half_away(x);
    #[cfg(not(target_arch = "wasm32"))]
    x.round()
}

#[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
#[inline(always)]
fn half_away(x: f32) -> f32 {
    (x + 0.499_999_97_f32.copysign(x)).trunc()
}

float!(
    f32: |v: f32, f: &Fuse| {
        let [shift, lo, hi] = f.single;
        // SAFETY: the value lies between `lo` and `hi`, limits of a sample that an `i32` holds;
        // `max` turns a NaN into `lo`.
        unsafe { round(v + shift).max(lo).min(hi).to_int_unchecked() }
    }, pairs_f32, pairs16_f32, pairs32_f32, pairs48_f32,
    f64: |v: f64, f: &Fuse| ((v + f.shift).round() as i64).clamp(f.lo, f.hi) as i32,
    |_: &mut [u8], _: &[&[f64]], _: &[&[f64]], _: &[Fuse], _: bool, _: usize| 0,
    |_: &mut [u16], _: &[f64], _: &[f64], _: &Fuse, _: usize| 0,
    |_: &mut [&mut [i32]], _: &[&[f64]], _: &[&[f64]], _: &[Fuse], _: bool, _: usize| 0,
    |_: &mut [u8], _: [&[f64]; 3], _: [&[f64]; 3], _: &[Fuse], _: bool, _: bool, _: usize| 0
);

#[inline(always)]
fn pairs32_f32(
    out: &mut [&mut [i32]],
    lo: &[&[f32]],
    hi: &[&[f32]],
    f: &[Fuse],
    mct: bool,
    n: usize,
) -> usize {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if vectors()
        && f.len() >= out.len()
        && f[..out.len()]
            .iter()
            .all(|f| f.single[1] >= 0.0 && f.single[2] <= 65535.0)
    {
        let k = std::array::from_fn(|j| f.get(j).map_or([0.0; 3], |f| f.single));
        // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
        return unsafe { pack::pairs32_f32(out, lo, hi, k, mct, n) };
    }
    let _ = (out, lo, hi, f, mct, n);
    0
}

#[inline(always)]
fn pairs48_f32(
    out: &mut [u8],
    lo: [&[f32]; 3],
    hi: [&[f32]; 3],
    f: &[Fuse],
    mct: bool,
    big: bool,
    n: usize,
) -> usize {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    ))]
    if vectors()
        && f.len() == 3
        && f.iter()
            .all(|f| f.single[1] >= 0.0 && f.single[2] <= 65535.0)
    {
        let k = std::array::from_fn(|j| f[j].single);
        // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
        return unsafe { pack::pairs48_f32(out, lo, hi, k, mct, big, n) };
    }
    let _ = (out, lo, hi, f, mct, big, n);
    0
}

#[inline(always)]
fn pairs16_f32(out: &mut [u16], lo: &[f32], hi: &[f32], f: &Fuse, n: usize) -> usize {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    ))]
    if vectors() && f.single[1] >= 0.0 && f.single[2] <= 65535.0 {
        // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
        return unsafe { pack::pairs16_f32(out, lo, hi, f.single, n) };
    }
    let _ = (out, lo, hi, f, n);
    0
}

#[inline(always)]
fn pairs_f32(
    out: &mut [u8],
    lo: &[&[f32]],
    hi: &[&[f32]],
    f: &[Fuse],
    mct: bool,
    n: usize,
) -> usize {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    ))]
    if vectors() && f.iter().all(|f| f.single[1] >= 0.0 && f.single[2] <= 255.0) {
        let k = std::array::from_fn(|j| f.get(j).map_or([0.0; 3], |f| f.single));
        // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
        return unsafe { pack::pairs_f32(out, lo, hi, k, mct, n) };
    }
    let _ = (out, lo, hi, f, mct, n);
    0
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Place {
    pub(super) w: usize,
    pub(super) sx: usize,
    pub(super) sy: usize,
    pub(super) dx: usize,
    pub(super) dy: usize,
    pub(super) n: usize,
    pub(super) rows: usize,
}

impl Place {
    pub(super) fn new(rect: Rect, need: Rect, spec: &OutputSpec) -> Option<Place> {
        let comp = Rect {
            x0: spec.ox,
            y0: spec.oy,
            x1: spec.ox + spec.width,
            y1: spec.oy + spec.height,
        };
        let r = need.intersect(&comp);
        (!r.is_empty()).then(|| Place {
            w: rect.width() as usize,
            sx: (r.x0 - rect.x0) as usize,
            sy: (r.y0 - rect.y0) as usize,
            dx: (r.x0 - comp.x0) as usize,
            dy: (r.y0 - comp.y0) as usize,
            n: r.width() as usize,
            rows: r.height() as usize,
        })
    }

    pub(super) fn row<'a>(&self, out: &'a Rows<i32>, y: usize) -> &'a mut [i32] {
        out.segment(self.dx, self.dy + y, self.n)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Fuse {
    pub(super) shift: f64,
    pub(super) whole: i64,
    pub(super) lo: i64,
    pub(super) hi: i64,
    single: [f32; 3],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    int: Option<[i32; 3]>,
    /// The level shift and the bounds less it, where all three fit.
    early: Option<[i32; 3]>,
}

impl Fuse {
    pub(super) fn new(shift: f64, lo: i64, hi: i64) -> Fuse {
        Fuse {
            shift,
            whole: shift as i64,
            lo,
            hi,
            single: [
                shift as f32,
                (lo as f32).max(i32::MIN as f32),
                (hi as f32).min(2_147_483_520.0),
            ],
            int: match [shift as i64, lo, hi].map(i32::try_from) {
                [Ok(a), Ok(b), Ok(c)] => Some([a, b, c]),
                _ => None,
            },
            early: match [shift as i64, lo - shift as i64, hi - shift as i64].map(i32::try_from) {
                [Ok(a), Ok(b), Ok(c)] if lo <= hi => Some([a, b, c]),
                _ => None,
            },
        }
    }
}

fn fused_one<T: Coef>(
    row: impl Fn(usize, &mut [T]) + Sync,
    w: usize,
    p: Place,
    s: &Fuse,
    out: &Rows<i32>,
) {
    (0..p.rows)
        .into_par_iter()
        .with_min_len(super::task(w))
        .for_each_init(
            || vec![T::default(); w],
            |tmp, y| {
                row(p.sy + y, tmp);
                wide(
                    #[inline(always)]
                    || T::put(p.row(out, y), &tmp[p.sx..p.sx + p.n], s),
                );
            },
        );
}

fn fused_three<T: Coef>(
    row: impl Fn(usize, usize, &mut [T]) + Sync,
    w: usize,
    p: Place,
    s: [&Fuse; 3],
    out: &[Rows<i32>],
) {
    (0..p.rows)
        .into_par_iter()
        .with_min_len(super::task(w))
        .for_each_init(
            || [(); 3].map(|_| vec![T::default(); w]),
            |[t0, t1, t2], y| {
                row(0, p.sy + y, t0);
                row(1, p.sy + y, t1);
                row(2, p.sy + y, t2);
                wide(
                    #[inline(always)]
                    || {
                        T::mct(t0, t1, t2);
                        for (t, (o, s)) in [&*t0, &*t1, &*t2].into_iter().zip(out.iter().zip(s)) {
                            T::put(p.row(o, y), &t[p.sx..p.sx + p.n], s);
                        }
                    },
                );
            },
        );
}

pub(super) fn fuse_output(
    lazy: &[Option<Lazy>],
    out: &[Rows<i32>],
    specs: &[OutputSpec],
    sinks: &[Option<Fuse>],
    mct: bool,
) -> Vec<bool> {
    let mut done = vec![false; lazy.len()];
    let place = |j: usize| -> Option<(Place, dwt::Level)> {
        let l = lazy.get(j)?.as_ref()?;
        let level = l.level?;
        sinks.get(j)?.as_ref()?;
        out.get(j)?;
        Some((Place::new(l.rect, l.need, specs.get(j)?)?, level))
    };
    if mct {
        let ps: Vec<_> = (0..3).map(place).collect();
        let same = ps.iter().all(|p| {
            p.is_some_and(|(p, l)| {
                let (p0, l0) = ps[0].expect("checked");
                p == p0 && l.w == l0.w && l.h == l0.h
            })
        });
        if same {
            let (p, l) = ps[0].expect("checked");
            let s = [0, 1, 2].map(|j| sinks[j].as_ref().expect("checked"));
            let src = [0, 1, 2].map(|j| &lazy[j].as_ref().expect("checked").samples);
            if l.xs && ps.iter().all(|q| q == &Some((p, l))) {
                let ran = pack32_three::<i16>(src, (p, l), s, out)
                    || pack32_three::<Fix>(src, (p, l), s, out)
                    || pack32_three::<i32>(src, (p, l), s, out)
                    || pack32_three::<f32>(src, (p, l), s, out)
                    || pack32_three::<i64>(src, (p, l), s, out)
                    || pack32_three::<f64>(src, (p, l), s, out);
                if ran {
                    done[..3].fill(true);
                }
            } else if let (Some(x), Some(y), Some(z)) =
                (i32::vec(src[0]), i32::vec(src[1]), i32::vec(src[2]))
            {
                let v = [x, y, z];
                fused_three(|j, r, t| dwt::level_row(v[j], l, r, t), l.w, p, s, out);
                done[..3].fill(true);
            } else if let (Some(x), Some(y), Some(z)) =
                (i64::vec(src[0]), i64::vec(src[1]), i64::vec(src[2]))
            {
                let v = [x, y, z];
                fused_three(|j, r, t| dwt::level_row(v[j], l, r, t), l.w, p, s, out);
                done[..3].fill(true);
            } else if let (Some(x), Some(y), Some(z)) =
                (i16::vec(src[0]), i16::vec(src[1]), i16::vec(src[2]))
            {
                let v = [x, y, z];
                fused_three(|j, r, t| dwt::level_row(v[j], l, r, t), l.w, p, s, out);
                done[..3].fill(true);
            } else if let (Some(x), Some(y), Some(z)) =
                (f64::vec(src[0]), f64::vec(src[1]), f64::vec(src[2]))
            {
                let v = [x, y, z];
                fused_three(|j, r, t| dwt::level_row(v[j], l, r, t), l.w, p, s, out);
                done[..3].fill(true);
            } else if let (Some(x), Some(y), Some(z)) =
                (f32::vec(src[0]), f32::vec(src[1]), f32::vec(src[2]))
            {
                let v = [x, y, z];
                fused_three(|j, r, t| dwt::level_row(v[j], l, r, t), l.w, p, s, out);
                done[..3].fill(true);
            } else if let (Some(x), Some(y), Some(z)) =
                (Fix::vec(src[0]), Fix::vec(src[1]), Fix::vec(src[2]))
            {
                let v = [x, y, z];
                fused_three(|j, r, t| dwt::level_row(v[j], l, r, t), l.w, p, s, out);
                done[..3].fill(true);
            }
        }
    }
    for j in if mct { 3 } else { 0 }..lazy.len() {
        let Some((p, l)) = place(j) else {
            continue;
        };
        let s = sinks[j].as_ref().expect("checked");
        let src = &lazy[j].as_ref().expect("checked").samples;
        if l.xs {
            let ran = pack32_one::<i16>(src, (p, l), s, &out[j])
                || pack32_one::<Fix>(src, (p, l), s, &out[j])
                || pack32_one::<i32>(src, (p, l), s, &out[j])
                || pack32_one::<f32>(src, (p, l), s, &out[j])
                || pack32_one::<i64>(src, (p, l), s, &out[j])
                || pack32_one::<f64>(src, (p, l), s, &out[j]);
            if ran {
                done[j] = true;
                continue;
            }
        }
        match src {
            Samples::Int(v) => fused_one(|r, t| dwt::level_row(v, l, r, t), l.w, p, s, &out[j]),
            Samples::Long(v) => fused_one(|r, t| dwt::level_row(v, l, r, t), l.w, p, s, &out[j]),
            Samples::Short(v) => fused_one(|r, t| dwt::level_row(v, l, r, t), l.w, p, s, &out[j]),
            Samples::Float(v) => fused_one(|r, t| dwt::level_row(v, l, r, t), l.w, p, s, &out[j]),
            Samples::Single(v) => fused_one(|r, t| dwt::level_row(v, l, r, t), l.w, p, s, &out[j]),
            Samples::Fixed(v) => fused_one(|r, t| dwt::level_row(v, l, r, t), l.w, p, s, &out[j]),
        }
        done[j] = true;
    }
    done
}

fn pack32_one<T: Whole>(
    src: &Samples,
    (p, l): (Place, dwt::Level),
    f: &Fuse,
    out: &Rows<i32>,
) -> bool {
    let Some(v) = T::vec(src) else {
        return false;
    };
    let f = [*f];
    (0..p.rows)
        .into_par_iter()
        .with_min_len(super::task(l.w))
        .for_each(|y| {
            let at = dwt::level_at(l, p.sy + y) * l.w;
            let row = &v[at..at + l.w];
            let o = p.row(out, y);
            wide(
                #[inline(always)]
                || pack32(&mut [o], &[row], l, p.sx, &f, false),
            );
        });
    true
}

fn pack32_three<T: Whole>(
    src: [&Samples; 3],
    (p, l): (Place, dwt::Level),
    f: [&Fuse; 3],
    out: &[Rows<i32>],
) -> bool {
    let Some(v) = src.into_iter().map(T::vec).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let f = [*f[0], *f[1], *f[2]];
    (0..p.rows)
        .into_par_iter()
        .with_min_len(super::task(l.w))
        .for_each(|y| {
            let at = dwt::level_at(l, p.sy + y) * l.w;
            let lines = [
                &v[0][at..at + l.w],
                &v[1][at..at + l.w],
                &v[2][at..at + l.w],
            ];
            let (o0, o1, o2) = (p.row(&out[0], y), p.row(&out[1], y), p.row(&out[2], y));
            wide(
                #[inline(always)]
                || pack32(&mut [o0, o1, o2], &lines, l, p.sx, &f, true),
            );
        });
    true
}

/// [`fuse_output`] of all the components at once into rows of interleaved 8-bit pixels, gray
/// or of three components, packed as [`TileRow::bytes`] packs them. Whether it could: the
/// components must all wait on a last level of one shape that splits across, in samples of
/// one type, and go to one place.
pub(super) fn fuse_bytes(
    lazy: &[Option<Lazy>],
    rows: &Rows<u8>,
    specs: &[OutputSpec],
    sinks: &[Option<Fuse>],
    mct: bool,
) -> bool {
    let n = lazy.len();
    if !matches!(n, 1 | 3) || specs.len() != n || sinks.len() != n {
        return false;
    }
    let part = |j: usize| {
        let c = lazy[j].as_ref()?;
        let level = c.level.filter(|l| l.xs)?;
        Some((c, Place::new(c.rect, c.need, &specs[j])?, level, sinks[j]?))
    };
    let Some(parts) = (0..n).map(part).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let (_, p, l, _) = parts[0];
    if parts.iter().any(|x| x.1 != p || x.2 != l) {
        return false;
    }
    let f: Vec<Fuse> = parts.iter().map(|x| x.3).collect();
    let src: Vec<&Samples> = parts.iter().map(|x| &x.0.samples).collect();
    fn run<T: Whole>(
        src: &[&Samples],
        (p, l): (Place, dwt::Level),
        f: &[Fuse],
        mct: bool,
        rows: &Rows<u8>,
    ) -> bool {
        let Some(v) = src.iter().map(|s| T::vec(s)).collect::<Option<Vec<_>>>() else {
            return false;
        };
        let n = v.len();
        (0..p.rows)
            .into_par_iter()
            .with_min_len(super::task(l.w))
            .for_each(|y| {
                let at = dwt::level_at(l, p.sy + y) * l.w;
                let lines: [&[T]; 3] = std::array::from_fn(|j| &v[j.min(n - 1)][at..at + l.w]);
                let out = rows.segment(p.dx * n, p.dy + y, p.n * n);
                wide(
                    #[inline(always)]
                    || pack8(out, &lines[..n], l, p.sx, f, mct),
                );
            });
        true
    }
    let (at, mct) = ((p, l), mct && n == 3);
    run::<i16>(&src, at, &f, mct, rows)
        || run::<Fix>(&src, at, &f, mct, rows)
        || run::<i32>(&src, at, &f, mct, rows)
        || run::<f32>(&src, at, &f, mct, rows)
        || run::<f64>(&src, at, &f, mct, rows)
}

impl TileRow<'_> {
    pub(super) fn output<T: Coef>(
        &self,
        p: usize,
        i: usize,
        chains: &[&Chain<T>],
        ws: &[Window],
        specs: &[OutputSpec],
        dst: &Dst,
    ) {
        let dst = match dst {
            Dst::Planes(d) => d,
            Dst::Bytes(rows, wide, big) => {
                return self.bytes(p, i, chains, ws, specs, rows, (*wide, *big));
            }
            Dst::Slim(_) => unreachable!("narrow planes are filled from whole rows"),
        };
        let prep = &self.preps[p];
        let place = |j: usize| {
            let rect = ws[j].res.last()?.rect;
            Place::new(rect, self.need(p, &prep.codings[j], i), specs.get(j)?)
        };
        let fuse = |j: usize| prep.sinks[j].as_ref().expect("checked sink");
        let mut from = 0;
        if prep.mct3 {
            if let Some(pl) = place(0).filter(|pl| place(1) == Some(*pl) && place(2) == Some(*pl)) {
                let f = [0, 1, 2].map(|j| *fuse(j));
                let mut tmp = Vec::new();
                (0..pl.rows).for_each(|y| {
                    let tmp = &mut tmp;
                    wide(
                        #[inline(always)]
                        || {
                            let src = [0, 1, 2].map(|j| chains[j].line(pl.sy + y));
                            let l = src[0].1;
                            if src[1].1 == l && src[2].1 == l {
                                let (o0, o1, o2) =
                                    (pl.row(&dst[0], y), pl.row(&dst[1], y), pl.row(&dst[2], y));
                                pack32(
                                    &mut [o0, o1, o2],
                                    &[src[0].0, src[1].0, src[2].0],
                                    l,
                                    pl.sx,
                                    &f,
                                    true,
                                );
                                return;
                            }
                            tmp.clear();
                            src.iter().for_each(|s| tmp.extend_from_slice(s.0));
                            let (a, rest) = tmp.split_at_mut(l.w);
                            let (b, c) = rest.split_at_mut(l.w);
                            T::mct(a, b, c);
                            for (j, row) in tmp.chunks_exact(l.w).enumerate() {
                                let f = f[j];
                                put_row(pl.row(&dst[j], y), row, l, pl.sx, |v| T::out(v, &f));
                            }
                        },
                    )
                });
            }
            from = 3;
        }
        for (j, chain) in chains.iter().enumerate().skip(from) {
            let (Some(pl), Some(out)) = (place(j), dst.get(j)) else {
                continue;
            };
            let f = fuse(j);
            let zero = T::out(T::default(), f);
            (0..pl.rows).for_each(|y| {
                if chain.zero(pl.sy + y) {
                    return pl.row(out, y).fill(zero);
                }
                let (src, l) = chain.line(pl.sy + y);
                wide(
                    #[inline(always)]
                    || {
                        let f = [*f];
                        pack32(&mut [pl.row(out, y)], &[src], l, pl.sx, &f, false)
                    },
                );
            });
        }
    }
}

#[inline(always)]
fn put_row<T: Copy, O>(out: &mut [O], row: &[T], l: dwt::Level, sx: usize, g: impl Fn(T) -> O) {
    let (lo, hi) = row.split_at(l.nl);
    let mut out = out;
    let mut x = sx + l.px;
    if x % 2 == 1 {
        let Some((first, rest)) = out.split_first_mut() else {
            return;
        };
        *first = g(hi[x / 2]);
        out = rest;
        x += 1;
    }
    let (lo, hi) = (&lo[(x - 2 * l.px) / 2..], &hi[x / 2..]);
    let (pairs, tail) = out.as_chunks_mut::<2>();
    for ((p, &a), &b) in pairs.iter_mut().zip(lo).zip(hi) {
        *p = [g(a), g(b)];
    }
    if let [t] = tail {
        *t = g(lo[pairs.len()]);
    }
}

/// Pairs that every packing kernel takes whole. A row's last pairs, too few for a kernel,
/// are packed once more together with the ones before them, which gives those the same
/// samples again, rather than one at a time.
const WHOLE: usize = 16;

/// [`put_row`] of one component into 16-bit words.
#[inline(always)]
fn put16<T: Coef>(out: &mut [u16], row: &[T], l: dwt::Level, sx: usize, f: &Fuse) {
    let g = |v| T::out(v, f) as u16;
    let (lo, hi) = row.split_at(l.nl);
    let mut out = out;
    let mut x = sx + l.px;
    if x % 2 == 1 {
        let Some((first, rest)) = out.split_first_mut() else {
            return;
        };
        *first = g(hi[x / 2]);
        out = rest;
        x += 1;
    }
    let (lo, hi) = (&lo[(x - 2 * l.px) / 2..], &hi[x / 2..]);
    let n = (out.len() / 2).min(lo.len()).min(hi.len());
    let mut done = T::pairs16(out, lo, hi, f, n);
    if (1..n).contains(&done) && n >= WHOLE {
        let at = n - WHOLE;
        if T::pairs16(&mut out[2 * at..], &lo[at..], &hi[at..], f, WHOLE) == WHOLE {
            done = n;
        }
    }
    let (pairs, tail) = out.as_chunks_mut::<2>();
    for ((p, &a), &b) in pairs.iter_mut().zip(lo).zip(hi).skip(done) {
        *p = [g(a), g(b)];
    }
    if let [t] = tail {
        *t = g(lo[pairs.len()]);
    }
}

/// Where synthesised rows go: one `i32` plane per component, or interleaved samples of two
/// bytes each when wide (big-endian when big), else one; or planes of samples at their own
/// size, which take finished rows only.
pub(super) enum Dst {
    Planes(Vec<Rows<i32>>),
    Bytes(Rows<u8>, bool, bool),
    Slim(Vec<Slim>),
}

/// A plane of samples of up to 8 bits or of up to 16, signed ones in two's complement.
pub(super) enum Slim {
    B(Rows<u8>),
    H(Rows<u16>),
}

impl TileRow<'_> {
    #[allow(clippy::too_many_arguments)]
    fn bytes<T: Coef>(
        &self,
        p: usize,
        i: usize,
        chains: &[&Chain<T>],
        ws: &[Window],
        specs: &[OutputSpec],
        rows: &Rows<u8>,
        (two, big): (bool, bool),
    ) {
        let prep = &self.preps[p];
        let n = chains.len().min(specs.len());
        let Some(pl) = ws[0]
            .res
            .last()
            .and_then(|r| Place::new(r.rect, self.need(p, &prep.codings[0], i), &specs[0]))
        else {
            return;
        };
        let f: Vec<Fuse> = (0..n)
            .map(|j| *prep.sinks[j].as_ref().expect("checked sink"))
            .collect();
        let size = n * (1 + two as usize);
        if !two && (n == 1 || n == 3) {
            let mct = prep.mct3 && n == 3;
            for y in 0..pl.rows {
                let out = rows.segment(pl.dx * size, pl.dy + y, pl.n * size);
                let src: [_; 3] = std::array::from_fn(|j| chains[j.min(n - 1)].line(pl.sy + y));
                let lines = src.map(|s| s.0);
                wide(
                    #[inline(always)]
                    || pack8(out, &lines[..n], src[0].1, pl.sx, &f, mct),
                );
            }
            return;
        }
        let mut tmp = Vec::new();
        let mut narrow: [Vec<u8>; 3] = Default::default();
        let mut deep: Vec<Vec<u16>> = Vec::new();
        for y in 0..pl.rows {
            let out = rows.segment(pl.dx * size, pl.dy + y, pl.n * size);
            wide(
                #[inline(always)]
                || {
                    let l = chains[0].line(pl.sy + y).1;
                    let mct = prep.mct3 && n >= 3;
                    if two && n == 3 {
                        let lines = std::array::from_fn(|j| chains[j].line(pl.sy + y).0);
                        if pack48(out, lines, l, pl.sx, &f, mct, big) {
                            return;
                        }
                    }
                    if mct {
                        tmp.clear();
                        (0..n).for_each(|j| tmp.extend_from_slice(chains[j].line(pl.sy + y).0));
                        let (a, rest) = tmp.split_at_mut(l.w);
                        let (b, c) = rest.split_at_mut(l.w);
                        T::mct(a, b, &mut c[..l.w]);
                    }
                    let row = |j: usize| match mct {
                        true => &tmp[j * l.w..(j + 1) * l.w],
                        false => chains[j].line(pl.sy + y).0,
                    };
                    if !two {
                        let g = |j: usize| {
                            let f = f[j];
                            move |v| T::out(v, &f) as u8
                        };
                        if n == 1 {
                            return put_row(out, row(0), l, pl.sx, g(0));
                        }
                        let [r, gr, b] = &mut narrow;
                        for (j, d) in [&mut *r, &mut *gr, &mut *b].into_iter().enumerate() {
                            d.resize(pl.n, 0);
                            put_row(d, row(j), l, pl.sx, g(j));
                        }
                        for (p, ((&r, &g), &b)) in out
                            .as_chunks_mut::<3>()
                            .0
                            .iter_mut()
                            .zip(r.iter().zip(gr.iter()).zip(b.iter()))
                        {
                            *p = [r, g, b];
                        }
                        return;
                    }
                    deep.resize_with(n, Vec::new);
                    for (j, d) in deep.iter_mut().enumerate() {
                        d.resize(pl.n, 0);
                        put16(d, row(j), l, pl.sx, &f[j]);
                    }
                    weave16(out, &deep, big);
                },
            );
        }
    }
}

/// [`pack8`] for pixels of three samples of two bytes each, the high byte first when `big`.
/// Whether it wrote the row: only sample types with a kernel for the whole of it do.
#[inline(always)]
fn pack48<T: Coef>(
    out: &mut [u8],
    lines: [&[T]; 3],
    l: dwt::Level,
    sx: usize,
    f: &[Fuse],
    mct: bool,
    big: bool,
) -> bool {
    let pixel = |out: &mut [u8], at: usize| {
        let mut v = lines.map(|line| line[at]);
        if mct {
            v = T::rct(v);
        }
        for ((o, &v), f) in out.as_chunks_mut::<2>().0.iter_mut().zip(&v).zip(f) {
            let v = T::out(v, f) as u16;
            *o = match big {
                true => v.to_be_bytes(),
                false => v.to_le_bytes(),
            };
        }
    };
    let odd = (sx + l.px) % 2;
    let x = sx + l.px + odd;
    let (lo, hi) = ((x - 2 * l.px) / 2, l.nl + x / 2);
    let n = out.len().saturating_sub(6 * odd) / 12;
    let fit = n.min(l.nl.saturating_sub(lo)).min(l.w.saturating_sub(hi));
    let halves = |at: usize| lines.map(|line| &line[at..]);
    let body = &mut out[6 * odd..];
    let mut done = T::pairs48(body, halves(lo), halves(hi), f, mct, big, fit);
    if done == 0 && fit >= WHOLE {
        return false;
    }
    if (1..fit).contains(&done) && fit >= WHOLE {
        let at = fit - WHOLE;
        let (body, lo, hi) = (&mut body[12 * at..], halves(lo + at), halves(hi + at));
        if T::pairs48(body, lo, hi, f, mct, big, WHOLE) == WHOLE {
            done = fit;
        }
    }
    for k in done..fit {
        pixel(&mut body[12 * k..], lo + k);
        pixel(&mut body[12 * k + 6..], hi + k);
    }
    if body.len() % 12 >= 6 {
        pixel(&mut body[12 * n..], lo + n);
    }
    if odd == 1 && out.len() >= 6 {
        pixel(out, l.nl + (sx + l.px) / 2);
    }
    true
}

/// Interleaves rows of 16-bit samples, a row a component, into pixels of two bytes a sample,
/// the high byte first when `big`.
#[inline(always)]
fn weave16(out: &mut [u8], rows: &[Vec<u16>], big: bool) {
    let bytes = |v: u16| match big {
        true => v.to_be_bytes(),
        false => v.to_le_bytes(),
    };
    match rows {
        [a] => {
            for (p, &v) in out.as_chunks_mut::<2>().0.iter_mut().zip(a) {
                *p = bytes(v);
            }
        }
        [a, b, c] => {
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_feature = "simd128"
            ))]
            let done = match vectors() {
                // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
                true => unsafe { pack::weave16(out, [a, b, c], big) },
                false => 0,
            };
            #[cfg(not(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_feature = "simd128"
            )))]
            let done = 0;
            let each = a.iter().zip(b).zip(c).skip(done);
            let rest = out.as_chunks_mut::<6>().0.iter_mut().skip(done);
            for (p, ((&x, &y), &z)) in rest.zip(each) {
                let (x, y, z) = (bytes(x), bytes(y), bytes(z));
                *p = [x[0], x[1], y[0], y[1], z[0], z[1]];
            }
        }
        _ => {
            let n = rows.len();
            for (j, row) in rows.iter().enumerate() {
                for (p, &v) in out.chunks_exact_mut(2 * n).zip(row) {
                    p[2 * j..2 * j + 2].copy_from_slice(&bytes(v));
                }
            }
        }
    }
}

/// Writes one row of 8-bit gray or RGB pixels straight from the low and high halves of the
/// last level of each line, as `put_row` would after the colour transform.
#[inline(always)]
fn pack8<T: Coef>(out: &mut [u8], lines: &[&[T]], l: dwt::Level, sx: usize, f: &[Fuse], mct: bool) {
    let c = lines.len();
    let pixel = |out: &mut [u8], at: usize| {
        let mut v = [T::default(); 3];
        for (v, line) in v.iter_mut().zip(lines) {
            *v = line[at];
        }
        if mct {
            v = T::rct(v);
        }
        for ((o, &v), f) in out[..c].iter_mut().zip(&v).zip(f) {
            *o = T::out(v, f) as u8;
        }
    };
    let mut out = out;
    let mut x = sx + l.px;
    if x % 2 == 1 {
        if out.is_empty() {
            return;
        }
        pixel(out, l.nl + x / 2);
        out = &mut out[c..];
        x += 1;
    }
    let (lo, hi) = ((x - 2 * l.px) / 2, l.nl + x / 2);
    let n = out.len() / (2 * c);
    let fit = n.min(l.nl.saturating_sub(lo)).min(l.w.saturating_sub(hi));
    let halves = |at: usize| -> [&[T]; 3] { std::array::from_fn(|j| &lines[j.min(c - 1)][at..]) };
    let mut done = T::pairs8(out, &halves(lo)[..c], &halves(hi)[..c], f, mct, fit);
    if (1..fit).contains(&done) && fit >= WHOLE {
        let at = fit - WHOLE;
        let (out, lo, hi) = (&mut out[2 * at * c..], halves(lo + at), halves(hi + at));
        if T::pairs8(out, &lo[..c], &hi[..c], f, mct, WHOLE) == WHOLE {
            done = fit;
        }
    }
    for k in done..fit {
        pixel(&mut out[2 * k * c..], lo + k);
        pixel(&mut out[(2 * k + 1) * c..], hi + k);
    }
    if !out.len().is_multiple_of(2 * c) {
        pixel(&mut out[2 * n * c..], lo + n);
    }
}

#[cfg(target_arch = "aarch64")]
use super::simd::vectors;
#[cfg(any(target_arch = "x86_64", target_feature = "simd128"))]
use fixed::vectors;

/// Writes one row of 1 or 3 planar `i32` components straight from the low and high halves of the
/// last level of each line, as [`Coef::out`] would after the colour transform.
#[inline(always)]
fn pack32<T: Coef>(
    out: &mut [&mut [i32]],
    lines: &[&[T]],
    l: dwt::Level,
    sx: usize,
    f: &[Fuse],
    mct: bool,
) {
    let c = lines.len();
    let pixel = |out: &mut [&mut [i32]], dst_x: usize, at: usize| {
        let mut v = [T::default(); 3];
        for (v, line) in v.iter_mut().zip(lines) {
            *v = line[at];
        }
        if mct {
            v = T::rct(v);
        }
        for j in 0..c {
            out[j][dst_x] = T::out(v[j], &f[j]);
        }
    };
    let len = out.iter().map(|r| r.len()).min().unwrap_or(0);
    let mut off = 0;
    let mut x = sx + l.px;
    if x % 2 == 1 {
        if len == 0 {
            return;
        }
        pixel(out, 0, l.nl + x / 2);
        off += 1;
        x += 1;
    }
    let rem = len - off;
    let (lo, hi) = ((x - 2 * l.px) / 2, l.nl + x / 2);
    let n = rem / 2;
    let fit = n.min(l.nl.saturating_sub(lo)).min(l.w.saturating_sub(hi));
    let lo_slices: [&[T]; 3] = std::array::from_fn(|j| &lines[j.min(c - 1)][lo..]);
    let hi_slices: [&[T]; 3] = std::array::from_fn(|j| &lines[j.min(c - 1)][hi..]);
    let run_pairs = |out: &mut [&mut [i32]], offset: usize, at: usize, count: usize| {
        let lo_at: [&[T]; 3] = std::array::from_fn(|j| &lo_slices[j][at..]);
        let hi_at: [&[T]; 3] = std::array::from_fn(|j| &hi_slices[j][at..]);
        if c == 1 {
            let s = &mut out[0][offset..];
            T::pairs32(&mut [s], &lo_at[..1], &hi_at[..1], f, false, count)
        } else {
            let [a, b, d] = out else {
                return 0;
            };
            let mut dst = [&mut a[offset..], &mut b[offset..], &mut d[offset..]];
            T::pairs32(&mut dst, &lo_at[..3], &hi_at[..3], f, mct, count)
        }
    };
    let mut done = run_pairs(out, off, 0, fit);
    if (1..fit).contains(&done) && fit >= WHOLE {
        let at = fit - WHOLE;
        if run_pairs(out, off + 2 * at, at, WHOLE) == WHOLE {
            done = fit;
        }
    }
    for k in done..fit {
        pixel(out, off + 2 * k, lo + k);
        pixel(out, off + 2 * k + 1, hi + k);
    }
    if rem % 2 == 1 {
        pixel(out, off + 2 * n, lo + n);
    }
}

/// Clamp bounds and level shift of each component when they keep every result a byte.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_feature = "simd128"
))]
fn byte_bounds(f: &[Fuse]) -> Option<[[i32; 3]; 3]> {
    let mut k = [[0; 3]; 3];
    for (k, f) in k.iter_mut().zip(f) {
        let [whole, lo, hi] = f.int?;
        (0 <= lo && hi <= 255 && lo <= hi).then_some(())?;
        *k = [whole, lo, hi];
    }
    Some(k)
}

/// Level shift and pre-shift clamp bounds of each component where all fit in 32-bit integers.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn early_bounds(f: &[Fuse]) -> Option<[[i32; 3]; 3]> {
    let mut k = [[0; 3]; 3];
    for (k, f) in k.iter_mut().zip(f) {
        *k = f.early?;
    }
    Some(k)
}

/// Level shift and output clamp bounds for fixed-point components where `mulhrs + whole`
/// cannot overflow `i32`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn fix_int_bounds(f: &[Fuse]) -> Option<[[i32; 3]; 3]> {
    let mut k = [[0; 3]; 3];
    for (k, f) in k.iter_mut().zip(f) {
        let [whole, lo, hi] = f.int?;
        (whole.unsigned_abs() <= (1 << 30) && lo <= hi).then_some(())?;
        *k = [whole, lo, hi];
    }
    Some(k)
}

/// The kernels of [`pack256`] where the processor has AVX2 and of [`pack128`], which has
/// those of 16- and 32-bit samples and leaves floats to the plain loops, where it has not.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::missing_safety_doc)]
mod pack {
    use super::{Fix, pack128, pack256};
    use crate::decode::simd::narrow;

    /// A kernel of both sizes. Unsafe as the two are: `vectors` is true.
    macro_rules! either {
        ($($name:ident($($arg:ident: $t:ty),*) -> $r:ty;)*) => {$(
            #[inline(always)]
            pub(super) unsafe fn $name($($arg: $t),*) -> $r {
                // SAFETY: the caller's: the unit of whichever is called is there.
                unsafe {
                    match narrow() {
                        true => pack128::$name($($arg),*),
                        false => pack256::$name($($arg),*),
                    }
                }
            }
        )*};
    }

    /// A kernel of floats, which without AVX2 does nothing.
    macro_rules! wide_only {
        ($($name:ident($($arg:ident: $t:ty),*);)*) => {$(
            #[inline(always)]
            pub(super) unsafe fn $name($($arg: $t),*) -> usize {
                match narrow() {
                    true => 0,
                    // SAFETY: the caller's: AVX2 is there.
                    false => unsafe { pack256::$name($($arg),*) },
                }
            }
        )*};
    }

    type Three = [[i32; 3]; 3];
    type Floats = [[f32; 3]; 3];

    either! {
        pairs_i16(out: &mut [u8], lo: &[&[i16]], hi: &[&[i16]], k: Three, mct: bool, n: usize) -> usize;
        pairs_fix(out: &mut [u8], lo: &[&[Fix]], hi: &[&[Fix]], k: Three, mct: bool, n: usize) -> usize;
        pairs_i32(out: &mut [u8], lo: &[&[i32]], hi: &[&[i32]], k: Three, mct: bool, n: usize) -> usize;
        pairs32_i16(out: &mut [&mut [i32]], lo: &[&[i16]], hi: &[&[i16]], k: Three, mct: bool, n: usize) -> usize;
        pairs32_fix(out: &mut [&mut [i32]], lo: &[&[Fix]], hi: &[&[Fix]], k: Three, mct: bool, n: usize) -> usize;
        pairs32_i32(out: &mut [&mut [i32]], lo: &[&[i32]], hi: &[&[i32]], k: Three, mct: bool, n: usize) -> usize;
        scale_fix(src: &[i16], dst: &mut [i16], sh: u32, m: i16) -> (usize, i16);
        lower_fix(src: &[f32], dst: &mut [i16], gain: f32) -> (usize, i16);
        pairs16_i32(out: &mut [u16], lo: &[i32], hi: &[i32], k: [i32; 3], n: usize) -> usize;
        pairs16_i16(out: &mut [u16], lo: &[i16], hi: &[i16], k: [i16; 3], n: usize) -> usize;
    }

    wide_only! {
        weave16(out: &mut [u8], rows: [&[u16]; 3], big: bool);
        pairs48_f32(out: &mut [u8], lo: [&[f32]; 3], hi: [&[f32]; 3], k: Floats, mct: bool, big: bool, n: usize);
        pairs16_f32(out: &mut [u16], lo: &[f32], hi: &[f32], k: [f32; 3], n: usize);
        pairs32_f32(out: &mut [&mut [i32]], lo: &[&[f32]], hi: &[&[f32]], k: Floats, mct: bool, n: usize);
        pairs_f32(out: &mut [u8], lo: &[&[f32]], hi: &[&[f32]], k: Floats, mct: bool, n: usize);
    }
}

/// The kernels of [`pack256`] for 16- and 32-bit samples on processors without AVX2, half
/// as many samples a step.
#[cfg(target_arch = "x86_64")]
mod pack128 {
    use super::{Fix, fixed};
    use std::arch::x86_64::*;

    /// Where the bytes of component `j` go in the `k`th 16 bytes of 16 pixels of three.
    const fn third(k: usize, j: usize) -> [i8; 16] {
        let mut t = [-1i8; 16];
        let mut i = 0;
        while i < 16 {
            let o = 16 * k + i;
            if o % 3 == j {
                t[i] = (o / 3) as i8;
            }
            i += 1;
        }
        t
    }

    /// Stores 16 pixels of three bytes, a row of `px` a component, at `at`.
    ///
    /// # Safety
    /// `at` is good for 48 bytes.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn put3(at: *mut u8, px: [__m128i; 3]) {
        const AT: [[[i8; 16]; 3]; 3] = [
            [third(0, 0), third(0, 1), third(0, 2)],
            [third(1, 0), third(1, 1), third(1, 2)],
            [third(2, 0), third(2, 1), third(2, 2)],
        ];
        for (k, at_k) in AT.iter().enumerate() {
            // SAFETY: the tables are 16 bytes each; the store is the caller's.
            unsafe {
                let part =
                    |j: usize| _mm_shuffle_epi8(px[j], _mm_loadu_si128(at_k[j].as_ptr().cast()));
                let v = _mm_or_si128(_mm_or_si128(part(0), part(1)), part(2));
                _mm_storeu_si128(at.add(16 * k).cast(), v);
            }
        }
    }

    /// 8 pixel pairs a step from the 16-bit halves of `C` components, a byte to a sample:
    /// `mix` is the colour transform of a step's low or high halves and `fix` what brings
    /// component `j` into a byte's range. Returns the pairs done.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    fn pairs16<const C: usize>(
        out: &mut [u8],
        lo: [&[i16]; C],
        hi: [&[i16]; C],
        n: usize,
        mix: impl Fn([__m128i; C]) -> [__m128i; C],
        fix: impl Fn(__m128i, usize) -> __m128i,
    ) -> usize {
        let n = n / 8 * 8;
        assert!(out.len() >= 2 * n * C && lo.iter().chain(&hi).all(|s| s.len() >= n));
        let (lo, hi) = (lo.map(<[i16]>::as_ptr), hi.map(<[i16]>::as_ptr));
        let out = out.as_mut_ptr();
        let mut i = 0;
        while i < n {
            // SAFETY: the assertion above covers every load and store.
            unsafe {
                let side = |s: &[*const i16; C]| {
                    mix(std::array::from_fn(|j| _mm_loadu_si128(s[j].add(i).cast())))
                };
                let (l, h) = (side(&lo), side(&hi));
                let px: [__m128i; C] = std::array::from_fn(|j| {
                    let (l, h) = (fix(l[j], j), fix(h[j], j));
                    _mm_unpacklo_epi8(_mm_packus_epi16(l, l), _mm_packus_epi16(h, h))
                });
                let at = out.add(2 * i * C);
                match C {
                    1 => _mm_storeu_si128(at.cast(), px[0]),
                    _ => put3(at, [px[0], px[1 % C], px[2 % C]]),
                }
            }
            i += 8;
        }
        n
    }

    /// What brings a component within its clamp bounds and level shift `k`, both as 16-bit
    /// vectors; bounds that are all of a byte's range are left to the packing.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    fn bounds(k: &[[i32; 3]]) -> ([[__m128i; 3]; 3], bool) {
        let mut v = [[_mm_setzero_si128(); 3]; 3];
        for (v, k) in v.iter_mut().zip(k) {
            *v = k.map(|x| _mm_set1_epi16(x as i16));
        }
        (v, k.iter().all(|k| k[1] == 0 && k[2] == 255))
    }

    /// 8 pixel pairs a step from `i16` halves; returns the pairs done.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn pairs_i16(
        out: &mut [u8],
        lo: &[&[i16]],
        hi: &[&[i16]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let (k, whole) = bounds(&k[..lo.len().min(3)]);
        let fix = |v: __m128i, j: usize| {
            let v = _mm_adds_epi16(v, k[j][0]);
            match whole {
                true => v,
                false => _mm_min_epi16(_mm_max_epi16(v, k[j][1]), k[j][2]),
            }
        };
        let rct = |[a, b, c]: [__m128i; 3]| {
            let g = _mm_sub_epi16(a, _mm_srai_epi16::<2>(_mm_add_epi16(b, c)));
            [_mm_add_epi16(c, g), g, _mm_add_epi16(b, g)]
        };
        match (lo, hi, mct) {
            (&[l], &[h], _) => pairs16(out, [l], [h], n, |v| v, fix),
            (&[a, b, c], &[d, e, f], true) => pairs16(out, [a, b, c], [d, e, f], n, rct, fix),
            (&[a, b, c], &[d, e, f], false) => pairs16(out, [a, b, c], [d, e, f], n, |v| v, fix),
            _ => 0,
        }
    }

    /// 8 pixel pairs a step from fixed halves; returns the pairs done.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn pairs_fix(
        out: &mut [u8],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let (k, whole) = bounds(&k[..lo.len().min(3)]);
        let per = _mm_set1_epi16(super::PER);
        let fix = |v: __m128i, j: usize| {
            let v = _mm_adds_epi16(_mm_mulhrs_epi16(v, per), k[j][0]);
            match whole {
                true => v,
                false => _mm_min_epi16(_mm_max_epi16(v, k[j][1]), k[j][2]),
            }
        };
        let [c402, c344, c714, c772] = super::ICT.map(|c| _mm_set1_epi16(c));
        let ict = |[y, cb, cr]: [__m128i; 3]| {
            let m = |v, c| _mm_mulhrs_epi16(v, c);
            [
                _mm_adds_epi16(_mm_adds_epi16(y, cr), m(cr, c402)),
                _mm_subs_epi16(_mm_subs_epi16(y, m(cb, c344)), m(cr, c714)),
                _mm_adds_epi16(_mm_adds_epi16(y, cb), m(cb, c772)),
            ]
        };
        let raw = fixed::raw;
        match (lo, hi, mct) {
            (&[l], &[h], _) => pairs16(out, [raw(l)], [raw(h)], n, |v| v, fix),
            (&[a, b, c], &[d, e, f], true) => {
                pairs16(out, [a, b, c].map(raw), [d, e, f].map(raw), n, ict, fix)
            }
            (&[a, b, c], &[d, e, f], false) => {
                pairs16(out, [a, b, c].map(raw), [d, e, f].map(raw), n, |v| v, fix)
            }
            _ => 0,
        }
    }

    /// Whether any bit of `v` is set, as a sample that is zero if none is.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    fn any(v: __m128i) -> i16 {
        (_mm_testz_si128(v, v) == 0) as i16
    }

    /// `src` shifted up by `sh` and times `m / 2^15` into `dst`, 8 samples a step; returns
    /// the samples done, and zero if they were all zero.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn scale_fix(src: &[i16], dst: &mut [i16], sh: u32, m: i16) -> (usize, i16) {
        let (count, m) = (_mm_cvtsi32_si128(sh as i32), _mm_set1_epi16(m));
        let (src, _) = src.as_chunks::<8>();
        let (dst, _) = dst.as_chunks_mut::<8>();
        let mut all = _mm_setzero_si128();
        for (d, s) in dst.iter_mut().zip(src) {
            // SAFETY: both chunks hold 8 samples.
            unsafe {
                let v = _mm_loadu_si128(s.as_ptr().cast());
                all = _mm_or_si128(all, v);
                let v = _mm_mulhrs_epi16(_mm_sll_epi16(v, count), m);
                _mm_storeu_si128(d.as_mut_ptr().cast(), v);
            }
        }
        (8 * dst.len().min(src.len()), any(all))
    }

    /// `src` times `gain`, rounded, into 16 bits, 8 samples a step; returns the samples
    /// done, and zero if they all came out zero.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn lower_fix(src: &[f32], dst: &mut [i16], gain: f32) -> (usize, i16) {
        let gain = _mm_set1_ps(gain);
        let mut all = _mm_setzero_si128();
        let (src, _) = src.as_chunks::<8>();
        let (dst, _) = dst.as_chunks_mut::<8>();
        for (d, s) in dst.iter_mut().zip(src) {
            // SAFETY: `s` holds 8 floats and `d` 8 samples.
            unsafe {
                let a = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(s.as_ptr()), gain));
                let b = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(s.as_ptr().add(4)), gain));
                let v = _mm_packs_epi32(a, b);
                all = _mm_or_si128(all, v);
                _mm_storeu_si128(d.as_mut_ptr().cast(), v);
            }
        }
        (8 * dst.len().min(src.len()), any(all))
    }

    /// 8 pixel pairs a step from `i32` halves; returns the pairs done.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn pairs_i32(
        out: &mut [u8],
        lo: &[&[i32]],
        hi: &[&[i32]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = lo.len();
        if c != 1 && c != 3 {
            return 0;
        }
        let load = |s: &[i32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            unsafe { _mm_loadu_si128(s.as_ptr().cast()) }
        };
        // Clamping before the shift is exact and cannot overflow: the bounds are bytes.
        let fix = |v: __m128i, j: usize| {
            let [whole, lo, hi] = k[j];
            let lo = _mm_set1_epi32((lo as i64 - whole as i64).max(i32::MIN as i64) as i32);
            let hi = _mm_set1_epi32((hi as i64 - whole as i64).min(i32::MAX as i64) as i32);
            _mm_add_epi32(
                _mm_min_epi32(_mm_max_epi32(v, lo), hi),
                _mm_set1_epi32(whole),
            )
        };
        let half = |src: &[&[i32]], i: usize| {
            let v: [__m128i; 3] = std::array::from_fn(|j| load(&src[j.min(c - 1)][i..]));
            if !mct {
                return v;
            }
            let [a, b, cr] = v;
            let g = _mm_sub_epi32(a, _mm_srai_epi32::<2>(_mm_add_epi32(b, cr)));
            [_mm_add_epi32(cr, g), g, _mm_add_epi32(b, g)]
        };
        // The words of four pixel pairs of each component.
        let words = |i: usize| -> [__m128i; 3] {
            let (l, h) = (half(lo, i), half(hi, i));
            std::array::from_fn(|j| {
                let (l, h) = (fix(l[j], j), fix(h[j], j));
                _mm_packs_epi32(_mm_unpacklo_epi32(l, h), _mm_unpackhi_epi32(l, h))
            })
        };
        let mut i = 0;
        while i + 8 <= n {
            let (a, b) = (words(i), words(i + 4));
            let px: [__m128i; 3] = std::array::from_fn(|j| _mm_packus_epi16(a[j], b[j]));
            let o = &mut out[2 * i * c..][..16 * c];
            // SAFETY: `o` holds 16 bytes for one component and 48 for three.
            unsafe {
                match c {
                    1 => _mm_storeu_si128(o.as_mut_ptr().cast(), px[0]),
                    _ => put3(o.as_mut_ptr(), px),
                }
            }
            i += 8;
        }
        i
    }

    /// 4 sample pairs a step from `i32` halves, clamped to `min..=max` and then shifted by
    /// `whole` into 16-bit words; returns the pairs done.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn pairs16_i32(
        out: &mut [u16],
        lo: &[i32],
        hi: &[i32],
        [whole, min, max]: [i32; 3],
        n: usize,
    ) -> usize {
        let fix = |s: &[i32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            let v = unsafe { _mm_loadu_si128(s.as_ptr().cast()) };
            let v = _mm_min_epi32(_mm_max_epi32(v, _mm_set1_epi32(min)), _mm_set1_epi32(max));
            _mm_add_epi32(v, _mm_set1_epi32(whole))
        };
        let mut i = 0;
        while i + 4 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let v = _mm_packus_epi32(_mm_unpacklo_epi32(l, h), _mm_unpackhi_epi32(l, h));
            let o = &mut out[2 * i..2 * i + 8];
            // SAFETY: `o` holds 8 words.
            unsafe { _mm_storeu_si128(o.as_mut_ptr().cast(), v) };
            i += 4;
        }
        i
    }

    /// 8 sample pairs a step from `i16` halves into 16-bit words; returns the pairs done.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn pairs16_i16(
        out: &mut [u16],
        lo: &[i16],
        hi: &[i16],
        k: [i16; 3],
        n: usize,
    ) -> usize {
        let [whole, min, max] = k.map(|x| _mm_set1_epi16(x));
        let fix = |s: &[i16]| {
            let s = &s[..8];
            // SAFETY: `s` holds 8 samples.
            let v = unsafe { _mm_loadu_si128(s.as_ptr().cast()) };
            _mm_min_epi16(_mm_max_epi16(_mm_adds_epi16(v, whole), min), max)
        };
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let o = &mut out[2 * i..2 * i + 16];
            // SAFETY: `o` holds 16 words.
            unsafe {
                let o = o.as_mut_ptr();
                _mm_storeu_si128(o.cast(), _mm_unpacklo_epi16(l, h));
                _mm_storeu_si128(o.add(8).cast(), _mm_unpackhi_epi16(l, h));
            }
            i += 8;
        }
        i
    }

    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn put_planes<const C: usize>(
        out: &mut [&mut [i32]],
        i: usize,
        l: [__m128i; C],
        h: [__m128i; C],
    ) {
        for j in 0..C {
            // SAFETY: callers assert each plane holds at least `2 * (i + 4)` samples.
            unsafe {
                let p = out[j].as_mut_ptr().add(2 * i).cast::<__m128i>();
                _mm_storeu_si128(p, _mm_unpacklo_epi32(l[j], h[j]));
                _mm_storeu_si128(p.add(1), _mm_unpackhi_epi32(l[j], h[j]));
            }
        }
    }

    #[target_feature(enable = "sse4.1,ssse3")]
    fn pairs32_with<const C: usize>(
        out: &mut [&mut [i32]],
        lo: [&[i16]; C],
        hi: [&[i16]; C],
        n: usize,
        mix: impl Fn([__m128i; C]) -> [__m128i; C],
        fix: impl Fn(__m128i, usize) -> __m128i,
    ) -> usize {
        assert!(out.len() == C && out.iter().all(|o| o.len() >= 2 * n));
        assert!(lo.iter().chain(&hi).all(|s| s.len() >= n));
        let mut i = 0;
        while i + 4 <= n {
            let side = |s: &[&[i16]; C]| {
                mix(std::array::from_fn(|j| {
                    // SAFETY: `s[j]` holds at least 4 `i16` samples at `i..`.
                    unsafe { _mm_loadl_epi64(s[j].as_ptr().add(i).cast()) }
                }))
            };
            let (l, h) = (side(&lo), side(&hi));
            let l: [__m128i; C] = std::array::from_fn(|j| fix(l[j], j));
            let h: [__m128i; C] = std::array::from_fn(|j| fix(h[j], j));
            // SAFETY: bounds checked above.
            unsafe { put_planes(out, i, l, h) };
            i += 4;
        }
        i
    }

    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn pairs32_i16(
        out: &mut [&mut [i32]],
        lo: &[&[i16]],
        hi: &[&[i16]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let fix = |v: __m128i, j: usize| {
            let [whole, min, max] = k[j].map(|x| _mm_set1_epi32(x));
            let v = _mm_cvtepi16_epi32(v);
            _mm_add_epi32(_mm_min_epi32(_mm_max_epi32(v, min), max), whole)
        };
        let rct = |[a, b, c]: [__m128i; 3]| {
            let g = _mm_sub_epi16(a, _mm_srai_epi16::<2>(_mm_add_epi16(b, c)));
            [_mm_add_epi16(c, g), g, _mm_add_epi16(b, g)]
        };
        match (out.len(), lo, hi, mct) {
            (1, &[l], &[h], _) => pairs32_with(out, [l], [h], n, |v| v, fix),
            (3, &[a, b, c], &[d, e, f], true) => {
                pairs32_with(out, [a, b, c], [d, e, f], n, rct, fix)
            }
            (3, &[a, b, c], &[d, e, f], false) => {
                pairs32_with(out, [a, b, c], [d, e, f], n, |v| v, fix)
            }
            _ => 0,
        }
    }

    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn pairs32_fix(
        out: &mut [&mut [i32]],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let per = _mm_set1_epi16(super::PER);
        let fix = |v: __m128i, j: usize| {
            let [whole, min, max] = k[j].map(|x| _mm_set1_epi32(x));
            let v = _mm_cvtepi16_epi32(_mm_mulhrs_epi16(v, per));
            _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(v, whole), min), max)
        };
        let [c402, c344, c714, c772] = super::ICT.map(|c| _mm_set1_epi16(c));
        let ict = |[y, cb, cr]: [__m128i; 3]| {
            let m = |v, c| _mm_mulhrs_epi16(v, c);
            [
                _mm_adds_epi16(_mm_adds_epi16(y, cr), m(cr, c402)),
                _mm_subs_epi16(_mm_subs_epi16(y, m(cb, c344)), m(cr, c714)),
                _mm_adds_epi16(_mm_adds_epi16(y, cb), m(cb, c772)),
            ]
        };
        let raw = fixed::raw;
        match (out.len(), lo, hi, mct) {
            (1, &[l], &[h], _) => pairs32_with(out, [raw(l)], [raw(h)], n, |v| v, fix),
            (3, &[a, b, c], &[d, e, f], true) => {
                pairs32_with(out, [a, b, c].map(raw), [d, e, f].map(raw), n, ict, fix)
            }
            (3, &[a, b, c], &[d, e, f], false) => {
                pairs32_with(out, [a, b, c].map(raw), [d, e, f].map(raw), n, |v| v, fix)
            }
            _ => 0,
        }
    }

    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn pairs32_i32(
        out: &mut [&mut [i32]],
        lo: &[&[i32]],
        hi: &[&[i32]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = out.len();
        if (c != 1 && c != 3) || lo.len() != c || hi.len() != c {
            return 0;
        }
        assert!(out.iter().all(|o| o.len() >= 2 * n));
        assert!(lo.iter().chain(hi).all(|s| s.len() >= n));
        let k = k.map(|k| k.map(|x| _mm_set1_epi32(x)));
        let fix = |v: __m128i, j: usize| {
            let [whole, min, max] = k[j];
            _mm_add_epi32(_mm_min_epi32(_mm_max_epi32(v, min), max), whole)
        };
        let half = |src: &[&[i32]], i: usize| {
            let v: [__m128i; 3] = std::array::from_fn(|j| {
                // SAFETY: bounds checked above (`i + 4 <= n`).
                unsafe { _mm_loadu_si128(src[j.min(c - 1)].as_ptr().add(i).cast()) }
            });
            if !mct {
                return v;
            }
            let [a, b, cr] = v;
            let g = _mm_sub_epi32(a, _mm_srai_epi32::<2>(_mm_add_epi32(b, cr)));
            [_mm_add_epi32(cr, g), g, _mm_add_epi32(b, g)]
        };
        let mut i = 0;
        while i + 4 <= n {
            let (l, h) = (half(lo, i), half(hi, i));
            let l: [__m128i; 3] = std::array::from_fn(|j| fix(l[j], j));
            let h: [__m128i; 3] = std::array::from_fn(|j| fix(h[j], j));
            // SAFETY: bounds checked above.
            unsafe {
                match c {
                    1 => put_planes(out, i, [l[0]], [h[0]]),
                    _ => put_planes(out, i, l, h),
                }
            }
            i += 4;
        }
        i
    }
}

#[cfg(target_arch = "x86_64")]
mod pack256 {
    use super::{Fix, fixed};
    use std::arch::x86_64::*;

    /// Byte shuffles that spread 16 red, green or blue bytes over the three 16-byte parts of
    /// 16 interleaved pixels.
    const RGB: [[[i8; 16]; 3]; 3] = {
        let mut t = [[[-128i8; 16]; 3]; 3];
        let mut part = 0;
        while part < 3 {
            let mut k = 0;
            while k < 16 {
                let o = 16 * part + k;
                t[part][o % 3][k] = (o / 3) as i8;
                k += 1;
            }
            part += 1;
        }
        t
    };

    /// [`RGB`] for samples of two bytes, eight to a component, their bytes as they are or
    /// swapped.
    const RGB16: [[[[i8; 16]; 3]; 3]; 2] = {
        let mut t = [[[[-128i8; 16]; 3]; 3]; 2];
        let mut swap = 0;
        while swap < 2 {
            let mut o = 0;
            while o < 48 {
                let (unit, byte) = (o / 2, o % 2);
                t[swap][o / 16][unit % 3][o % 16] = (2 * (unit / 3) + (byte ^ swap)) as i8;
                o += 1;
            }
            swap += 1;
        }
        t
    };

    /// Interleaves the 16-bit samples of three rows into pixels of six bytes, the high byte
    /// of a sample first when `big`, eight pixels a step; returns the pixels done.
    #[target_feature(enable = "avx2")]
    pub(super) fn weave16(out: &mut [u8], rows: [&[u16]; 3], big: bool) -> usize {
        let n = rows
            .iter()
            .map(|r| r.len())
            .min()
            .unwrap_or(0)
            .min(out.len() / 6);
        let masks = &RGB16[big as usize];
        let mut i = 0;
        while i + 8 <= n {
            let c = rows.map(|r| {
                let r = &r[i..i + 8];
                // SAFETY: `r` holds 8 samples.
                unsafe { _mm_loadu_si128(r.as_ptr().cast()) }
            });
            let o = &mut out[6 * i..6 * i + 48];
            for (part, m) in masks.iter().enumerate() {
                let s = |j: usize| {
                    // SAFETY: `RGB16` entries are 16 bytes.
                    let m = unsafe { _mm_loadu_si128(m[j].as_ptr().cast()) };
                    _mm_shuffle_epi8(c[j], m)
                };
                let v = _mm_or_si128(_mm_or_si128(s(0), s(1)), s(2));
                // SAFETY: `o` holds 48 bytes.
                unsafe { _mm_storeu_si128(o[16 * part..].as_mut_ptr().cast(), v) };
            }
            i += 8;
        }
        i
    }

    /// 8 pixel pairs a step from `f32` halves of three components into pixels of three
    /// 16-bit samples, the high byte first when `big`; returns the pairs done.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn pairs48_f32(
        out: &mut [u8],
        lo: [&[f32]; 3],
        hi: [&[f32]; 3],
        k: [[f32; 3]; 3],
        mct: bool,
        big: bool,
        n: usize,
    ) -> usize {
        let load = |s: &[f32]| {
            let s = &s[..8];
            // SAFETY: `s` holds 8 samples.
            unsafe { _mm256_loadu_ps(s.as_ptr()) }
        };
        // As `fix` of [`pairs_f32`].
        let fix = |v: __m256, j: usize| {
            let [shift, lo, hi] = k[j].map(|x| _mm256_set1_ps(256.0 * x));
            let x = _mm256_fmadd_ps(v, _mm256_set1_ps(256.0), shift);
            let x = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(x, lo), hi));
            _mm256_srai_epi32::<8>(_mm256_add_epi32(x, _mm256_set1_epi32(128)))
        };
        let half = |src: &[&[f32]; 3], i: usize| {
            let v = src.map(|s| load(&s[i..]));
            if !mct {
                return v;
            }
            let [y, cb, cr] = v;
            let m = |k: f32| _mm256_set1_ps(k);
            [
                _mm256_fmadd_ps(cr, m(1.402), y),
                _mm256_fnmadd_ps(cr, m(0.71414), _mm256_fnmadd_ps(cb, m(0.34413), y)),
                _mm256_fmadd_ps(cb, m(1.772), y),
            ]
        };
        let masks = &RGB16[big as usize];
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (half(&lo, i), half(&hi, i));
            // The 16 samples of a component in pixel order, 8 to a lane.
            let w: [__m256i; 3] = std::array::from_fn(|j| {
                let (l, h) = (fix(l[j], j), fix(h[j], j));
                _mm256_packus_epi32(_mm256_unpacklo_epi32(l, h), _mm256_unpackhi_epi32(l, h))
            });
            let o = &mut out[12 * i..12 * i + 96];
            for lane in 0..2 {
                let c = w.map(|w| match lane {
                    0 => _mm256_castsi256_si128(w),
                    _ => _mm256_extracti128_si256::<1>(w),
                });
                for (part, m) in masks.iter().enumerate() {
                    let s = |j: usize| {
                        // SAFETY: `RGB16` entries are 16 bytes.
                        let m = unsafe { _mm_loadu_si128(m[j].as_ptr().cast()) };
                        _mm_shuffle_epi8(c[j], m)
                    };
                    let v = _mm_or_si128(_mm_or_si128(s(0), s(1)), s(2));
                    let at = &mut o[48 * lane + 16 * part..][..16];
                    // SAFETY: `at` holds 16 bytes.
                    unsafe { _mm_storeu_si128(at.as_mut_ptr().cast(), v) };
                }
            }
            i += 8;
        }
        i
    }

    /// Stores 16 pixels from their red, green and blue bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn rgb48(c: [__m128i; 3], out: &mut [u8]) {
        let out = &mut out[..48];
        for (part, m) in RGB.iter().enumerate() {
            let s = |j: usize| {
                // SAFETY: `RGB` entries are 16 bytes.
                let m = unsafe { _mm_loadu_si128(m[j].as_ptr().cast()) };
                _mm_shuffle_epi8(c[j], m)
            };
            let v = _mm_or_si128(_mm_or_si128(s(0), s(1)), s(2));
            // SAFETY: `out` holds 48 bytes.
            unsafe { _mm_storeu_si128(out[16 * part..].as_mut_ptr().cast(), v) };
        }
    }

    /// Stores 32 pixels from their red, green and blue bytes, 16 pixels to a lane.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn rgb96(c: [__m256i; 3], out: &mut [u8]) {
        let out = &mut out[..96];
        for (part, m) in RGB.iter().enumerate() {
            let s = |j: usize| {
                // SAFETY: `RGB` entries are 16 bytes.
                let m = unsafe { _mm_loadu_si128(m[j].as_ptr().cast()) };
                _mm256_shuffle_epi8(c[j], _mm256_broadcastsi128_si256(m))
            };
            let v = _mm256_or_si256(_mm256_or_si256(s(0), s(1)), s(2));
            // SAFETY: `out` holds 96 bytes, 48 for the pixels of each lane.
            unsafe {
                let o = out.as_mut_ptr().add(16 * part);
                _mm_storeu_si128(o.cast(), _mm256_castsi256_si128(v));
                _mm_storeu_si128(o.add(48).cast(), _mm256_extracti128_si256::<1>(v));
            }
        }
    }

    /// [`rgb96`] with its shuffles ready, to wherever `out` points.
    ///
    /// # Safety
    /// `out` is good for 96 bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn rgb96_at(c: [__m256i; 3], m: &[[__m256i; 3]; 3], out: *mut u8) {
        for (part, m) in m.iter().enumerate() {
            let v = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_shuffle_epi8(c[0], m[0]),
                    _mm256_shuffle_epi8(c[1], m[1]),
                ),
                _mm256_shuffle_epi8(c[2], m[2]),
            );
            // SAFETY: the caller's; a part of each lane's 48 bytes.
            unsafe {
                let o = out.add(16 * part);
                _mm_storeu_si128(o.cast(), _mm256_castsi256_si128(v));
                _mm_storeu_si128(o.add(48).cast(), _mm256_extracti128_si256::<1>(v));
            }
        }
    }

    /// 16 pixel pairs a step from the 16-bit halves of `C` components, a byte to a sample:
    /// `mix` is the colour transform of a step's low or high halves and `fix` what brings
    /// component `j` into a byte's range. Returns the pairs done.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pairs16<const C: usize>(
        out: &mut [u8],
        lo: [&[i16]; C],
        hi: [&[i16]; C],
        n: usize,
        mix: impl Fn([__m256i; C]) -> [__m256i; C],
        fix: impl Fn(__m256i, usize) -> __m256i,
    ) -> usize {
        let n = n / 16 * 16;
        assert!(out.len() >= 2 * n * C && lo.iter().chain(&hi).all(|s| s.len() >= n));
        let masks = RGB.map(|part| {
            // SAFETY: `RGB` entries are 16 bytes.
            part.map(|m| unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(m.as_ptr().cast())) })
        });
        let (lo, hi) = (lo.map(<[i16]>::as_ptr), hi.map(<[i16]>::as_ptr));
        let out = out.as_mut_ptr();
        let mut i = 0;
        while i < n {
            // SAFETY: the assertion above covers every load and store.
            unsafe {
                let side = |s: &[*const i16; C]| {
                    mix(std::array::from_fn(|j| {
                        _mm256_loadu_si256(s[j].add(i).cast())
                    }))
                };
                let (l, h) = (side(&lo), side(&hi));
                let px: [__m256i; C] = std::array::from_fn(|j| {
                    let (l, h) = (fix(l[j], j), fix(h[j], j));
                    _mm256_packus_epi16(_mm256_unpacklo_epi16(l, h), _mm256_unpackhi_epi16(l, h))
                });
                let at = out.add(2 * i * C);
                match C {
                    1 => _mm256_storeu_si256(at.cast(), px[0]),
                    _ => rgb96_at([px[0], px[1 % C], px[2 % C]], &masks, at),
                }
            }
            i += 16;
        }
        n
    }

    /// What brings a component within its clamp bounds and level shift `k`, both as 16-bit
    /// vectors; bounds that are all of a byte's range are left to the packing.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn bounds(k: &[[i32; 3]]) -> ([[__m256i; 3]; 3], bool) {
        let mut v = [[_mm256_setzero_si256(); 3]; 3];
        for (v, k) in v.iter_mut().zip(k) {
            *v = k.map(|x| _mm256_set1_epi16(x as i16));
        }
        (v, k.iter().all(|k| k[1] == 0 && k[2] == 255))
    }

    /// 16 pixel pairs a step from `i16` halves; returns the pairs done.
    #[target_feature(enable = "avx2")]
    pub(super) fn pairs_i16(
        out: &mut [u8],
        lo: &[&[i16]],
        hi: &[&[i16]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let (k, whole) = bounds(&k[..lo.len().min(3)]);
        let fix = |v: __m256i, j: usize| {
            let v = _mm256_adds_epi16(v, k[j][0]);
            match whole {
                true => v,
                false => _mm256_min_epi16(_mm256_max_epi16(v, k[j][1]), k[j][2]),
            }
        };
        let rct = |[a, b, c]: [__m256i; 3]| {
            let g = _mm256_sub_epi16(a, _mm256_srai_epi16::<2>(_mm256_add_epi16(b, c)));
            [_mm256_add_epi16(c, g), g, _mm256_add_epi16(b, g)]
        };
        match (lo, hi, mct) {
            (&[l], &[h], _) => pairs16(out, [l], [h], n, |v| v, fix),
            (&[a, b, c], &[d, e, f], true) => pairs16(out, [a, b, c], [d, e, f], n, rct, fix),
            (&[a, b, c], &[d, e, f], false) => pairs16(out, [a, b, c], [d, e, f], n, |v| v, fix),
            _ => 0,
        }
    }

    /// 16 pixel pairs a step from fixed halves; returns the pairs done.
    #[target_feature(enable = "avx2")]
    pub(super) fn pairs_fix(
        out: &mut [u8],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let (k, whole) = bounds(&k[..lo.len().min(3)]);
        let per = _mm256_set1_epi16(super::PER);
        let fix = |v: __m256i, j: usize| {
            let v = _mm256_adds_epi16(_mm256_mulhrs_epi16(v, per), k[j][0]);
            match whole {
                true => v,
                false => _mm256_min_epi16(_mm256_max_epi16(v, k[j][1]), k[j][2]),
            }
        };
        let [c402, c344, c714, c772] = super::ICT.map(|c| _mm256_set1_epi16(c));
        let ict = |[y, cb, cr]: [__m256i; 3]| {
            let m = |v, c| _mm256_mulhrs_epi16(v, c);
            [
                _mm256_adds_epi16(_mm256_adds_epi16(y, cr), m(cr, c402)),
                _mm256_subs_epi16(_mm256_subs_epi16(y, m(cb, c344)), m(cr, c714)),
                _mm256_adds_epi16(_mm256_adds_epi16(y, cb), m(cb, c772)),
            ]
        };
        let raw = fixed::raw;
        match (lo, hi, mct) {
            (&[l], &[h], _) => pairs16(out, [raw(l)], [raw(h)], n, |v| v, fix),
            (&[a, b, c], &[d, e, f], true) => {
                pairs16(out, [a, b, c].map(raw), [d, e, f].map(raw), n, ict, fix)
            }
            (&[a, b, c], &[d, e, f], false) => {
                pairs16(out, [a, b, c].map(raw), [d, e, f].map(raw), n, |v| v, fix)
            }
            _ => 0,
        }
    }

    /// Whether any bit of `v` is set, as a sample that is zero if none is.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn any(v: __m256i) -> i16 {
        (_mm256_testz_si256(v, v) == 0) as i16
    }

    /// `src` shifted up by `sh` and times `m / 2^15` into `dst`, 16 samples a step; returns
    /// the samples done, and zero if they were all zero.
    #[target_feature(enable = "avx2")]
    pub(super) fn scale_fix(src: &[i16], dst: &mut [i16], sh: u32, m: i16) -> (usize, i16) {
        let (count, m) = (_mm_cvtsi32_si128(sh as i32), _mm256_set1_epi16(m));
        let (src, _) = src.as_chunks::<16>();
        let (dst, _) = dst.as_chunks_mut::<16>();
        let mut all = _mm256_setzero_si256();
        for (d, s) in dst.iter_mut().zip(src) {
            // SAFETY: both chunks hold 16 samples.
            unsafe {
                let v = _mm256_loadu_si256(s.as_ptr().cast());
                all = _mm256_or_si256(all, v);
                let v = _mm256_mulhrs_epi16(_mm256_sll_epi16(v, count), m);
                _mm256_storeu_si256(d.as_mut_ptr().cast(), v);
            }
        }
        (16 * dst.len().min(src.len()), any(all))
    }

    /// `src` times `gain`, rounded, into 16 bits, 16 samples a step; returns the samples
    /// done, and zero if they all came out zero.
    #[target_feature(enable = "avx2")]
    pub(super) fn lower_fix(src: &[f32], dst: &mut [i16], gain: f32) -> (usize, i16) {
        let gain = _mm256_set1_ps(gain);
        let mut all = _mm256_setzero_si256();
        let (src, _) = src.as_chunks::<16>();
        let (dst, _) = dst.as_chunks_mut::<16>();
        for (d, s) in dst.iter_mut().zip(src) {
            // SAFETY: `s` holds 16 floats and `d` 16 samples.
            unsafe {
                let a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s.as_ptr()), gain));
                let b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s.as_ptr().add(8)), gain));
                let v = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a, b));
                all = _mm256_or_si256(all, v);
                _mm256_storeu_si256(d.as_mut_ptr().cast(), v);
            }
        }
        (16 * dst.len().min(src.len()), any(all))
    }

    /// Stores 8 pixel pairs, given as the low and high half bytes of each component in
    /// 32-bit lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn put16(px: [[__m256i; 2]; 3], c: usize, out: &mut [u8]) {
        let px = px.map(|[l, h]| {
            _mm256_packs_epi32(_mm256_unpacklo_epi32(l, h), _mm256_unpackhi_epi32(l, h))
        });
        let bytes =
            |a: __m256i, b: __m256i| _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(a, b));
        if c == 1 {
            let v = _mm256_castsi256_si128(bytes(px[0], px[0]));
            let o = &mut out[..16];
            // SAFETY: `o` holds 16 bytes.
            unsafe { _mm_storeu_si128(o.as_mut_ptr().cast(), v) };
        } else {
            let (rg, b) = (bytes(px[0], px[1]), bytes(px[2], px[2]));
            let rgb = [
                _mm256_castsi256_si128(rg),
                _mm256_extracti128_si256::<1>(rg),
                _mm256_castsi256_si128(b),
            ];
            rgb48(rgb, out);
        }
    }

    /// 8 pixel pairs a step from `i32` halves; returns the pairs done.
    #[target_feature(enable = "avx2")]
    pub(super) fn pairs_i32(
        out: &mut [u8],
        lo: &[&[i32]],
        hi: &[&[i32]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = lo.len();
        let load = |s: &[i32]| {
            let s = &s[..8];
            // SAFETY: `s` holds 8 samples.
            unsafe { _mm256_loadu_si256(s.as_ptr().cast()) }
        };
        // Clamping before the shift is exact and cannot overflow: the bounds are bytes.
        let fix = |v: __m256i, j: usize| {
            let [whole, lo, hi] = k[j];
            let lo = _mm256_set1_epi32((lo as i64 - whole as i64).max(i32::MIN as i64) as i32);
            let hi = _mm256_set1_epi32((hi as i64 - whole as i64).min(i32::MAX as i64) as i32);
            let v = _mm256_min_epi32(_mm256_max_epi32(v, lo), hi);
            _mm256_add_epi32(v, _mm256_set1_epi32(whole))
        };
        let half = |src: &[&[i32]], i: usize| {
            let v: [__m256i; 3] = std::array::from_fn(|j| load(&src[j.min(c - 1)][i..]));
            if !mct {
                return v;
            }
            let [a, b, cr] = v;
            let g = _mm256_sub_epi32(a, _mm256_srai_epi32::<2>(_mm256_add_epi32(b, cr)));
            [_mm256_add_epi32(cr, g), g, _mm256_add_epi32(b, g)]
        };
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (half(lo, i), half(hi, i));
            let px = std::array::from_fn(|j| [fix(l[j], j), fix(h[j], j)]);
            put16(px, c, &mut out[2 * i * c..]);
            i += 8;
        }
        i
    }

    /// 8 sample pairs a step from `i32` halves, clamped to `min..=max` and then shifted by
    /// `whole` into 16-bit words; returns the pairs done.
    #[target_feature(enable = "avx2")]
    pub(super) fn pairs16_i32(
        out: &mut [u16],
        lo: &[i32],
        hi: &[i32],
        [whole, min, max]: [i32; 3],
        n: usize,
    ) -> usize {
        let fix = |s: &[i32]| {
            let s = &s[..8];
            // SAFETY: `s` holds 8 samples.
            let v = unsafe { _mm256_loadu_si256(s.as_ptr().cast()) };
            let v = _mm256_min_epi32(
                _mm256_max_epi32(v, _mm256_set1_epi32(min)),
                _mm256_set1_epi32(max),
            );
            _mm256_add_epi32(v, _mm256_set1_epi32(whole))
        };
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let v = _mm256_packus_epi32(_mm256_unpacklo_epi32(l, h), _mm256_unpackhi_epi32(l, h));
            let o = &mut out[2 * i..2 * i + 16];
            // SAFETY: `o` holds 16 words.
            unsafe { _mm256_storeu_si256(o.as_mut_ptr().cast(), v) };
            i += 8;
        }
        i
    }

    /// 16 sample pairs a step from `i16` halves into 16-bit words; returns the pairs done.
    #[target_feature(enable = "avx2")]
    pub(super) fn pairs16_i16(
        out: &mut [u16],
        lo: &[i16],
        hi: &[i16],
        k: [i16; 3],
        n: usize,
    ) -> usize {
        let [whole, min, max] = k.map(|x| _mm256_set1_epi16(x));
        let fix = |s: &[i16]| {
            let s = &s[..16];
            // SAFETY: `s` holds 16 samples.
            let v = unsafe { _mm256_loadu_si256(s.as_ptr().cast()) };
            _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(v, whole), min), max)
        };
        let mut i = 0;
        while i + 16 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let (a, b) = (_mm256_unpacklo_epi16(l, h), _mm256_unpackhi_epi16(l, h));
            let o = &mut out[2 * i..2 * i + 32];
            // SAFETY: `o` holds 32 words.
            unsafe {
                let o = o.as_mut_ptr().cast::<__m256i>();
                _mm256_storeu_si256(o, _mm256_permute2x128_si256::<0x20>(a, b));
                _mm256_storeu_si256(o.add(1), _mm256_permute2x128_si256::<0x31>(a, b));
            }
            i += 16;
        }
        i
    }

    /// 8 sample pairs a step from `f32` halves into 16-bit words; returns the pairs done.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn pairs16_f32(
        out: &mut [u16],
        lo: &[f32],
        hi: &[f32],
        k: [f32; 3],
        n: usize,
    ) -> usize {
        let [shift, min, max] = k.map(|x| _mm256_set1_ps(256.0 * x));
        // As `fix` of [`pairs_f32`].
        let fix = |s: &[f32]| {
            let s = &s[..8];
            // SAFETY: `s` holds 8 samples.
            let v = unsafe { _mm256_loadu_ps(s.as_ptr()) };
            let x = _mm256_fmadd_ps(v, _mm256_set1_ps(256.0), shift);
            let x = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(x, min), max));
            _mm256_srai_epi32::<8>(_mm256_add_epi32(x, _mm256_set1_epi32(128)))
        };
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let v = _mm256_packus_epi32(_mm256_unpacklo_epi32(l, h), _mm256_unpackhi_epi32(l, h));
            let o = &mut out[2 * i..2 * i + 16];
            // SAFETY: `o` holds 16 words.
            unsafe { _mm256_storeu_si256(o.as_mut_ptr().cast(), v) };
            i += 8;
        }
        i
    }

    /// 16 pixel pairs a step from `f32` halves, then 8; returns the pairs done.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn pairs_f32(
        out: &mut [u8],
        lo: &[&[f32]],
        hi: &[&[f32]],
        k: [[f32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = lo.len();
        let load = |s: &[f32]| {
            let s = &s[..8];
            // SAFETY: `s` holds 8 samples.
            unsafe { _mm256_loadu_ps(s.as_ptr()) }
        };
        // The shifted sample times 256, which is exact, is clamped and truncated; rounding
        // off the eight fraction bits then rounds the sample half up, as `round` does a
        // value that is not negative. Not-a-number takes the lower bound, as it does there.
        let fix = |v: __m256, j: usize| {
            let [shift, lo, hi] = k[j].map(|x| _mm256_set1_ps(256.0 * x));
            let x = _mm256_fmadd_ps(v, _mm256_set1_ps(256.0), shift);
            let x = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(x, lo), hi));
            _mm256_srai_epi32::<8>(_mm256_add_epi32(x, _mm256_set1_epi32(128)))
        };
        let half = |src: &[&[f32]], i: usize| {
            let v: [__m256; 3] = std::array::from_fn(|j| load(&src[j.min(c - 1)][i..]));
            if !mct {
                return v;
            }
            let [y, cb, cr] = v;
            let m = |k: f32| _mm256_set1_ps(k);
            [
                _mm256_fmadd_ps(cr, m(1.402), y),
                _mm256_fnmadd_ps(cr, m(0.71414), _mm256_fnmadd_ps(cb, m(0.34413), y)),
                _mm256_fmadd_ps(cb, m(1.772), y),
            ]
        };
        let pixels = |i: usize| -> [[__m256i; 2]; 3] {
            let (l, h) = (half(lo, i), half(hi, i));
            std::array::from_fn(|j| [fix(l[j], j), fix(h[j], j)])
        };
        let pair = _mm256_setr_epi8(
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12,
            5, 13, 6, 14, 7, 15,
        );
        let mut i = 0;
        while i + 16 <= n {
            let (a, b) = (pixels(i), pixels(i + 8));
            // Low and high samples of 16 pairs to words in order, then bytes in pairs.
            let px: [__m256i; 3] = std::array::from_fn(|j| {
                let words = |s: usize| {
                    _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a[j][s], b[j][s]))
                };
                _mm256_shuffle_epi8(_mm256_packus_epi16(words(0), words(1)), pair)
            });
            let at = 2 * i * c;
            if c == 1 {
                let o = &mut out[at..at + 32];
                // SAFETY: `o` holds 32 bytes.
                unsafe { _mm256_storeu_si256(o.as_mut_ptr().cast(), px[0]) };
            } else {
                rgb96(px, &mut out[at..]);
            }
            i += 16;
        }
        while i + 8 <= n {
            put16(pixels(i), c, &mut out[2 * i * c..]);
            i += 8;
        }
        i
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn put_planes<const C: usize>(
        out: &mut [&mut [i32]],
        i: usize,
        l: [__m256i; C],
        h: [__m256i; C],
    ) {
        for j in 0..C {
            let (a, b) = (
                _mm256_unpacklo_epi32(l[j], h[j]),
                _mm256_unpackhi_epi32(l[j], h[j]),
            );
            // SAFETY: callers assert each plane holds at least `2 * (i + 8)` samples.
            unsafe {
                let p = out[j].as_mut_ptr().add(2 * i).cast::<__m256i>();
                _mm256_storeu_si256(p, _mm256_permute2x128_si256::<0x20>(a, b));
                _mm256_storeu_si256(p.add(1), _mm256_permute2x128_si256::<0x31>(a, b));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn pairs32_with<const C: usize>(
        out: &mut [&mut [i32]],
        lo: [&[i16]; C],
        hi: [&[i16]; C],
        n: usize,
        mix: impl Fn([__m128i; C]) -> [__m128i; C],
        fix: impl Fn(__m128i, usize) -> __m256i,
    ) -> usize {
        assert!(out.len() == C && out.iter().all(|o| o.len() >= 2 * n));
        assert!(lo.iter().chain(&hi).all(|s| s.len() >= n));
        let mut i = 0;
        while i + 8 <= n {
            let side = |s: &[&[i16]; C]| {
                mix(std::array::from_fn(|j| {
                    // SAFETY: `s[j]` holds at least 8 `i16` samples at `i..`.
                    unsafe { _mm_loadu_si128(s[j].as_ptr().add(i).cast()) }
                }))
            };
            let (l, h) = (side(&lo), side(&hi));
            let l: [__m256i; C] = std::array::from_fn(|j| fix(l[j], j));
            let h: [__m256i; C] = std::array::from_fn(|j| fix(h[j], j));
            // SAFETY: bounds checked above.
            unsafe { put_planes(out, i, l, h) };
            i += 8;
        }
        i
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn pairs32_i16(
        out: &mut [&mut [i32]],
        lo: &[&[i16]],
        hi: &[&[i16]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let fix = |v: __m128i, j: usize| {
            let [whole, min, max] = k[j].map(|x| _mm256_set1_epi32(x));
            let v = _mm256_cvtepi16_epi32(v);
            _mm256_add_epi32(_mm256_min_epi32(_mm256_max_epi32(v, min), max), whole)
        };
        let rct = |[a, b, c]: [__m128i; 3]| {
            let g = _mm_sub_epi16(a, _mm_srai_epi16::<2>(_mm_add_epi16(b, c)));
            [_mm_add_epi16(c, g), g, _mm_add_epi16(b, g)]
        };
        match (out.len(), lo, hi, mct) {
            (1, &[l], &[h], _) => pairs32_with(out, [l], [h], n, |v| v, fix),
            (3, &[a, b, c], &[d, e, f], true) => {
                pairs32_with(out, [a, b, c], [d, e, f], n, rct, fix)
            }
            (3, &[a, b, c], &[d, e, f], false) => {
                pairs32_with(out, [a, b, c], [d, e, f], n, |v| v, fix)
            }
            _ => 0,
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn pairs32_fix(
        out: &mut [&mut [i32]],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let per = _mm_set1_epi16(super::PER);
        let fix = |v: __m128i, j: usize| {
            let [whole, min, max] = k[j].map(|x| _mm256_set1_epi32(x));
            let v = _mm256_cvtepi16_epi32(_mm_mulhrs_epi16(v, per));
            _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(v, whole), min), max)
        };
        let [c402, c344, c714, c772] = super::ICT.map(|c| _mm_set1_epi16(c));
        let ict = |[y, cb, cr]: [__m128i; 3]| {
            let m = |v, c| _mm_mulhrs_epi16(v, c);
            [
                _mm_adds_epi16(_mm_adds_epi16(y, cr), m(cr, c402)),
                _mm_subs_epi16(_mm_subs_epi16(y, m(cb, c344)), m(cr, c714)),
                _mm_adds_epi16(_mm_adds_epi16(y, cb), m(cb, c772)),
            ]
        };
        let raw = fixed::raw;
        match (out.len(), lo, hi, mct) {
            (1, &[l], &[h], _) => pairs32_with(out, [raw(l)], [raw(h)], n, |v| v, fix),
            (3, &[a, b, c], &[d, e, f], true) => {
                pairs32_with(out, [a, b, c].map(raw), [d, e, f].map(raw), n, ict, fix)
            }
            (3, &[a, b, c], &[d, e, f], false) => {
                pairs32_with(out, [a, b, c].map(raw), [d, e, f].map(raw), n, |v| v, fix)
            }
            _ => 0,
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn pairs32_i32(
        out: &mut [&mut [i32]],
        lo: &[&[i32]],
        hi: &[&[i32]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = out.len();
        if (c != 1 && c != 3) || lo.len() != c || hi.len() != c {
            return 0;
        }
        assert!(out.iter().all(|o| o.len() >= 2 * n));
        assert!(lo.iter().chain(hi).all(|s| s.len() >= n));
        let k = k.map(|k| k.map(|x| _mm256_set1_epi32(x)));
        let fix = |v: __m256i, j: usize| {
            let [whole, min, max] = k[j];
            _mm256_add_epi32(_mm256_min_epi32(_mm256_max_epi32(v, min), max), whole)
        };
        let half = |src: &[&[i32]], i: usize| {
            let v: [__m256i; 3] = std::array::from_fn(|j| {
                // SAFETY: bounds checked above (`i + 8 <= n`).
                unsafe { _mm256_loadu_si256(src[j.min(c - 1)].as_ptr().add(i).cast()) }
            });
            if !mct {
                return v;
            }
            let [a, b, cr] = v;
            let g = _mm256_sub_epi32(a, _mm256_srai_epi32::<2>(_mm256_add_epi32(b, cr)));
            [_mm256_add_epi32(cr, g), g, _mm256_add_epi32(b, g)]
        };
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (half(lo, i), half(hi, i));
            let l: [__m256i; 3] = std::array::from_fn(|j| fix(l[j], j));
            let h: [__m256i; 3] = std::array::from_fn(|j| fix(h[j], j));
            // SAFETY: bounds checked above.
            unsafe {
                match c {
                    1 => put_planes(out, i, [l[0]], [h[0]]),
                    _ => put_planes(out, i, l, h),
                }
            }
            i += 8;
        }
        i
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn pairs32_f32(
        out: &mut [&mut [i32]],
        lo: &[&[f32]],
        hi: &[&[f32]],
        k: [[f32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = out.len();
        if (c != 1 && c != 3) || lo.len() != c || hi.len() != c {
            return 0;
        }
        assert!(out.iter().all(|o| o.len() >= 2 * n));
        assert!(lo.iter().chain(hi).all(|s| s.len() >= n));
        let k = k.map(|k| k.map(|x| _mm256_set1_ps(256.0 * x)));
        let fix = |v: __m256, j: usize| {
            let [shift, min, max] = k[j];
            let x = _mm256_fmadd_ps(v, _mm256_set1_ps(256.0), shift);
            let x = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(x, min), max));
            _mm256_srai_epi32::<8>(_mm256_add_epi32(x, _mm256_set1_epi32(128)))
        };
        let half = |src: &[&[f32]], i: usize| {
            let v: [__m256; 3] = std::array::from_fn(|j| {
                // SAFETY: bounds checked above (`i + 8 <= n`).
                unsafe { _mm256_loadu_ps(src[j.min(c - 1)].as_ptr().add(i)) }
            });
            if !mct {
                return v;
            }
            let [y, cb, cr] = v;
            let m = |k: f32| _mm256_set1_ps(k);
            [
                _mm256_fmadd_ps(cr, m(1.402), y),
                _mm256_fnmadd_ps(cr, m(0.71414), _mm256_fnmadd_ps(cb, m(0.34413), y)),
                _mm256_fmadd_ps(cb, m(1.772), y),
            ]
        };
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (half(lo, i), half(hi, i));
            let l: [__m256i; 3] = std::array::from_fn(|j| fix(l[j], j));
            let h: [__m256i; 3] = std::array::from_fn(|j| fix(h[j], j));
            // SAFETY: bounds checked above.
            unsafe {
                match c {
                    1 => put_planes(out, i, [l[0]], [h[0]]),
                    _ => put_planes(out, i, l, h),
                }
            }
            i += 8;
        }
        i
    }
}

/// The loops of the x86 `pack` for Arm's vector unit, half as many samples a step.
#[cfg(target_arch = "aarch64")]
mod pack {
    use super::{Fix, fixed};
    use std::arch::aarch64::*;

    /// Interleaves the 16-bit samples of three rows into pixels of six bytes, the high byte
    /// of a sample first when `big`, eight pixels a step; returns the pixels done.
    #[target_feature(enable = "neon")]
    pub(super) fn weave16(out: &mut [u8], rows: [&[u16]; 3], big: bool) -> usize {
        let n = rows
            .iter()
            .map(|r| r.len())
            .min()
            .unwrap_or(0)
            .min(out.len() / 6);
        let mut i = 0;
        while i + 8 <= n {
            let [a, b, c] = rows.map(|r| {
                let r = &r[i..i + 8];
                // SAFETY: `r` holds 8 samples.
                let v = unsafe { vld1q_u16(r.as_ptr()) };
                match big {
                    true => vreinterpretq_u16_u8(vrev16q_u8(vreinterpretq_u8_u16(v))),
                    false => v,
                }
            });
            let o = &mut out[6 * i..6 * i + 48];
            // SAFETY: `o` holds 48 bytes, which need no alignment as bytes.
            unsafe { vst3q_u8(o.as_mut_ptr(), weave(a, b, c)) };
            i += 8;
        }
        i
    }

    /// 4 pixel pairs a step from `f32` halves of three components into pixels of three
    /// 16-bit samples, the high byte first when `big`; returns the pairs done.
    #[target_feature(enable = "neon")]
    pub(super) fn pairs48_f32(
        out: &mut [u8],
        lo: [&[f32]; 3],
        hi: [&[f32]; 3],
        k: [[f32; 3]; 3],
        mct: bool,
        big: bool,
        n: usize,
    ) -> usize {
        let load = |s: &[f32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            unsafe { vld1q_f32(s.as_ptr()) }
        };
        let k = k.map(|k| k.map(|x| vdupq_n_f32(256.0 * x)));
        let half = |src: &[&[f32]; 3], i: usize| {
            let v = src.map(|s| load(&s[i..]));
            if !mct {
                return v;
            }
            let [y, cb, cr] = v;
            let m = |k: f32| vdupq_n_f32(k);
            [
                vfmaq_f32(y, cr, m(1.402)),
                vfmsq_f32(vfmsq_f32(y, cb, m(0.34413)), cr, m(0.71414)),
                vfmaq_f32(y, cb, m(1.772)),
            ]
        };
        let mut i = 0;
        while i + 4 <= n {
            let (l, h) = (half(&lo, i), half(&hi, i));
            let w: [uint16x8_t; 3] = std::array::from_fn(|j| {
                let (l, h) = (placed(l[j], k[j]), placed(h[j], k[j]));
                let v = vcombine_u16(vqmovun_s32(vzip1q_s32(l, h)), vqmovun_s32(vzip2q_s32(l, h)));
                match big {
                    true => vreinterpretq_u16_u8(vrev16q_u8(vreinterpretq_u8_u16(v))),
                    false => v,
                }
            });
            let o = &mut out[12 * i..12 * i + 48];
            // SAFETY: `o` holds 48 bytes, which need no alignment as bytes.
            unsafe { vst3q_u8(o.as_mut_ptr(), weave(w[0], w[1], w[2])) };
            i += 4;
        }
        i
    }

    /// Three rows of eight 16-bit samples as the three rows of bytes whose interleaving is
    /// theirs: a store of 16-bit triples would ask for an aligned place.
    #[inline]
    #[target_feature(enable = "neon")]
    fn weave(a: uint16x8_t, b: uint16x8_t, c: uint16x8_t) -> uint8x16x3_t {
        // Bytes of the 24 samples in pixel order, then every third byte to a row.
        let s = |v: uint16x8_t| vreinterpretq_u8_u16(v);
        let (a, b, c) = (s(a), s(b), s(c));
        let pick = |x: uint8x16_t, y: uint8x16_t, z: uint8x16_t, at: [u8; 16]| {
            // SAFETY: `at` is 16 bytes.
            let at = unsafe { vld1q_u8(at.as_ptr()) };
            vqtbl3q_u8(uint8x16x3_t(x, y, z), at)
        };
        const fn row(k: usize) -> [u8; 16] {
            let mut t = [0u8; 16];
            let mut i = 0;
            while i < 16 {
                let o = 3 * i + k;
                let (unit, byte) = (o / 2, o % 2);
                t[i] = (16 * (unit % 3) + 2 * (unit / 3) + byte) as u8;
                i += 1;
            }
            t
        }
        uint8x16x3_t(
            pick(a, b, c, const { row(0) }),
            pick(a, b, c, const { row(1) }),
            pick(a, b, c, const { row(2) }),
        )
    }

    /// 8 pixel pairs a step from the 16-bit halves of `C` components, a byte to a sample:
    /// `mix` is the colour transform of a step's low or high halves and `fix` what brings
    /// component `j` into a byte's range. Returns the pairs done.
    #[inline]
    #[target_feature(enable = "neon")]
    fn pairs16<const C: usize>(
        out: &mut [u8],
        lo: [&[i16]; C],
        hi: [&[i16]; C],
        n: usize,
        mix: impl Fn([int16x8_t; C]) -> [int16x8_t; C],
        fix: impl Fn(int16x8_t, usize) -> int16x8_t,
    ) -> usize {
        let n = n / 8 * 8;
        assert!(out.len() >= 2 * n * C && lo.iter().chain(&hi).all(|s| s.len() >= n));
        let (lo, hi) = (lo.map(<[i16]>::as_ptr), hi.map(<[i16]>::as_ptr));
        let out = out.as_mut_ptr();
        let mut i = 0;
        while i < n {
            // SAFETY: the assertion above covers every load and store.
            unsafe {
                let side =
                    |s: &[*const i16; C]| mix(std::array::from_fn(|j| vld1q_s16(s[j].add(i))));
                let (l, h) = (side(&lo), side(&hi));
                let px: [uint8x16_t; C] = std::array::from_fn(|j| {
                    let (l, h) = (vqmovun_s16(fix(l[j], j)), vqmovun_s16(fix(h[j], j)));
                    vcombine_u8(vzip1_u8(l, h), vzip2_u8(l, h))
                });
                let at = out.add(2 * i * C);
                match C {
                    1 => vst1q_u8(at, px[0]),
                    _ => vst3q_u8(at, uint8x16x3_t(px[0], px[1 % C], px[2 % C])),
                }
            }
            i += 8;
        }
        n
    }

    /// What brings a component within its clamp bounds and level shift `k`, both as 16-bit
    /// vectors; bounds that are all of a byte's range are left to the packing.
    #[inline]
    #[target_feature(enable = "neon")]
    fn bounds(k: &[[i32; 3]]) -> ([[int16x8_t; 3]; 3], bool) {
        let mut v = [[vdupq_n_s16(0); 3]; 3];
        for (v, k) in v.iter_mut().zip(k) {
            *v = k.map(|x| vdupq_n_s16(x as i16));
        }
        (v, k.iter().all(|k| k[1] == 0 && k[2] == 255))
    }

    /// 8 pixel pairs a step from `i16` halves; returns the pairs done.
    #[target_feature(enable = "neon")]
    pub(super) fn pairs_i16(
        out: &mut [u8],
        lo: &[&[i16]],
        hi: &[&[i16]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let (k, whole) = bounds(&k[..lo.len().min(3)]);
        let fix = |v: int16x8_t, j: usize| {
            let v = vqaddq_s16(v, k[j][0]);
            match whole {
                true => v,
                false => vminq_s16(vmaxq_s16(v, k[j][1]), k[j][2]),
            }
        };
        let rct = |[a, b, c]: [int16x8_t; 3]| {
            let g = vsubq_s16(a, vshrq_n_s16::<2>(vaddq_s16(b, c)));
            [vaddq_s16(c, g), g, vaddq_s16(b, g)]
        };
        match (lo, hi, mct) {
            (&[l], &[h], _) => pairs16(out, [l], [h], n, |v| v, fix),
            (&[a, b, c], &[d, e, f], true) => pairs16(out, [a, b, c], [d, e, f], n, rct, fix),
            (&[a, b, c], &[d, e, f], false) => pairs16(out, [a, b, c], [d, e, f], n, |v| v, fix),
            _ => 0,
        }
    }

    /// 8 pixel pairs a step from fixed halves; returns the pairs done. The rounding
    /// multiply differs from x86's only where both factors are the lowest number there is,
    /// and one factor here is always a constant that is not.
    #[target_feature(enable = "neon")]
    pub(super) fn pairs_fix(
        out: &mut [u8],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let (k, whole) = bounds(&k[..lo.len().min(3)]);
        let per = vdupq_n_s16(super::PER);
        let fix = |v: int16x8_t, j: usize| {
            let v = vqaddq_s16(vqrdmulhq_s16(v, per), k[j][0]);
            match whole {
                true => v,
                false => vminq_s16(vmaxq_s16(v, k[j][1]), k[j][2]),
            }
        };
        let [c402, c344, c714, c772] = super::ICT.map(|c| vdupq_n_s16(c));
        let ict = |[y, cb, cr]: [int16x8_t; 3]| {
            let m = |v, c| vqrdmulhq_s16(v, c);
            [
                vqaddq_s16(vqaddq_s16(y, cr), m(cr, c402)),
                vqsubq_s16(vqsubq_s16(y, m(cb, c344)), m(cr, c714)),
                vqaddq_s16(vqaddq_s16(y, cb), m(cb, c772)),
            ]
        };
        let raw = fixed::raw;
        match (lo, hi, mct) {
            (&[l], &[h], _) => pairs16(out, [raw(l)], [raw(h)], n, |v| v, fix),
            (&[a, b, c], &[d, e, f], true) => {
                pairs16(out, [a, b, c].map(raw), [d, e, f].map(raw), n, ict, fix)
            }
            (&[a, b, c], &[d, e, f], false) => {
                pairs16(out, [a, b, c].map(raw), [d, e, f].map(raw), n, |v| v, fix)
            }
            _ => 0,
        }
    }

    /// Whether any bit of `v` is set, as a sample that is zero if none is.
    #[inline]
    #[target_feature(enable = "neon")]
    fn any(v: int16x8_t) -> i16 {
        (vmaxvq_u16(vreinterpretq_u16_s16(v)) != 0) as i16
    }

    /// `src` shifted up by `sh` and times `m / 2^15` into `dst`, 8 samples a step; returns
    /// the samples done, and zero if they were all zero.
    #[target_feature(enable = "neon")]
    pub(super) fn scale_fix(src: &[i16], dst: &mut [i16], sh: u32, m: i16) -> (usize, i16) {
        let (count, m) = (vdupq_n_s16(sh as i16), vdupq_n_s16(m));
        let (src, _) = src.as_chunks::<8>();
        let (dst, _) = dst.as_chunks_mut::<8>();
        let mut all = vdupq_n_s16(0);
        for (d, s) in dst.iter_mut().zip(src) {
            // SAFETY: both chunks hold 8 samples.
            unsafe {
                let v = vld1q_s16(s.as_ptr());
                all = vorrq_s16(all, v);
                vst1q_s16(d.as_mut_ptr(), vqrdmulhq_s16(vshlq_s16(v, count), m));
            }
        }
        (8 * dst.len().min(src.len()), any(all))
    }

    /// `src` times `gain`, rounded, into 16 bits, 8 samples a step; returns the samples
    /// done, and zero if they all came out zero.
    #[target_feature(enable = "neon")]
    pub(super) fn lower_fix(src: &[f32], dst: &mut [i16], gain: f32) -> (usize, i16) {
        let gain = vdupq_n_f32(gain);
        let mut all = vdupq_n_s16(0);
        let (src, _) = src.as_chunks::<8>();
        let (dst, _) = dst.as_chunks_mut::<8>();
        for (d, s) in dst.iter_mut().zip(src) {
            // SAFETY: `s` holds 8 floats and `d` 8 samples.
            unsafe {
                let a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(s.as_ptr()), gain));
                let b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(s.as_ptr().add(4)), gain));
                let v = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
                all = vorrq_s16(all, v);
                vst1q_s16(d.as_mut_ptr(), v);
            }
        }
        (8 * dst.len().min(src.len()), any(all))
    }

    /// The bytes of 8 pixel pairs of a component from its low and high half samples in
    /// 32-bit lanes, four pairs to `a` and four to `b`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn bytes(a: [int32x4_t; 2], b: [int32x4_t; 2]) -> uint8x16_t {
        let words = |[l, h]: [int32x4_t; 2]| {
            vcombine_s16(vqmovn_s32(vzip1q_s32(l, h)), vqmovn_s32(vzip2q_s32(l, h)))
        };
        vcombine_u8(vqmovun_s16(words(a)), vqmovun_s16(words(b)))
    }

    /// Stores the 16 pixels `px` of `c` components at `out`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn put(px: [uint8x16_t; 3], c: usize, out: &mut [u8]) {
        let out = &mut out[..16 * c.min(3)];
        // SAFETY: `out` holds 16 bytes for one component and 48 for three.
        unsafe {
            match c {
                1 => vst1q_u8(out.as_mut_ptr(), px[0]),
                _ => vst3q_u8(out.as_mut_ptr(), uint8x16x3_t(px[0], px[1], px[2])),
            }
        }
    }

    /// 8 pixel pairs a step from `i32` halves; returns the pairs done.
    #[target_feature(enable = "neon")]
    pub(super) fn pairs_i32(
        out: &mut [u8],
        lo: &[&[i32]],
        hi: &[&[i32]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = lo.len();
        if c != 1 && c != 3 {
            return 0;
        }
        let load = |s: &[i32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            unsafe { vld1q_s32(s.as_ptr()) }
        };
        // Clamping before the shift is exact and cannot overflow: the bounds are bytes.
        let fix = |v: int32x4_t, j: usize| {
            let [whole, lo, hi] = k[j];
            let lo = vdupq_n_s32((lo as i64 - whole as i64).max(i32::MIN as i64) as i32);
            let hi = vdupq_n_s32((hi as i64 - whole as i64).min(i32::MAX as i64) as i32);
            vaddq_s32(vminq_s32(vmaxq_s32(v, lo), hi), vdupq_n_s32(whole))
        };
        let half = |src: &[&[i32]], i: usize| {
            let v: [int32x4_t; 3] = std::array::from_fn(|j| load(&src[j.min(c - 1)][i..]));
            if !mct {
                return v;
            }
            let [a, b, cr] = v;
            let g = vsubq_s32(a, vshrq_n_s32::<2>(vaddq_s32(b, cr)));
            [vaddq_s32(cr, g), g, vaddq_s32(b, g)]
        };
        let pixels = |i: usize| -> [[int32x4_t; 2]; 3] {
            let (l, h) = (half(lo, i), half(hi, i));
            std::array::from_fn(|j| [fix(l[j], j), fix(h[j], j)])
        };
        let mut i = 0;
        while i + 8 <= n {
            let (a, b) = (pixels(i), pixels(i + 4));
            put(
                std::array::from_fn(|j| bytes(a[j], b[j])),
                c,
                &mut out[2 * i * c..],
            );
            i += 8;
        }
        i
    }

    /// 4 sample pairs a step from `i32` halves, clamped to `min..=max` and then shifted by
    /// `whole` into 16-bit words; returns the pairs done.
    #[target_feature(enable = "neon")]
    pub(super) fn pairs16_i32(
        out: &mut [u16],
        lo: &[i32],
        hi: &[i32],
        [whole, min, max]: [i32; 3],
        n: usize,
    ) -> usize {
        let fix = |s: &[i32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            let v = unsafe { vld1q_s32(s.as_ptr()) };
            let v = vminq_s32(vmaxq_s32(v, vdupq_n_s32(min)), vdupq_n_s32(max));
            vaddq_s32(v, vdupq_n_s32(whole))
        };
        let mut i = 0;
        while i + 4 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let v = vcombine_u16(vqmovun_s32(vzip1q_s32(l, h)), vqmovun_s32(vzip2q_s32(l, h)));
            let o = &mut out[2 * i..2 * i + 8];
            // SAFETY: `o` holds 8 words.
            unsafe { vst1q_u16(o.as_mut_ptr(), v) };
            i += 4;
        }
        i
    }

    /// 8 sample pairs a step from `i16` halves into 16-bit words; returns the pairs done.
    #[target_feature(enable = "neon")]
    pub(super) fn pairs16_i16(
        out: &mut [u16],
        lo: &[i16],
        hi: &[i16],
        k: [i16; 3],
        n: usize,
    ) -> usize {
        let [whole, min, max] = k.map(|x| vdupq_n_s16(x));
        let fix = |s: &[i16]| {
            let s = &s[..8];
            // SAFETY: `s` holds 8 samples.
            let v = unsafe { vld1q_s16(s.as_ptr()) };
            vminq_s16(vmaxq_s16(vqaddq_s16(v, whole), min), max)
        };
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let o = &mut out[2 * i..2 * i + 16];
            // SAFETY: `o` holds 16 words.
            unsafe {
                let o = o.as_mut_ptr().cast::<i16>();
                vst1q_s16(o, vzip1q_s16(l, h));
                vst1q_s16(o.add(8), vzip2q_s16(l, h));
            }
            i += 8;
        }
        i
    }

    /// What takes a float sample to its place: the shifted sample times 256, which is
    /// exact, is clamped and truncated; rounding off the eight fraction bits then rounds
    /// the sample half up, as `round` does a value that is not negative. Not-a-number takes
    /// the lower bound, as it does there. `k`: the shift and the bounds, each times 256.
    #[inline]
    #[target_feature(enable = "neon")]
    fn placed(v: float32x4_t, [shift, lo, hi]: [float32x4_t; 3]) -> int32x4_t {
        let x = vfmaq_f32(shift, v, vdupq_n_f32(256.0));
        let x = vcvtq_s32_f32(vminnmq_f32(vmaxnmq_f32(x, lo), hi));
        vshrq_n_s32::<8>(vaddq_s32(x, vdupq_n_s32(128)))
    }

    /// 4 sample pairs a step from `f32` halves into 16-bit words; returns the pairs done.
    #[target_feature(enable = "neon")]
    pub(super) fn pairs16_f32(
        out: &mut [u16],
        lo: &[f32],
        hi: &[f32],
        k: [f32; 3],
        n: usize,
    ) -> usize {
        let k = k.map(|x| vdupq_n_f32(256.0 * x));
        let fix = |s: &[f32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            placed(unsafe { vld1q_f32(s.as_ptr()) }, k)
        };
        let mut i = 0;
        while i + 4 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let v = vcombine_u16(vqmovun_s32(vzip1q_s32(l, h)), vqmovun_s32(vzip2q_s32(l, h)));
            let o = &mut out[2 * i..2 * i + 8];
            // SAFETY: `o` holds 8 words.
            unsafe { vst1q_u16(o.as_mut_ptr(), v) };
            i += 4;
        }
        i
    }

    /// 8 pixel pairs a step from `f32` halves; returns the pairs done.
    #[target_feature(enable = "neon")]
    pub(super) fn pairs_f32(
        out: &mut [u8],
        lo: &[&[f32]],
        hi: &[&[f32]],
        k: [[f32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = lo.len();
        if c != 1 && c != 3 {
            return 0;
        }
        let load = |s: &[f32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            unsafe { vld1q_f32(s.as_ptr()) }
        };
        let k = k.map(|k| k.map(|x| vdupq_n_f32(256.0 * x)));
        let half = |src: &[&[f32]], i: usize| {
            let v: [float32x4_t; 3] = std::array::from_fn(|j| load(&src[j.min(c - 1)][i..]));
            if !mct {
                return v;
            }
            let [y, cb, cr] = v;
            let m = |k: f32| vdupq_n_f32(k);
            [
                vfmaq_f32(y, cr, m(1.402)),
                vfmsq_f32(vfmsq_f32(y, cb, m(0.34413)), cr, m(0.71414)),
                vfmaq_f32(y, cb, m(1.772)),
            ]
        };
        let pixels = |i: usize| -> [[int32x4_t; 2]; 3] {
            let (l, h) = (half(lo, i), half(hi, i));
            std::array::from_fn(|j| [placed(l[j], k[j]), placed(h[j], k[j])])
        };
        let mut i = 0;
        while i + 8 <= n {
            let (a, b) = (pixels(i), pixels(i + 4));
            put(
                std::array::from_fn(|j| bytes(a[j], b[j])),
                c,
                &mut out[2 * i * c..],
            );
            i += 8;
        }
        i
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn put_planes<const C: usize>(
        out: &mut [&mut [i32]],
        i: usize,
        l: [int32x4_t; C],
        h: [int32x4_t; C],
    ) {
        for j in 0..C {
            // SAFETY: callers assert each plane holds at least `2 * (i + 4)` samples.
            unsafe {
                let p = out[j].as_mut_ptr().add(2 * i);
                vst1q_s32(p, vzip1q_s32(l[j], h[j]));
                vst1q_s32(p.add(4), vzip2q_s32(l[j], h[j]));
            }
        }
    }

    #[target_feature(enable = "neon")]
    fn pairs32_with<const C: usize>(
        out: &mut [&mut [i32]],
        lo: [&[i16]; C],
        hi: [&[i16]; C],
        n: usize,
        mix: impl Fn([int16x8_t; C]) -> [int16x8_t; C],
        fix: impl Fn(int32x4_t, usize) -> int32x4_t,
    ) -> usize {
        assert!(out.len() == C && out.iter().all(|o| o.len() >= 2 * n));
        assert!(lo.iter().chain(&hi).all(|s| s.len() >= n));
        let mut i = 0;
        while i + 8 <= n {
            let side = |s: &[&[i16]; C]| {
                mix(std::array::from_fn(|j| {
                    // SAFETY: `s[j]` holds at least 8 `i16` samples at `i..`.
                    unsafe { vld1q_s16(s[j].as_ptr().add(i)) }
                }))
            };
            let (l, h) = (side(&lo), side(&hi));
            let l0: [int32x4_t; C] = std::array::from_fn(|j| fix(vmovl_s16(vget_low_s16(l[j])), j));
            let h0: [int32x4_t; C] = std::array::from_fn(|j| fix(vmovl_s16(vget_low_s16(h[j])), j));
            let l1: [int32x4_t; C] = std::array::from_fn(|j| fix(vmovl_high_s16(l[j]), j));
            let h1: [int32x4_t; C] = std::array::from_fn(|j| fix(vmovl_high_s16(h[j]), j));
            // SAFETY: bounds checked above (`i + 8 <= n`).
            unsafe {
                put_planes(out, i, l0, h0);
                put_planes(out, i + 4, l1, h1);
            }
            i += 8;
        }
        i
    }

    #[target_feature(enable = "neon")]
    pub(super) fn pairs32_i16(
        out: &mut [&mut [i32]],
        lo: &[&[i16]],
        hi: &[&[i16]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let fix = |v: int32x4_t, j: usize| {
            let [whole, min, max] = k[j].map(|x| vdupq_n_s32(x));
            vaddq_s32(vminq_s32(vmaxq_s32(v, min), max), whole)
        };
        let rct = |[a, b, c]: [int16x8_t; 3]| {
            let g = vsubq_s16(a, vshrq_n_s16::<2>(vaddq_s16(b, c)));
            [vaddq_s16(c, g), g, vaddq_s16(b, g)]
        };
        match (out.len(), lo, hi, mct) {
            (1, &[l], &[h], _) => pairs32_with(out, [l], [h], n, |v| v, fix),
            (3, &[a, b, c], &[d, e, f], true) => {
                pairs32_with(out, [a, b, c], [d, e, f], n, rct, fix)
            }
            (3, &[a, b, c], &[d, e, f], false) => {
                pairs32_with(out, [a, b, c], [d, e, f], n, |v| v, fix)
            }
            _ => 0,
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) fn pairs32_fix(
        out: &mut [&mut [i32]],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let per = vdupq_n_s16(super::PER);
        let scale = |mut v: [int16x8_t; 3]| {
            for x in &mut v {
                *x = vqrdmulhq_s16(*x, per);
            }
            v
        };
        let [c402, c344, c714, c772] = super::ICT.map(|c| vdupq_n_s16(c));
        let ict = |[y, cb, cr]: [int16x8_t; 3]| {
            let m = |v, c| vqrdmulhq_s16(v, c);
            scale([
                vqaddq_s16(vqaddq_s16(y, cr), m(cr, c402)),
                vqsubq_s16(vqsubq_s16(y, m(cb, c344)), m(cr, c714)),
                vqaddq_s16(vqaddq_s16(y, cb), m(cb, c772)),
            ])
        };
        let fix = |v: int32x4_t, j: usize| {
            let [whole, min, max] = k[j].map(|x| vdupq_n_s32(x));
            vminq_s32(vmaxq_s32(vaddq_s32(v, whole), min), max)
        };
        let raw = fixed::raw;
        match (out.len(), lo, hi, mct) {
            (1, &[l], &[h], _) => pairs32_with(
                out,
                [raw(l)],
                [raw(h)],
                n,
                |[x]| [vqrdmulhq_s16(x, per)],
                fix,
            ),
            (3, &[a, b, c], &[d, e, f], true) => {
                pairs32_with(out, [a, b, c].map(raw), [d, e, f].map(raw), n, ict, fix)
            }
            (3, &[a, b, c], &[d, e, f], false) => {
                pairs32_with(out, [a, b, c].map(raw), [d, e, f].map(raw), n, scale, fix)
            }
            _ => 0,
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) fn pairs32_i32(
        out: &mut [&mut [i32]],
        lo: &[&[i32]],
        hi: &[&[i32]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = out.len();
        if (c != 1 && c != 3) || lo.len() != c || hi.len() != c {
            return 0;
        }
        assert!(out.iter().all(|o| o.len() >= 2 * n));
        assert!(lo.iter().chain(hi).all(|s| s.len() >= n));
        let k = k.map(|k| k.map(|x| vdupq_n_s32(x)));
        let fix = |v: int32x4_t, j: usize| {
            let [whole, min, max] = k[j];
            vaddq_s32(vminq_s32(vmaxq_s32(v, min), max), whole)
        };
        let half = |src: &[&[i32]], i: usize| {
            let v: [int32x4_t; 3] = std::array::from_fn(|j| {
                // SAFETY: bounds checked above (`i + 4 <= n`).
                unsafe { vld1q_s32(src[j.min(c - 1)].as_ptr().add(i)) }
            });
            if !mct {
                return v;
            }
            let [a, b, cr] = v;
            let g = vsubq_s32(a, vshrq_n_s32::<2>(vaddq_s32(b, cr)));
            [vaddq_s32(cr, g), g, vaddq_s32(b, g)]
        };
        let mut i = 0;
        while i + 4 <= n {
            let (l, h) = (half(lo, i), half(hi, i));
            let l: [int32x4_t; 3] = std::array::from_fn(|j| fix(l[j], j));
            let h: [int32x4_t; 3] = std::array::from_fn(|j| fix(h[j], j));
            // SAFETY: bounds checked above.
            unsafe {
                match c {
                    1 => put_planes(out, i, [l[0]], [h[0]]),
                    _ => put_planes(out, i, l, h),
                }
            }
            i += 4;
        }
        i
    }

    #[target_feature(enable = "neon")]
    pub(super) fn pairs32_f32(
        out: &mut [&mut [i32]],
        lo: &[&[f32]],
        hi: &[&[f32]],
        k: [[f32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = out.len();
        if (c != 1 && c != 3) || lo.len() != c || hi.len() != c {
            return 0;
        }
        assert!(out.iter().all(|o| o.len() >= 2 * n));
        assert!(lo.iter().chain(hi).all(|s| s.len() >= n));
        let k = k.map(|k| k.map(|x| vdupq_n_f32(256.0 * x)));
        let half = |src: &[&[f32]], i: usize| {
            let v: [float32x4_t; 3] = std::array::from_fn(|j| {
                // SAFETY: bounds checked above (`i + 4 <= n`).
                unsafe { vld1q_f32(src[j.min(c - 1)].as_ptr().add(i)) }
            });
            if !mct {
                return v;
            }
            let [y, cb, cr] = v;
            let m = |k: f32| vdupq_n_f32(k);
            [
                vfmaq_f32(y, cr, m(1.402)),
                vfmsq_f32(vfmsq_f32(y, cb, m(0.34413)), cr, m(0.71414)),
                vfmaq_f32(y, cb, m(1.772)),
            ]
        };
        let mut i = 0;
        while i + 4 <= n {
            let (l, h) = (half(lo, i), half(hi, i));
            let l: [int32x4_t; 3] = std::array::from_fn(|j| placed(l[j], k[j]));
            let h: [int32x4_t; 3] = std::array::from_fn(|j| placed(h[j], k[j]));
            // SAFETY: bounds checked above.
            unsafe {
                match c {
                    1 => put_planes(out, i, [l[0]], [h[0]]),
                    _ => put_planes(out, i, l, h),
                }
            }
            i += 4;
        }
        i
    }
}

/// The kernels of the Arm `pack` for WebAssembly's vector unit. They are unsafe as their
/// namesakes are, whose callers they share, with nothing to keep.
#[cfg(target_feature = "simd128")]
#[allow(clippy::missing_safety_doc)]
mod pack {
    use super::{Fix, fixed};
    use std::arch::wasm32::*;

    /// Stores 16 pixels of three bytes, a row of `px` a component, at `at`.
    ///
    /// # Safety
    /// `at` is good for 48 bytes.
    #[inline(always)]
    unsafe fn put3(at: *mut u8, [r, g, b]: [v128; 3]) {
        let a = i8x16_shuffle::<0, 16, 0, 1, 17, 0, 2, 18, 0, 3, 19, 0, 4, 20, 0, 5>(r, g);
        let c = i8x16_shuffle::<21, 0, 6, 22, 0, 7, 23, 0, 8, 24, 0, 9, 25, 0, 10, 26>(r, g);
        let e = i8x16_shuffle::<0, 11, 27, 0, 12, 28, 0, 13, 29, 0, 14, 30, 0, 15, 31, 0>(r, g);
        // SAFETY: the caller's.
        unsafe {
            v128_store(
                at.cast(),
                i8x16_shuffle::<0, 1, 16, 3, 4, 17, 6, 7, 18, 9, 10, 19, 12, 13, 20, 15>(a, b),
            );
            v128_store(
                at.add(16).cast(),
                i8x16_shuffle::<0, 21, 2, 3, 22, 5, 6, 23, 8, 9, 24, 11, 12, 25, 14, 15>(c, b),
            );
            v128_store(
                at.add(32).cast(),
                i8x16_shuffle::<26, 1, 2, 27, 4, 5, 28, 7, 8, 29, 10, 11, 30, 13, 14, 31>(e, b),
            );
        }
    }

    /// 8 pixel pairs a step from the 16-bit halves of `C` components, a byte to a sample:
    /// `mix` is the colour transform of a step's low or high halves and `fix` what brings
    /// component `j` into a byte's range. Returns the pairs done.
    #[inline(always)]
    fn pairs16<const C: usize>(
        out: &mut [u8],
        lo: [&[i16]; C],
        hi: [&[i16]; C],
        n: usize,
        mix: impl Fn([v128; C]) -> [v128; C],
        fix: impl Fn(v128, usize) -> v128,
    ) -> usize {
        let n = n / 8 * 8;
        assert!(out.len() >= 2 * n * C && lo.iter().chain(&hi).all(|s| s.len() >= n));
        let (lo, hi) = (lo.map(<[i16]>::as_ptr), hi.map(<[i16]>::as_ptr));
        let out = out.as_mut_ptr();
        let mut i = 0;
        while i < n {
            // SAFETY: the assertion above covers every load and store.
            unsafe {
                let side = |s: &[*const i16; C]| {
                    mix(std::array::from_fn(|j| v128_load(s[j].add(i).cast())))
                };
                let (l, h) = (side(&lo), side(&hi));
                let px: [v128; C] = std::array::from_fn(|j| {
                    let v = u8x16_narrow_i16x8(fix(l[j], j), fix(h[j], j));
                    i8x16_shuffle::<0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15>(v, v)
                });
                let at = out.add(2 * i * C);
                match C {
                    1 => v128_store(at.cast(), px[0]),
                    _ => put3(at, [px[0], px[1 % C], px[2 % C]]),
                }
            }
            i += 8;
        }
        n
    }

    /// What brings a component within its clamp bounds and level shift `k`, both as 16-bit
    /// vectors; bounds that are all of a byte's range are left to the packing.
    #[inline(always)]
    fn bounds(k: &[[i32; 3]]) -> ([[v128; 3]; 3], bool) {
        let mut v = [[i16x8_splat(0); 3]; 3];
        for (v, k) in v.iter_mut().zip(k) {
            *v = k.map(|x| i16x8_splat(x as i16));
        }
        (v, k.iter().all(|k| k[1] == 0 && k[2] == 255))
    }

    /// 8 pixel pairs a step from `i16` halves; returns the pairs done.
    pub(super) unsafe fn pairs_i16(
        out: &mut [u8],
        lo: &[&[i16]],
        hi: &[&[i16]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let (k, whole) = bounds(&k[..lo.len().min(3)]);
        let fix = |v: v128, j: usize| {
            let v = i16x8_add_sat(v, k[j][0]);
            match whole {
                true => v,
                false => i16x8_min(i16x8_max(v, k[j][1]), k[j][2]),
            }
        };
        let rct = |[a, b, c]: [v128; 3]| {
            let g = i16x8_sub(a, i16x8_shr(i16x8_add(b, c), 2));
            [i16x8_add(c, g), g, i16x8_add(b, g)]
        };
        match (lo, hi, mct) {
            (&[l], &[h], _) => pairs16(out, [l], [h], n, |v| v, fix),
            (&[a, b, c], &[d, e, f], true) => pairs16(out, [a, b, c], [d, e, f], n, rct, fix),
            (&[a, b, c], &[d, e, f], false) => pairs16(out, [a, b, c], [d, e, f], n, |v| v, fix),
            _ => 0,
        }
    }

    /// 8 pixel pairs a step from fixed halves; returns the pairs done. As on Arm, the
    /// rounding multiply is [`fixed::mulhrs`] for the constants it is given here.
    pub(super) unsafe fn pairs_fix(
        out: &mut [u8],
        lo: &[&[Fix]],
        hi: &[&[Fix]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let (k, whole) = bounds(&k[..lo.len().min(3)]);
        let per = i16x8_splat(super::PER);
        let fix = |v: v128, j: usize| {
            let v = i16x8_add_sat(i16x8_q15mulr_sat(v, per), k[j][0]);
            match whole {
                true => v,
                false => i16x8_min(i16x8_max(v, k[j][1]), k[j][2]),
            }
        };
        let [c402, c344, c714, c772] = super::ICT.map(|c| i16x8_splat(c));
        let ict = |[y, cb, cr]: [v128; 3]| {
            let m = i16x8_q15mulr_sat;
            [
                i16x8_add_sat(i16x8_add_sat(y, cr), m(cr, c402)),
                i16x8_sub_sat(i16x8_sub_sat(y, m(cb, c344)), m(cr, c714)),
                i16x8_add_sat(i16x8_add_sat(y, cb), m(cb, c772)),
            ]
        };
        let raw = fixed::raw;
        match (lo, hi, mct) {
            (&[l], &[h], _) => pairs16(out, [raw(l)], [raw(h)], n, |v| v, fix),
            (&[a, b, c], &[d, e, f], true) => {
                pairs16(out, [a, b, c].map(raw), [d, e, f].map(raw), n, ict, fix)
            }
            (&[a, b, c], &[d, e, f], false) => {
                pairs16(out, [a, b, c].map(raw), [d, e, f].map(raw), n, |v| v, fix)
            }
            _ => 0,
        }
    }

    /// `src` shifted up by `sh` and times `m / 2^15` into `dst`, 8 samples a step; returns
    /// the samples done, and zero if they were all zero.
    pub(super) unsafe fn scale_fix(src: &[i16], dst: &mut [i16], sh: u32, m: i16) -> (usize, i16) {
        let m = i16x8_splat(m);
        let (src, _) = src.as_chunks::<8>();
        let (dst, _) = dst.as_chunks_mut::<8>();
        let mut all = i16x8_splat(0);
        for (d, s) in dst.iter_mut().zip(src) {
            // SAFETY: both chunks hold 8 samples.
            unsafe {
                let v = v128_load(s.as_ptr().cast());
                all = v128_or(all, v);
                v128_store(
                    d.as_mut_ptr().cast(),
                    i16x8_q15mulr_sat(i16x8_shl(v, sh), m),
                );
            }
        }
        (8 * dst.len().min(src.len()), v128_any_true(all) as i16)
    }

    /// `src` times `gain`, rounded, into 16 bits, 8 samples a step; returns the samples
    /// done, and zero if they all came out zero.
    pub(super) unsafe fn lower_fix(src: &[f32], dst: &mut [i16], gain: f32) -> (usize, i16) {
        let gain = f32x4_splat(gain);
        let mut all = i16x8_splat(0);
        let (src, _) = src.as_chunks::<8>();
        let (dst, _) = dst.as_chunks_mut::<8>();
        for (d, s) in dst.iter_mut().zip(src) {
            // SAFETY: `s` holds 8 floats and `d` 8 samples.
            unsafe {
                let near = |p: *const f32| {
                    i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(p.cast()), gain)))
                };
                let v = i16x8_narrow_i32x4(near(s.as_ptr()), near(s.as_ptr().add(4)));
                all = v128_or(all, v);
                v128_store(d.as_mut_ptr().cast(), v);
            }
        }
        (8 * dst.len().min(src.len()), v128_any_true(all) as i16)
    }

    /// Low and high samples in 32-bit lanes by turns, the first four and the last four.
    #[inline(always)]
    fn turns(l: v128, h: v128) -> (v128, v128) {
        (
            i32x4_shuffle::<0, 4, 1, 5>(l, h),
            i32x4_shuffle::<2, 6, 3, 7>(l, h),
        )
    }

    /// 8 pixel pairs a step from `i32` halves; returns the pairs done.
    pub(super) unsafe fn pairs_i32(
        out: &mut [u8],
        lo: &[&[i32]],
        hi: &[&[i32]],
        k: [[i32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = lo.len();
        if c != 1 && c != 3 {
            return 0;
        }
        let load = |s: &[i32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            unsafe { v128_load(s.as_ptr().cast()) }
        };
        // Clamping before the shift is exact and cannot overflow: the bounds are bytes.
        let fix = |v: v128, j: usize| {
            let [whole, lo, hi] = k[j];
            let lo = i32x4_splat((lo as i64 - whole as i64).max(i32::MIN as i64) as i32);
            let hi = i32x4_splat((hi as i64 - whole as i64).min(i32::MAX as i64) as i32);
            i32x4_add(i32x4_min(i32x4_max(v, lo), hi), i32x4_splat(whole))
        };
        let half = |src: &[&[i32]], i: usize| {
            let v: [v128; 3] = std::array::from_fn(|j| load(&src[j.min(c - 1)][i..]));
            if !mct {
                return v;
            }
            let [a, b, cr] = v;
            let g = i32x4_sub(a, i32x4_shr(i32x4_add(b, cr), 2));
            [i32x4_add(cr, g), g, i32x4_add(b, g)]
        };
        // The words of four pixel pairs of each component.
        let words = |i: usize| -> [v128; 3] {
            let (l, h) = (half(lo, i), half(hi, i));
            std::array::from_fn(|j| {
                let (a, b) = turns(fix(l[j], j), fix(h[j], j));
                i16x8_narrow_i32x4(a, b)
            })
        };
        let mut i = 0;
        while i + 8 <= n {
            let (a, b) = (words(i), words(i + 4));
            let px: [v128; 3] = std::array::from_fn(|j| u8x16_narrow_i16x8(a[j], b[j]));
            let o = &mut out[2 * i * c..][..16 * c];
            // SAFETY: `o` holds 16 bytes for one component and 48 for three.
            unsafe {
                match c {
                    1 => v128_store(o.as_mut_ptr().cast(), px[0]),
                    _ => put3(o.as_mut_ptr(), px),
                }
            }
            i += 8;
        }
        i
    }

    /// 4 sample pairs a step from `i32` halves, clamped to `min..=max` and then shifted by
    /// `whole` into 16-bit words; returns the pairs done.
    pub(super) unsafe fn pairs16_i32(
        out: &mut [u16],
        lo: &[i32],
        hi: &[i32],
        [whole, min, max]: [i32; 3],
        n: usize,
    ) -> usize {
        let fix = |s: &[i32]| {
            let s = &s[..4];
            // SAFETY: `s` holds 4 samples.
            let v = unsafe { v128_load(s.as_ptr().cast()) };
            let v = i32x4_min(i32x4_max(v, i32x4_splat(min)), i32x4_splat(max));
            i32x4_add(v, i32x4_splat(whole))
        };
        let mut i = 0;
        while i + 4 <= n {
            let (a, b) = turns(fix(&lo[i..]), fix(&hi[i..]));
            let o = &mut out[2 * i..2 * i + 8];
            // SAFETY: `o` holds 8 words.
            unsafe { v128_store(o.as_mut_ptr().cast(), u16x8_narrow_i32x4(a, b)) };
            i += 4;
        }
        i
    }

    /// 8 sample pairs a step from `i16` halves into 16-bit words; returns the pairs done.
    pub(super) unsafe fn pairs16_i16(
        out: &mut [u16],
        lo: &[i16],
        hi: &[i16],
        k: [i16; 3],
        n: usize,
    ) -> usize {
        let [whole, min, max] = k.map(|x| i16x8_splat(x));
        let fix = |s: &[i16]| {
            let s = &s[..8];
            // SAFETY: `s` holds 8 samples.
            let v = unsafe { v128_load(s.as_ptr().cast()) };
            i16x8_min(i16x8_max(i16x8_add_sat(v, whole), min), max)
        };
        let mut i = 0;
        while i + 8 <= n {
            let (l, h) = (fix(&lo[i..]), fix(&hi[i..]));
            let o = &mut out[2 * i..2 * i + 16];
            // SAFETY: `o` holds 16 words.
            unsafe {
                let o = o.as_mut_ptr();
                v128_store(o.cast(), i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(l, h));
                v128_store(
                    o.add(8).cast(),
                    i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(l, h),
                );
            }
            i += 8;
        }
        i
    }
    /// Stores 8 pixels of three 16-bit samples, a row of `px` a component, at `at`.
    ///
    /// # Safety
    /// `at` is good for 48 bytes.
    #[inline(always)]
    unsafe fn put48(at: *mut u8, [a, b, c]: [v128; 3]) {
        let x = i16x8_shuffle::<0, 8, 0, 1, 9, 0, 2, 10>(a, b);
        let y = i16x8_shuffle::<0, 3, 11, 0, 4, 12, 0, 5>(a, b);
        let z = i16x8_shuffle::<13, 0, 6, 14, 0, 7, 15, 0>(a, b);
        // SAFETY: the caller's.
        unsafe {
            v128_store(at.cast(), i16x8_shuffle::<0, 1, 8, 3, 4, 9, 6, 7>(x, c));
            v128_store(
                at.add(16).cast(),
                i16x8_shuffle::<10, 1, 2, 11, 4, 5, 12, 7>(y, c),
            );
            v128_store(
                at.add(32).cast(),
                i16x8_shuffle::<0, 13, 2, 3, 14, 5, 6, 15>(z, c),
            );
        }
    }

    /// 16-bit samples with the high byte first when `big`.
    #[inline(always)]
    fn ordered(v: v128, big: bool) -> v128 {
        match big {
            true => i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v, v),
            false => v,
        }
    }

    /// Interleaves the 16-bit samples of three rows into pixels of six bytes, the high byte
    /// of a sample first when `big`, eight pixels a step; returns the pixels done.
    pub(super) unsafe fn weave16(out: &mut [u8], rows: [&[u16]; 3], big: bool) -> usize {
        let n = rows
            .iter()
            .map(|r| r.len())
            .min()
            .unwrap_or(0)
            .min(out.len() / 6);
        let mut i = 0;
        while i + 8 <= n {
            let px = rows.map(|r| {
                let r = &r[i..i + 8];
                // SAFETY: `r` holds 8 samples.
                ordered(unsafe { v128_load(r.as_ptr().cast()) }, big)
            });
            let o = &mut out[6 * i..6 * i + 48];
            // SAFETY: `o` holds 48 bytes.
            unsafe { put48(o.as_mut_ptr(), px) };
            i += 8;
        }
        i
    }

    /// What takes a float sample to its place, as on Arm: times 256 is exact, so the sum
    /// with the shift is rounded once without a fused instruction.
    #[inline(always)]
    fn placed(v: v128, [shift, lo, hi]: [v128; 3]) -> v128 {
        let x = f32x4_add(f32x4_mul(v, f32x4_splat(256.0)), shift);
        // Not-a-number takes the lower bound.
        let x = i32x4_trunc_sat_f32x4(f32x4_pmin(hi, f32x4_pmax(lo, x)));
        i32x4_shr(i32x4_add(x, i32x4_splat(128)), 8)
    }

    /// Four floats of `s`.
    #[inline(always)]
    fn floats(s: &[f32]) -> v128 {
        let s = &s[..4];
        // SAFETY: `s` holds 4 samples.
        unsafe { v128_load(s.as_ptr().cast()) }
    }

    /// The inverse irreversible colour transform, each product added with one rounding.
    #[inline(always)]
    fn ict([y, cb, cr]: [v128; 3]) -> [v128; 3] {
        let m = |v: v128, k: f32, a: v128| super::dwt::fused::madd(v, f32x4_splat(k), a);
        [
            m(cr, 1.402, y),
            m(cr, -0.71414, m(cb, -0.34413, y)),
            m(cb, 1.772, y),
        ]
    }

    /// 4 pixel pairs a step from `f32` halves of three components into pixels of three
    /// 16-bit samples, the high byte first when `big`; returns the pairs done.
    pub(super) unsafe fn pairs48_f32(
        out: &mut [u8],
        lo: [&[f32]; 3],
        hi: [&[f32]; 3],
        k: [[f32; 3]; 3],
        mct: bool,
        big: bool,
        n: usize,
    ) -> usize {
        let k = k.map(|k| k.map(|x| f32x4_splat(256.0 * x)));
        let half = |src: &[&[f32]; 3], i: usize| {
            let v = src.map(|s| floats(&s[i..]));
            if mct { ict(v) } else { v }
        };
        let mut i = 0;
        while i + 4 <= n {
            let (l, h) = (half(&lo, i), half(&hi, i));
            let w: [v128; 3] = std::array::from_fn(|j| {
                let (a, b) = turns(placed(l[j], k[j]), placed(h[j], k[j]));
                ordered(u16x8_narrow_i32x4(a, b), big)
            });
            let o = &mut out[12 * i..12 * i + 48];
            // SAFETY: `o` holds 48 bytes.
            unsafe { put48(o.as_mut_ptr(), w) };
            i += 4;
        }
        i
    }

    /// 4 sample pairs a step from `f32` halves into 16-bit words; returns the pairs done.
    pub(super) unsafe fn pairs16_f32(
        out: &mut [u16],
        lo: &[f32],
        hi: &[f32],
        k: [f32; 3],
        n: usize,
    ) -> usize {
        let k = k.map(|x| f32x4_splat(256.0 * x));
        let mut i = 0;
        while i + 4 <= n {
            let (a, b) = turns(placed(floats(&lo[i..]), k), placed(floats(&hi[i..]), k));
            let o = &mut out[2 * i..2 * i + 8];
            // SAFETY: `o` holds 8 words.
            unsafe { v128_store(o.as_mut_ptr().cast(), u16x8_narrow_i32x4(a, b)) };
            i += 4;
        }
        i
    }

    /// 8 pixel pairs a step from `f32` halves; returns the pairs done.
    pub(super) unsafe fn pairs_f32(
        out: &mut [u8],
        lo: &[&[f32]],
        hi: &[&[f32]],
        k: [[f32; 3]; 3],
        mct: bool,
        n: usize,
    ) -> usize {
        let c = lo.len();
        if c != 1 && c != 3 {
            return 0;
        }
        let k = k.map(|k| k.map(|x| f32x4_splat(256.0 * x)));
        let half = |src: &[&[f32]], i: usize| {
            let v: [v128; 3] = std::array::from_fn(|j| floats(&src[j.min(c - 1)][i..]));
            if mct { ict(v) } else { v }
        };
        // The words of four pixel pairs of each component.
        let words = |i: usize| -> [v128; 3] {
            let (l, h) = (half(lo, i), half(hi, i));
            std::array::from_fn(|j| {
                let (a, b) = turns(placed(l[j], k[j]), placed(h[j], k[j]));
                i16x8_narrow_i32x4(a, b)
            })
        };
        let mut i = 0;
        while i + 8 <= n {
            let (a, b) = (words(i), words(i + 4));
            let px: [v128; 3] = std::array::from_fn(|j| u8x16_narrow_i16x8(a[j], b[j]));
            let o = &mut out[2 * i * c..][..16 * c];
            // SAFETY: `o` holds 16 bytes for one component and 48 for three.
            unsafe {
                match c {
                    1 => v128_store(o.as_mut_ptr().cast(), px[0]),
                    _ => put3(o.as_mut_ptr(), px),
                }
            }
            i += 8;
        }
        i
    }
}

/// Interleaves the planes of `image` into `out` as [`Dst::Bytes`] would.
pub(super) fn interleave(image: &Image, two: bool, big: bool, out: &mut Vec<u8>) {
    let comps = &image.components;
    let n = comps.len();
    let b = 1 + two as usize;
    out.clear();
    out.resize(comps.first().map_or(0, |c| c.data.len()) * n * b, 0);
    // One pass over the pixels for the common shapes; a pass per component otherwise.
    match (comps.as_slice(), two) {
        ([c], false) => {
            for (o, &v) in out.iter_mut().zip(&c.data) {
                *o = v as u8;
            }
        }
        ([x, y, z], false) if x.data.len() == y.data.len() && x.data.len() == z.data.len() => {
            let rest = y.data.iter().zip(&z.data);
            for ((px, &r), (&g, &b)) in out.as_chunks_mut::<3>().0.iter_mut().zip(&x.data).zip(rest)
            {
                *px = [r as u8, g as u8, b as u8];
            }
        }
        _ => {
            for (j, c) in comps.iter().enumerate() {
                for (px, &v) in out.chunks_exact_mut(n * b).zip(&c.data) {
                    store(px, j, v, two, big);
                }
            }
        }
    }
}

/// Stores sample `v` of component `j` in the interleaved pixel `px`.
#[inline(always)]
pub(super) fn store(px: &mut [u8], j: usize, v: i32, two: bool, big: bool) {
    let v = v as u16;
    match (two, big) {
        (false, _) => px[j] = v as u8,
        (true, true) => px[2 * j..2 * j + 2].copy_from_slice(&v.to_be_bytes()),
        (true, false) => px[2 * j..2 * j + 2].copy_from_slice(&v.to_le_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> impl Iterator<Item = u32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
        (0..n).map(move |_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        })
    }

    /// The staged path: colour transform over whole lines, then `put_row` per component.
    fn staged<T: Coef>(
        lines: &[Vec<T>],
        l: dwt::Level,
        sx: usize,
        f: &[Fuse],
        mct: bool,
        n: usize,
    ) -> Vec<u8> {
        let mut t = lines.to_vec();
        if mct {
            let [a, b, c] = &mut t[..] else {
                unreachable!()
            };
            T::mct(a, b, c);
        }
        let mut out = vec![0u8; n * t.len()];
        for (j, line) in t.iter().enumerate() {
            let mut d = vec![0u8; n];
            put_row(&mut d, line, l, sx, |v| T::out(v, &f[j]) as u8);
            for (p, v) in out.chunks_exact_mut(t.len()).zip(d) {
                p[j] = v;
            }
        }
        out
    }

    fn check<T: Coef + std::fmt::Debug>(sample: impl Fn(u32) -> T, f: Fuse) {
        for seed in 0..400u32 {
            let w = 1 + seed as usize % 151;
            let px = (seed / 7 % 2) as usize;
            let nl = (w + 1 - px) / 2;
            let l = dwt::Level {
                w,
                h: 1,
                nl,
                nlv: 1,
                px,
                py: 0,
                xs: true,
                ys: true,
            };
            let sx = seed as usize / 3 % 3 % w;
            let n = w - sx;
            for (c, mct) in [(1, false), (3, false), (3, true)] {
                let lines: Vec<Vec<T>> = (0..c)
                    .map(|j| noise(w, seed * 3 + j as u32).map(&sample).collect())
                    .collect();
                let fs = vec![f; c];
                let want = staged(&lines, l, sx, &fs, mct, n);
                let mut got = vec![0u8; n * c];
                let refs: Vec<&[T]> = lines.iter().map(|v| &v[..]).collect();
                wide(|| pack8(&mut got, &refs, l, sx, &fs, mct));
                assert_eq!(
                    got, want,
                    "seed {seed} w {w} px {px} sx {sx} c {c} mct {mct}"
                );
            }
        }
    }

    /// Every 251st float, and each one a step either side of a half up to 2^24.
    #[test]
    fn dropping_the_fraction_rounds_half_away() {
        let same = |x: f32| assert_eq!(half_away(x).to_bits(), x.round().to_bits(), "{x:e}");
        (0..=u32::MAX)
            .step_by(251)
            .map(f32::from_bits)
            .filter(|x| !x.is_nan())
            .for_each(same);
        for k in 0..1u32 << 24 {
            let h = k as f32 + 0.5;
            for x in [h.next_down(), h, h.next_up()] {
                same(x);
                same(-x);
            }
        }
    }

    #[test]
    fn packed_rows_match_staged() {
        let edges = [
            f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
            0.5,
            -0.5,
            127.5,
            -128.5,
            0.49999997,
        ];
        check(|x| x as i16 >> (x % 9), Fuse::new(128.0, 0, 255));
        check(|x| x as i16 >> 6, Fuse::new(16.0, 16, 235));
        check(|x| x as i16 >> 4, Fuse::new(40000.0, 0, 255));
        check(|x| Fix(x as i16 >> (x % 7)), Fuse::new(128.0, 0, 255));
        check(|x| Fix(x as i16), Fuse::new(16.0, 16, 235));
        check(|x| x as i32 >> (x % 31), Fuse::new(128.0, 0, 255));
        check(|x| x as i32, Fuse::new(-2_000_000_000.0, 3, 250));
        check(|x| (x as i32 >> 20) as f32 / 37.0, Fuse::new(128.0, 0, 255));
        check(|x| (x as i32 >> 22) as f32 * 0.5, Fuse::new(128.0, 0, 255));
        check(|x| (x as i32 >> 23) as f32 + 0.5, Fuse::new(100.0, 10, 200));
        check(
            |x| match x % 5 {
                0 => edges[x as usize / 5 % 8],
                _ => (x as i32 >> 22) as f32 * 0.25,
            },
            Fuse::new(128.0, 0, 255),
        );
    }

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    ))]
    #[test]
    fn scaled_and_lowered_runs_match_single_samples() {
        if !vectors() {
            return;
        }
        for n in [0, 15, 16, 31, 32, 50, 64, 100] {
            for zero in [false, true] {
                let words = noise(n, n as u32).map(|x| (x >> 20) as i16 - 2048);
                let src: Vec<i16> = words.map(|v| v * !zero as i16).collect();
                for (sh, m) in [(0, 16384), (3, 12345), (5, -20000)] {
                    let mut dst = vec![0; n];
                    // SAFETY: `vectors` is true.
                    let (done, any) = wide(|| unsafe { pack::scale_fix(&src, &mut dst, sh, m) });
                    assert!(done <= n && n - done < 16, "n {n} done {done}");
                    let want: Vec<i16> =
                        src.iter().map(|&s| mulhrs(s.wrapping_shl(sh), m)).collect();
                    assert_eq!(dst[..done], want[..done], "n {n} sh {sh}");
                    assert_eq!(any == 0, src[..done].iter().all(|&s| s == 0), "n {n}");
                }
                let src: Vec<f32> = src.iter().map(|&s| s as f32 * 0.25).collect();
                for gain in [1.0, 2.0, 3.7] {
                    let mut dst = vec![0; n];
                    // SAFETY: `vectors` is true.
                    let (done, any) = wide(|| unsafe { pack::lower_fix(&src, &mut dst, gain) });
                    assert!(done <= n && n - done < 16, "n {n} done {done}");
                    let want: Vec<i16> = src
                        .iter()
                        .map(|&s| (s * gain).round_ties_even() as i16)
                        .collect();
                    assert_eq!(dst[..done], want[..done], "n {n} gain {gain}");
                    assert_eq!(any == 0, want[..done].iter().all(|&s| s == 0), "n {n}");
                }
            }
        }
    }

    #[test]
    fn word_rows_match_staged() {
        words(|x| (x >> 19) as i16 - 4096);
        words(|x| (x >> 18) as i32 - 8192);
        words(|x| (x as i32 >> 18) as f32 * 0.37);
    }

    fn words<T: Coef + std::fmt::Debug>(sample: impl Fn(u32) -> T) {
        let f = Fuse::new(2048.0, 0, 4095);
        for seed in 0..400u32 {
            let w = 1 + seed as usize % 151;
            let px = (seed / 7 % 2) as usize;
            let l = dwt::Level {
                w,
                h: 1,
                nl: (w + 1 - px) / 2,
                nlv: 1,
                px,
                py: 0,
                xs: true,
                ys: true,
            };
            let sx = seed as usize / 3 % 3 % w;
            let line: Vec<T> = noise(w, seed).map(&sample).collect();
            let mut want = vec![0u16; w - sx];
            put_row(&mut want, &line, l, sx, |v| T::out(v, &f) as u16);
            let mut got = vec![0u16; w - sx];
            wide(|| put16(&mut got, &line, l, sx, &f));
            assert_eq!(got, want, "seed {seed} w {w} px {px} sx {sx}");
        }
    }

    #[test]
    fn deep_colour_rows_match_staged() {
        let f = Fuse::new(2048.0, 0, 4095);
        let sample = |x: u32| (x as i32 >> 18) as f32 * 0.37;
        for seed in 0..400u32 {
            let w = 1 + seed as usize % 131;
            let px = (seed / 7 % 2) as usize;
            let l = dwt::Level {
                w,
                h: 1,
                nl: (w + 1 - px) / 2,
                nlv: 1,
                px,
                py: 0,
                xs: true,
                ys: true,
            };
            let sx = seed as usize / 3 % 3 % w;
            let n = w - sx;
            for (mct, big) in [(false, false), (true, true), (true, false)] {
                let lines: Vec<Vec<f32>> = (0..3)
                    .map(|j| noise(w, seed * 3 + j).map(sample).collect())
                    .collect();
                let mut t = lines.clone();
                if mct {
                    let [a, b, c] = &mut t[..] else {
                        unreachable!()
                    };
                    f32::mct(a, b, c);
                }
                let rows: Vec<Vec<u16>> = t
                    .iter()
                    .map(|line| {
                        let mut d = vec![0u16; n];
                        put16(&mut d, line, l, sx, &f);
                        d
                    })
                    .collect();
                let mut want = vec![0u8; 6 * n];
                weave16(&mut want, &rows, big);
                let mut got = vec![0u8; 6 * n];
                let refs = [&lines[0][..], &lines[1][..], &lines[2][..]];
                let did = wide(|| pack48(&mut got, refs, l, sx, &[f; 3], mct, big));
                // An x86 processor without AVX2 has no kernel of floats.
                let none = cfg!(target_arch = "x86_64")
                    && crate::decode::simd::isa() == crate::decode::simd::Isa::Base;
                assert!(did || none || n < 2 * WHOLE + 2, "seed {seed} w {w}");
                if did {
                    assert_eq!(got, want, "seed {seed} w {w} px {px} sx {sx} mct {mct}");
                }
            }
        }
    }

    #[test]
    fn woven_pixels_hold_each_sample_in_its_place() {
        for (n, big) in [
            (0, false),
            (1, true),
            (7, false),
            (8, true),
            (37, false),
            (64, true),
        ] {
            let rows: Vec<Vec<u16>> = (0..3)
                .map(|j| noise(n, 7 + j).map(|x| (x >> 9) as u16).collect())
                .collect();
            let mut out = vec![0xAA; 6 * n + 5];
            weave16(&mut out, &rows, big);
            for (i, px) in out.as_chunks::<6>().0.iter().enumerate() {
                for (j, &v) in px.as_chunks::<2>().0.iter().enumerate() {
                    let got = match big {
                        true => u16::from_be_bytes(v),
                        false => u16::from_le_bytes(v),
                    };
                    assert_eq!(got, rows[j][i], "{n} pixels, pixel {i}, sample {j}");
                }
            }
            assert_eq!(out[6 * n..], [0xAA; 5]);
        }
    }
}
