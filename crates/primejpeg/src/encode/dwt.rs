//! The forward wavelet transforms (T.800 F.4): 5/3 and 9/7 lifting over a whole plane, and as a
//! stream that takes a component's rows as they come and hands band rows on.

use crate::decode::dwt::{ALPHA, BETA, Cells, DELTA, GAMMA, Int, K, Lifting, Rows, lift, rows3};
use crate::decode::geom::{self, Rect};
use crate::decode::simd::wide;
use rayon::prelude::*;

#[inline]
pub(crate) fn mirror(j: isize, n: isize) -> usize {
    let mut j = j;
    loop {
        if j < 0 {
            j = -j;
        } else if j >= n {
            j = 2 * (n - 1) - j;
        } else {
            return j as usize;
        }
    }
}

pub(crate) fn analyze_53<T: Int>(buf: &mut [T], i0: u32) {
    let n = buf.len() as isize;
    if n == 1 {
        if i0 % 2 == 1 {
            buf[0] = T::of(buf[0].into() * 2);
        }
        return;
    }
    if n == 0 {
        return;
    }
    let at = |buf: &[T], k: isize| -> i64 { buf[mirror(k, n)].into() };
    let even = (i0 % 2) as isize;
    let mut k = 1 - even;
    while k < n {
        buf[k as usize] = T::of(at(buf, k) - ((at(buf, k - 1) + at(buf, k + 1)) >> 1));
        k += 2;
    }
    let mut k = even;
    while k < n {
        buf[k as usize] = T::of(at(buf, k) + ((at(buf, k - 1) + at(buf, k + 1) + 2) >> 2));
        k += 2;
    }
}

pub(crate) fn analyze_97(buf: &mut [f64], i0: u32) {
    let n = buf.len() as isize;
    if n == 1 {
        if i0 % 2 == 1 {
            buf[0] *= 2.0;
        }
        return;
    }
    if n == 0 {
        return;
    }
    let even = (i0 % 2) as isize;
    let odd = 1 - even;
    for (start, coeff) in [(odd, ALPHA), (even, BETA), (odd, GAMMA), (even, DELTA)] {
        let mut k = start;
        while k < n {
            buf[k as usize] += coeff * (buf[mirror(k - 1, n)] + buf[mirror(k + 1, n)]);
            k += 2;
        }
    }
    let mut k = even;
    while k < n {
        buf[k as usize] /= K;
        k += 2;
    }
    let mut k = odd;
    while k < n {
        buf[k as usize] *= K;
        k += 2;
    }
}

pub(crate) fn analyze_int<T: Int>(l: &Lifting, buf: &mut [T], i0: u32) {
    match buf.len() {
        0 => return,
        1 => {
            if i0 % 2 == 1 {
                buf[0] = T::of(buf[0].into() * 2);
            }
            return;
        }
        _ => {}
    }
    let mut v: Vec<i64> = buf.iter().map(|&x| x.into()).collect();
    for s in l.steps.iter().rev() {
        let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
        while p < v.len() as i64 {
            let u = l.int_update(s, &v, p);
            v[p as usize] = v[p as usize].wrapping_add(u);
            p += 2;
        }
    }
    for (b, x) in buf.iter_mut().zip(v) {
        *b = T::of(x);
    }
}

pub(crate) fn analyze_float(l: &Lifting, buf: &mut [f64], i0: u32) {
    match buf.len() {
        0 => return,
        1 => {
            if i0 % 2 == 1 {
                buf[0] *= 2.0;
            }
            return;
        }
        _ => {}
    }
    for s in l.steps.iter().rev() {
        let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
        while p < buf.len() as i64 {
            buf[p as usize] += l.float_update(s, buf, p);
            p += 2;
        }
    }
    let even = (i0 % 2) as usize;
    for (p, x) in buf.iter_mut().enumerate() {
        if p % 2 == even {
            *x /= l.k;
        } else {
            *x /= l.high;
        }
    }
}

/// One-dimensional analysis of a line cut into cells of `dc` samples that share their corner
/// samples (T.801 I.3.2.6): the inverse of [`Lifting::sso_synth_int`].
pub(crate) fn analyze_sso_int<T: Int>(l: &Lifting, buf: &mut [T], i0: u32, dc: u32) {
    if buf.len() < 2 {
        return analyze_int(l, buf, i0);
    }
    let mut v: Vec<i64> = buf.iter().map(|&x| x.into()).collect();
    let cells = Cells::new(i0, buf.len(), dc);
    for s in l.steps.iter().rev() {
        let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
        while p < v.len() as i64 {
            if let Some(at) = cells.of(p) {
                let u = l.int_update_at(s, &v, p, at);
                v[p as usize] = v[p as usize].wrapping_add(u);
            }
            p += 2;
        }
    }
    for (b, x) in buf.iter_mut().zip(v) {
        *b = T::of(x);
    }
}

/// [`analyze_sso_int`] in floating point: the inverse of [`Lifting::sso_synth_float`].
pub(crate) fn analyze_sso_float(l: &Lifting, buf: &mut [f64], i0: u32, dc: u32) {
    if buf.len() < 2 {
        return analyze_float(l, buf, i0);
    }
    let cells = Cells::new(i0, buf.len(), dc);
    let corners = l.corner_scales(true);
    for (s, &corner) in l.steps.iter().zip(&corners).rev() {
        let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
        while p < buf.len() as i64 {
            match cells.of(p) {
                Some(at) => buf[p as usize] += l.float_update_at(s, buf, p, at),
                None if !l.reversible => buf[p as usize] *= corner,
                None => {}
            }
            p += 2;
        }
    }
    if !l.reversible {
        let even = (i0 % 2) as usize;
        for (p, x) in buf.iter_mut().enumerate() {
            *x /= if p % 2 == even { l.k } else { l.high };
        }
    }
}

/// Splits `data` over `rect` with split code `split` into its parts, low part first.
pub(crate) fn forward_split<T: Copy + Default>(
    data: &[T],
    rect: Rect,
    split: u8,
    line: impl Fn(&mut [T], u32),
) -> Vec<Vec<T>> {
    forward_split_two(data, rect, split, &line, &line)
}

/// [`forward_split`] with one line analysis for the rows and another for the columns.
pub(crate) fn forward_split_two<T: Copy + Default>(
    data: &[T],
    rect: Rect,
    split: u8,
    rows: impl Fn(&mut [T], u32),
    cols: impl Fn(&mut [T], u32),
) -> Vec<Vec<T>> {
    let w = rect.width() as usize;
    let h = rect.height() as usize;
    let mut work = data.to_vec();
    if w > 0 && h > 0 {
        if matches!(split, 1 | 3) {
            let mut col = Vec::with_capacity(h);
            for x in 0..w {
                col.clear();
                col.extend((0..h).map(|y| work[y * w + x]));
                cols(&mut col, rect.y0);
                for (y, v) in col.iter().enumerate() {
                    work[y * w + x] = *v;
                }
            }
        }
        if matches!(split, 1 | 2) {
            for row in work.chunks_mut(w) {
                rows(row, rect.x0);
            }
        }
    }
    let parts = match split {
        1 => 4,
        2 | 3 => 2,
        _ => 1,
    };
    let rects: Vec<Rect> = (0..parts)
        .map(|j| geom::split_rect(rect, split, j))
        .collect();
    let mut out: Vec<Vec<T>> = rects
        .iter()
        .map(|r| Vec::with_capacity(r.width() as usize * r.height() as usize))
        .collect();
    for v in rect.y0..rect.y1 {
        for u in rect.x0..rect.x1 {
            let j = match split {
                1 => (u % 2 + 2 * (v % 2)) as usize,
                2 => (u % 2) as usize,
                3 => (v % 2) as usize,
                _ => 0,
            };
            out[j].push(work[(v - rect.y0) as usize * w + (u - rect.x0) as usize]);
        }
    }
    out
}

fn grow(buf: &mut [u8], i0: u32, even: usize, odd: usize) {
    let src = buf.to_vec();
    let n = src.len();
    for (k, v) in buf.iter_mut().enumerate() {
        let r = if (i0 as usize + k).is_multiple_of(2) {
            even
        } else {
            odd
        };
        *v = u8::from(src[k.saturating_sub(r)..(k + r + 1).min(n)].contains(&1));
    }
}

pub(crate) fn mask_53(buf: &mut [u8], i0: u32) {
    grow(buf, i0, 1, 2);
}

pub(crate) fn mask_97(buf: &mut [u8], i0: u32) {
    grow(buf, i0, 3, 4);
}

pub(crate) struct Split<T> {
    pub ll: Vec<T>,
    pub hl: Vec<T>,
    pub lh: Vec<T>,
    pub hh: Vec<T>,
}

fn bands_of<T: Copy + Default>(bands: [Rect; 4]) -> [Vec<T>; 4] {
    bands.map(|r| vec![T::default(); r.width() as usize * r.height() as usize])
}

pub(crate) fn forward_lines<T: Copy + Default>(
    data: &[T],
    res: Rect,
    line: fn(&mut [T], u32),
) -> Split<T> {
    let mut parts = forward_split(data, res, 1, line).into_iter();
    let mut next = || parts.next().expect("four parts");
    Split {
        ll: next(),
        hl: next(),
        lh: next(),
        hh: next(),
    }
}

const LIFTS: [f32; 4] = [ALPHA as f32, BETA as f32, GAMMA as f32, DELTA as f32];

/// Sample type of a transform; lifting runs on `Work` values.
pub(crate) trait Lift: Copy + Default + Send + Sync {
    type Work: Copy + Default + Send + Sync;
    const STEPS: usize;
    fn widen(self) -> Self::Work;
    fn narrow(w: Self::Work) -> Self;
    fn line(buf: &mut [Self::Work], i0: u32);
    fn lifting(k: &Lifting, buf: &mut [Self::Work], i0: u32);
    /// Analysis of a line of single sample overlap cells of `dc` samples.
    fn sso(k: &Lifting, buf: &mut [Self::Work], i0: u32, dc: u32);
    fn vstep(step: usize, x: &mut [Self::Work], a: &[Self::Work], b: &[Self::Work]);
    fn vscale(row: &mut [Self::Work], high: bool);
    fn hlift(lo: &mut [Self::Work], hi: &mut [Self::Work], p: usize);
    /// [`hrow`] on a faster path when there is one; false when the caller should take the
    /// plain one.
    fn fused(_: &[Self], _: usize, _: bool, _: &mut Vec<Self>, _: &mut Vec<Self>) -> bool {
        false
    }
}

impl Lift for i32 {
    type Work = i32;
    const STEPS: usize = 2;

    #[inline(always)]
    fn widen(self) -> i32 {
        self
    }

    #[inline(always)]
    fn narrow(w: i32) -> i32 {
        w
    }

    fn line(buf: &mut [i32], i0: u32) {
        analyze_53(buf, i0);
    }

    fn lifting(k: &Lifting, buf: &mut [i32], i0: u32) {
        analyze_int(k, buf, i0);
    }

    fn sso(k: &Lifting, buf: &mut [i32], i0: u32, dc: u32) {
        analyze_sso_int(k, buf, i0, dc);
    }

    fn fused(row: &[i32], px: usize, _: bool, lo: &mut Vec<i32>, hi: &mut Vec<i32>) -> bool {
        hrow_i32(row, px, lo, hi)
    }

    #[inline(always)]
    fn vstep(step: usize, x: &mut [i32], a: &[i32], b: &[i32]) {
        #[cfg(target_arch = "x86_64")]
        match crate::decode::simd::isa() {
            // SAFETY: AVX-512F was detected.
            crate::decode::simd::Isa::Avx512 => return unsafe { vstep_avx512_i32(step, x, a, b) },
            // SAFETY: AVX2 was detected.
            crate::decode::simd::Isa::Avx2 => return unsafe { vstep_avx2_i32(step, x, a, b) },
            crate::decode::simd::Isa::Base => {}
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every aarch64 target.
        return unsafe { vstep_neon_i32(step, x, a, b) };
        #[allow(unreachable_code)]
        if step == 0 {
            rows3(x, a, b, |x, a, b| x.wrapping_sub(a.wrapping_add(b) >> 1));
        } else {
            rows3(x, a, b, |x, a, b| {
                x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2)
            });
        }
    }

    #[inline(always)]
    fn vscale(_: &mut [i32], _: bool) {}

    #[inline(always)]
    fn hlift(lo: &mut [i32], hi: &mut [i32], p: usize) {
        lift(hi, lo, 1 - p, |x, a, b| {
            x.wrapping_sub(a.wrapping_add(b) >> 1)
        });
        lift(lo, hi, p, |x, a, b| {
            x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2)
        });
    }
}

/// Reversible lifting of components of 30 bits and more, whose coefficients outgrow 32.
impl Lift for i64 {
    type Work = i64;
    const STEPS: usize = 2;

    #[inline(always)]
    fn widen(self) -> i64 {
        self
    }

    #[inline(always)]
    fn narrow(w: i64) -> i64 {
        w
    }

    fn line(buf: &mut [i64], i0: u32) {
        analyze_53(buf, i0);
    }

    fn lifting(k: &Lifting, buf: &mut [i64], i0: u32) {
        analyze_int(k, buf, i0);
    }

    fn sso(k: &Lifting, buf: &mut [i64], i0: u32, dc: u32) {
        analyze_sso_int(k, buf, i0, dc);
    }

    #[inline(always)]
    fn vstep(step: usize, x: &mut [i64], a: &[i64], b: &[i64]) {
        if step == 0 {
            rows3(x, a, b, |x, a, b| x.wrapping_sub(a.wrapping_add(b) >> 1));
        } else {
            rows3(x, a, b, |x, a, b| {
                x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2)
            });
        }
    }

    #[inline(always)]
    fn vscale(_: &mut [i64], _: bool) {}

    #[inline(always)]
    fn hlift(lo: &mut [i64], hi: &mut [i64], p: usize) {
        lift(hi, lo, 1 - p, |x, a, b| {
            x.wrapping_sub(a.wrapping_add(b) >> 1)
        });
        lift(lo, hi, p, |x, a, b| {
            x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2)
        });
    }
}

/// Reversible 5/3 lifting on 16-bit lanes. Only exact while every intermediate sum fits, which
/// [`short_levels`] decides from the input range.
impl Lift for i16 {
    type Work = i16;
    const STEPS: usize = 2;

    #[inline(always)]
    fn widen(self) -> i16 {
        self
    }

    #[inline(always)]
    fn narrow(w: i16) -> i16 {
        w
    }

    fn line(buf: &mut [i16], i0: u32) {
        let mut wide: Vec<i32> = buf.iter().map(|&v| v.into()).collect();
        analyze_53(&mut wide, i0);
        buf.iter_mut().zip(wide).for_each(|(b, v)| *b = v as i16);
    }

    fn lifting(k: &Lifting, buf: &mut [i16], i0: u32) {
        let mut wide: Vec<i32> = buf.iter().map(|&v| v.into()).collect();
        analyze_int(k, &mut wide, i0);
        buf.iter_mut().zip(wide).for_each(|(b, v)| *b = v as i16);
    }

    fn sso(k: &Lifting, buf: &mut [i16], i0: u32, dc: u32) {
        let mut wide: Vec<i32> = buf.iter().map(|&v| v.into()).collect();
        analyze_sso_int(k, &mut wide, i0, dc);
        buf.iter_mut().zip(wide).for_each(|(b, v)| *b = v as i16);
    }

    fn fused(row: &[i16], px: usize, _: bool, lo: &mut Vec<i16>, hi: &mut Vec<i16>) -> bool {
        hrow_i16(row, px, lo, hi)
    }

    #[inline(always)]
    fn vstep(step: usize, x: &mut [i16], a: &[i16], b: &[i16]) {
        #[cfg(target_arch = "x86_64")]
        match crate::decode::simd::isa() {
            crate::decode::simd::Isa::Avx512 if std::is_x86_feature_detected!("avx512bw") => {
                // SAFETY: AVX-512BW was detected.
                return unsafe { vstep_avx512_i16(step, x, a, b) };
            }
            crate::decode::simd::Isa::Base => {}
            _ => {
                // SAFETY: AVX2 is present above Base.
                return unsafe { vstep_avx2_i16(step, x, a, b) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every aarch64 target.
        return unsafe { vstep_neon_i16(step, x, a, b) };
        #[allow(unreachable_code)]
        if step == 0 {
            rows3(x, a, b, |x, a, b| x.wrapping_sub(a.wrapping_add(b) >> 1));
        } else {
            rows3(x, a, b, |x, a, b| {
                x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2)
            });
        }
    }

    #[inline(always)]
    fn vscale(_: &mut [i16], _: bool) {}

    #[inline(always)]
    fn hlift(lo: &mut [i16], hi: &mut [i16], p: usize) {
        lift(hi, lo, 1 - p, |x, a, b| {
            x.wrapping_sub(a.wrapping_add(b) >> 1)
        });
        lift(lo, hi, p, |x, a, b| {
            x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2)
        });
    }
}

/// How many leading 5/3 levels can lift on 16-bit lanes when the samples entering the first one
/// stay within `±bound`.
///
/// The widest intermediate of a level is the update sum of the horizontal pass, at most
/// `8 * bound + 8`; the LL band entering the next level stays within `9 * bound / 4 + 4`.
pub(crate) fn short_levels(mut bound: u64, levels: usize) -> usize {
    let mut n = 0;
    while n < levels && 8 * bound + 8 <= i16::MAX as u64 {
        bound = 9 * bound / 4 + 4;
        n += 1;
    }
    n
}

impl Lift for f32 {
    type Work = f32;
    const STEPS: usize = 4;

    #[inline(always)]
    fn widen(self) -> f32 {
        self
    }

    #[inline(always)]
    fn narrow(w: f32) -> f32 {
        w
    }

    fn line(buf: &mut [f32], i0: u32) {
        let mut wide: Vec<f64> = buf.iter().map(|&v| v as f64).collect();
        analyze_97(&mut wide, i0);
        buf.iter_mut().zip(wide).for_each(|(b, v)| *b = v as f32);
    }

    fn lifting(k: &Lifting, buf: &mut [f32], i0: u32) {
        let mut wide: Vec<f64> = buf.iter().map(|&v| v as f64).collect();
        analyze_float(k, &mut wide, i0);
        buf.iter_mut().zip(wide).for_each(|(b, v)| *b = v as f32);
    }

    fn sso(k: &Lifting, buf: &mut [f32], i0: u32, dc: u32) {
        let mut wide: Vec<f64> = buf.iter().map(|&v| v as f64).collect();
        analyze_sso_float(k, &mut wide, i0, dc);
        buf.iter_mut().zip(wide).for_each(|(b, v)| *b = v as f32);
    }

    #[inline(always)]
    fn vstep(step: usize, x: &mut [f32], a: &[f32], b: &[f32]) {
        let c = LIFTS[step];
        #[cfg(target_arch = "x86_64")]
        match crate::decode::simd::isa() {
            // SAFETY: AVX-512F was detected.
            crate::decode::simd::Isa::Avx512 => return unsafe { vstep_avx512(c, x, a, b) },
            // SAFETY: AVX2 was detected.
            crate::decode::simd::Isa::Avx2 => return unsafe { vstep_avx2(c, x, a, b) },
            crate::decode::simd::Isa::Base => {}
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every aarch64 target.
        return unsafe { vstep_neon(c, x, a, b) };
        #[allow(unreachable_code)]
        rows3(x, a, b, |x, a, b| x + c * (a + b));
    }

    fn fused(row: &[f32], px: usize, high: bool, lo: &mut Vec<f32>, hi: &mut Vec<f32>) -> bool {
        hrow_f32(row, px, high, lo, hi)
    }

    #[inline(always)]
    fn vscale(row: &mut [f32], high: bool) {
        let k = if high { K as f32 } else { 1.0 / K as f32 };
        row.iter_mut().for_each(|x| *x *= k);
    }

    #[inline(always)]
    fn hlift(lo: &mut [f32], hi: &mut [f32], p: usize) {
        for (step, &c) in LIFTS.iter().enumerate() {
            if step % 2 == 0 {
                lift(hi, lo, 1 - p, |x, a, b| x + c * (a + b));
            } else {
                lift(lo, hi, p, |x, a, b| x + c * (a + b));
            }
        }
        let k = K as f32;
        lo.iter_mut().for_each(|x| *x *= 1.0 / k);
        hi.iter_mut().for_each(|x| *x *= k);
    }
}

fn halves(a0: u32, a1: u32) -> [(u32, u32); 2] {
    [(a0.div_ceil(2), a1.div_ceil(2)), (a0 / 2, a1 / 2)]
}

#[inline(always)]
fn vertical<T: Lift>(buf: &mut [T::Work], w: usize, (b0, h, py): (usize, usize, usize)) {
    let n = buf.len() / w;
    for step in 0..T::STEPS {
        let first = (b0 + py + step + 1) % 2;
        for j in (first..n).step_by(2) {
            let r = b0 + j;
            let up = if r == 0 { 1 } else { r - 1 };
            let down = if r + 1 == h { r - 1 } else { r + 1 };
            if up < b0 || down >= b0 + n {
                continue;
            }
            let (head, tail) = buf.split_at_mut(j * w);
            let (x, tail) = tail.split_at_mut(w);
            let row = |k: usize| -> &[T::Work] {
                if k < r {
                    &head[(k - b0) * w..][..w]
                } else {
                    &tail[(k - r - 1) * w..][..w]
                }
            };
            T::vstep(step, x, row(up), row(down));
        }
    }
}

type Scratch<W> = (Vec<W>, Vec<W>, Vec<W>);

struct Shape {
    w: usize,
    h: usize,
    px: usize,
    py: usize,
}

/// Rows `r0..r1` of a level from its rows `b0..` in `data`; `put(band, row, values)` gets the
/// LL, HL, LH and HH outputs.
#[inline(always)]
fn stripe<T: Lift>(
    data: &[T],
    s: &Shape,
    b0: usize,
    (r0, r1): (usize, usize),
    (buf, lo, hi): &mut Scratch<T::Work>,
    mut put: impl FnMut(usize, usize, &[T::Work]),
) {
    let (w, h) = (s.w, s.h);
    let b1 = (r1 + T::STEPS).min(h);
    buf.clear();
    buf.extend(data[..(b1 - b0) * w].iter().map(|&v| v.widen()));
    vertical::<T>(buf, w, (b0, h, s.py));
    for r in r0..r1 {
        let row = &mut buf[(r - b0) * w..][..w];
        let high = (r + s.py) % 2 == 1;
        T::vscale(row, high);
        split(row, s.px, lo, hi);
        T::hlift(lo, hi, s.px);
        let o = 2 * usize::from(high);
        put(o, r / 2, lo);
        put(o + 1, r / 2, hi);
    }
}

#[inline(always)]
fn split<W: Copy>(row: &[W], px: usize, lo: &mut Vec<W>, hi: &mut Vec<W>) {
    lo.clear();
    hi.clear();
    hi.extend_from_slice(&row[..px]);
    let (pairs, tail) = row[px..].as_chunks::<2>();
    lo.extend(pairs.iter().map(|p| p[0]));
    hi.extend(pairs.iter().map(|p| p[1]));
    lo.extend_from_slice(tail);
}

/// Forward horizontal lifting of one row: splits `row` into its low and high samples, scales
/// them as a low or `high` row of the vertical pass, lifts them and scales them again.
pub(crate) fn hrow<T: Lift<Work = T>>(
    row: &[T],
    px: usize,
    high: bool,
    lo: &mut Vec<T>,
    hi: &mut Vec<T>,
) {
    if T::fused(row, px, high, lo, hi) {
        return;
    }
    split(row, px, lo, hi);
    T::vscale(lo, high);
    T::vscale(hi, high);
    T::hlift(lo, hi, px);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const EDGE: usize = 32;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
thread_local! {
    static EDGES: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// [`hrow`] for an even first sample: the interior on AVX-512, both ends on the plain path
/// over a short piece of the row whose own cut lies outside the samples kept.
#[cfg(target_arch = "x86_64")]
fn hrow_f32(row: &[f32], px: usize, high: bool, lo: &mut Vec<f32>, hi: &mut Vec<f32>) -> bool {
    hrow_f32_on(crate::decode::simd::isa(), row, px, high, lo, hi)
}

#[cfg(target_arch = "x86_64")]
fn hrow_f32_on(
    isa: crate::decode::simd::Isa,
    row: &[f32],
    px: usize,
    high: bool,
    lo: &mut Vec<f32>,
    hi: &mut Vec<f32>,
) -> bool {
    if isa == crate::decode::simd::Isa::Base {
        return false;
    }
    let Some(tail) = ends_f32(row, px, high, lo, hi) else {
        return false;
    };
    // SAFETY: `isa` reports the unit each kernel needs; every block read or written lies inside
    // `row`, `lo` and `hi` because blocks run from EDGE to `tail`, at least EDGE short of `nh`.
    unsafe {
        match isa {
            crate::decode::simd::Isa::Avx512 => hrow_avx512(row, high, lo, hi, tail),
            _ => hrow_avx2(row, high, lo, hi, tail),
        }
    }
    true
}

/// [`hrow`] for an even first sample, the interior on NEON.
#[cfg(target_arch = "aarch64")]
fn hrow_f32(row: &[f32], px: usize, high: bool, lo: &mut Vec<f32>, hi: &mut Vec<f32>) -> bool {
    let Some(tail) = ends_f32(row, px, high, lo, hi) else {
        return false;
    };
    // SAFETY: NEON is part of every aarch64 target; blocks run from EDGE to `tail`, at least
    // EDGE short of `nh`, so every read and write lies inside `row`, `lo` and `hi`.
    unsafe { hrow_neon(row, high, lo, hi, tail) };
    true
}

/// Sizes `lo` and `hi` for a row of an even first sample at least `8 EDGE` long and lifts both
/// ends on the plain path; returns where the interior the kernels lift ends.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn ends_f32(
    row: &[f32],
    px: usize,
    high: bool,
    lo: &mut Vec<f32>,
    hi: &mut Vec<f32>,
) -> Option<usize> {
    let w = row.len();
    if px != 0 || w < 8 * EDGE {
        return None;
    }
    let (nl, nh) = (w.div_ceil(2), w / 2);
    if lo.len() != nl || hi.len() != nh {
        lo.clear();
        hi.clear();
        lo.resize(nl, 0.0);
        hi.resize(nh, 0.0);
    }
    let tail = (nh - EDGE) & !15;
    let from = tail - EDGE;
    EDGES.with_borrow_mut(|(l, h)| {
        for (at, end, keep) in [(0, 4 * EDGE, 0..EDGE), (from, w, EDGE..usize::MAX)] {
            split(&row[2 * at..end], 0, l, h);
            f32::vscale(l, high);
            f32::vscale(h, high);
            f32::hlift(l, h, 0);
            let (kl, kh) = (keep.end.min(l.len()), keep.end.min(h.len()));
            lo[at + keep.start..at + kl].copy_from_slice(&l[keep.start..kl]);
            hi[at + keep.start..at + kh].copy_from_slice(&h[keep.start..kh]);
        }
    });
    Some(tail)
}

/// [`hrow_avx512`] four columns at a time.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hrow_neon(row: &[f32], high: bool, lo: &mut [f32], hi: &mut [f32], tail: usize) {
    use std::arch::aarch64::*;
    let kv = vdupq_n_f32(if high { K as f32 } else { 1.0 / K as f32 });
    let c = LIFTS.map(|c| vdupq_n_f32(c));
    let (kl, kh) = (vdupq_n_f32(1.0 / K as f32), vdupq_n_f32(K as f32));
    let load = |k: usize| {
        let p = &row[8 * k..8 * k + 8];
        // SAFETY: `p` holds 8 floats.
        let v = unsafe { vld2q_f32(p.as_ptr()) };
        (vmulq_f32(v.0, kv), vmulq_f32(v.1, kv))
    };
    let next = |a: float32x4_t, b: float32x4_t| vextq_f32::<1>(a, b);
    let prev = |a: float32x4_t, b: float32x4_t| vextq_f32::<3>(a, b);
    let step = |x: float32x4_t, s: usize, a: float32x4_t, b: float32x4_t| {
        vaddq_f32(x, vmulq_f32(c[s], vaddq_f32(a, b)))
    };
    let first = EDGE / 4;
    let last = tail / 4;
    let (l0, h0) = load(first - 2);
    let (l1, h1) = load(first - 1);
    let (l2, h2) = load(first);
    let (l3, h3) = load(first + 1);
    let ha0 = step(h0, 0, l0, next(l0, l1));
    let mut ha1 = step(h1, 0, l1, next(l1, l2));
    let mut ha2 = step(h2, 0, l2, next(l2, l3));
    let lb1 = step(l1, 1, prev(ha0, ha1), ha1);
    let mut lb2 = step(l2, 1, prev(ha1, ha2), ha2);
    let mut hc1 = step(ha1, 2, lb1, next(lb1, lb2));
    let (mut l3, mut h3) = (l3, h3);
    for k in first..last {
        let (l4, h4) = load(k + 2);
        let ha3 = step(h3, 0, l3, next(l3, l4));
        let lb3 = step(l3, 1, prev(ha2, ha3), ha3);
        let hc2 = step(ha2, 2, lb2, next(lb2, lb3));
        let ld2 = step(lb2, 3, prev(hc1, hc2), hc2);
        let (l, h) = (&mut lo[4 * k..4 * k + 4], &mut hi[4 * k..4 * k + 4]);
        // SAFETY: `l` and `h` hold 4 floats each.
        unsafe {
            vst1q_f32(l.as_mut_ptr(), vmulq_f32(ld2, kl));
            vst1q_f32(h.as_mut_ptr(), vmulq_f32(hc2, kh));
        }
        (ha1, ha2, lb2, hc1, l3, h3) = (ha2, ha3, lb3, hc2, l4, h4);
    }
    let _ = ha1;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn hrow_avx512(row: &[f32], high: bool, lo: &mut [f32], hi: &mut [f32], tail: usize) {
    use std::arch::x86_64::*;
    let kv = _mm512_set1_ps(if high { K as f32 } else { 1.0 / K as f32 });
    let c = LIFTS.map(|c| _mm512_set1_ps(c));
    let (kl, kh) = (_mm512_set1_ps(1.0 / K as f32), _mm512_set1_ps(K as f32));
    let even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    let odd = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    let load = |k: usize| {
        let p = &row[32 * k..32 * k + 32];
        // SAFETY: `p` holds 32 floats, read as two unaligned vectors.
        let (a, b) = unsafe {
            (
                _mm512_loadu_ps(p.as_ptr()),
                _mm512_loadu_ps(p[16..].as_ptr()),
            )
        };
        (
            _mm512_mul_ps(_mm512_permutex2var_ps(a, even, b), kv),
            _mm512_mul_ps(_mm512_permutex2var_ps(a, odd, b), kv),
        )
    };
    let next = |a: __m512, b: __m512| {
        _mm512_castsi512_ps(_mm512_alignr_epi32(
            _mm512_castps_si512(b),
            _mm512_castps_si512(a),
            1,
        ))
    };
    let prev = |a: __m512, b: __m512| {
        _mm512_castsi512_ps(_mm512_alignr_epi32(
            _mm512_castps_si512(b),
            _mm512_castps_si512(a),
            15,
        ))
    };
    let step = |x: __m512, s: usize, a: __m512, b: __m512| {
        _mm512_add_ps(x, _mm512_mul_ps(c[s], _mm512_add_ps(a, b)))
    };
    let first = EDGE / 16;
    let last = tail / 16;
    let (l0, h0) = load(first - 2);
    let (l1, h1) = load(first - 1);
    let (l2, h2) = load(first);
    let (l3, h3) = load(first + 1);
    let ha0 = step(h0, 0, l0, next(l0, l1));
    let mut ha1 = step(h1, 0, l1, next(l1, l2));
    let mut ha2 = step(h2, 0, l2, next(l2, l3));
    let lb1 = step(l1, 1, prev(ha0, ha1), ha1);
    let mut lb2 = step(l2, 1, prev(ha1, ha2), ha2);
    let mut hc1 = step(ha1, 2, lb1, next(lb1, lb2));
    let (mut l3, mut h3) = (l3, h3);
    for k in first..last {
        let (l4, h4) = load(k + 2);
        let ha3 = step(h3, 0, l3, next(l3, l4));
        let lb3 = step(l3, 1, prev(ha2, ha3), ha3);
        let hc2 = step(ha2, 2, lb2, next(lb2, lb3));
        let ld2 = step(lb2, 3, prev(hc1, hc2), hc2);
        let (l, h) = (&mut lo[16 * k..16 * k + 16], &mut hi[16 * k..16 * k + 16]);
        // SAFETY: `l` and `h` hold 16 floats each.
        unsafe {
            _mm512_storeu_ps(l.as_mut_ptr(), _mm512_mul_ps(ld2, kl));
            _mm512_storeu_ps(h.as_mut_ptr(), _mm512_mul_ps(hc2, kh));
        }
        (ha1, ha2, lb2, hc1, l3, h3) = (ha2, ha3, lb3, hc2, l4, h4);
    }
    let _ = ha1;
}

/// Even and odd samples of the 16 values at `p`, as two vectors of 8.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn halves_avx2(p: &[i32]) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    // SAFETY: the caller passes at least 16 values and enables AVX2.
    unsafe {
        let a = _mm256_castsi256_ps(_mm256_loadu_si256(p.as_ptr().cast()));
        let b = _mm256_castsi256_ps(_mm256_loadu_si256(p[8..].as_ptr().cast()));
        let even = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88));
        let odd = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xdd));
        (
            _mm256_permute4x64_epi64(even, 0xd8),
            _mm256_permute4x64_epi64(odd, 0xd8),
        )
    }
}

/// Lanes 1..8 of `a` then lane 0 of `b`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn next_avx2(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: the caller enables AVX2.
    unsafe { _mm256_alignr_epi8(_mm256_permute2x128_si256(a, b, 0x21), a, 4) }
}

/// Lane 7 of `a` then lanes 0..7 of `b`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prev_avx2(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: the caller enables AVX2.
    unsafe { _mm256_alignr_epi8(b, _mm256_permute2x128_si256(a, b, 0x21), 12) }
}

/// [`hrow_avx512`] on 8 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hrow_avx2(row: &[f32], high: bool, lo: &mut [f32], hi: &mut [f32], tail: usize) {
    use std::arch::x86_64::*;
    let kv = _mm256_set1_ps(if high { K as f32 } else { 1.0 / K as f32 });
    let c = LIFTS.map(|c| _mm256_set1_ps(c));
    let (kl, kh) = (_mm256_set1_ps(1.0 / K as f32), _mm256_set1_ps(K as f32));
    let bits: &[i32] = {
        // SAFETY: f32 and i32 have the same size and alignment, and every bit pattern is valid.
        unsafe { std::slice::from_raw_parts(row.as_ptr().cast(), row.len()) }
    };
    let load = |k: usize| {
        // SAFETY: `bits[16 * k..]` holds at least 16 values; AVX2 is enabled.
        let (e, o) = unsafe { halves_avx2(&bits[16 * k..16 * k + 16]) };
        (
            _mm256_mul_ps(_mm256_castsi256_ps(e), kv),
            _mm256_mul_ps(_mm256_castsi256_ps(o), kv),
        )
    };
    let cast = |f: unsafe fn(__m256i, __m256i) -> __m256i, a: __m256, b: __m256| {
        // SAFETY: AVX2 is enabled.
        _mm256_castsi256_ps(unsafe { f(_mm256_castps_si256(a), _mm256_castps_si256(b)) })
    };
    let next = |a, b| cast(next_avx2, a, b);
    let prev = |a, b| cast(prev_avx2, a, b);
    let step = |x: __m256, s: usize, a: __m256, b: __m256| {
        _mm256_add_ps(x, _mm256_mul_ps(c[s], _mm256_add_ps(a, b)))
    };
    let first = EDGE / 8;
    let (l0, h0) = load(first - 2);
    let (l1, h1) = load(first - 1);
    let (l2, h2) = load(first);
    let (l3, h3) = load(first + 1);
    let ha0 = step(h0, 0, l0, next(l0, l1));
    let mut ha1 = step(h1, 0, l1, next(l1, l2));
    let mut ha2 = step(h2, 0, l2, next(l2, l3));
    let lb1 = step(l1, 1, prev(ha0, ha1), ha1);
    let mut lb2 = step(l2, 1, prev(ha1, ha2), ha2);
    let mut hc1 = step(ha1, 2, lb1, next(lb1, lb2));
    let (mut l3, mut h3) = (l3, h3);
    for k in first..tail / 8 {
        let (l4, h4) = load(k + 2);
        let ha3 = step(h3, 0, l3, next(l3, l4));
        let lb3 = step(l3, 1, prev(ha2, ha3), ha3);
        let hc2 = step(ha2, 2, lb2, next(lb2, lb3));
        let ld2 = step(lb2, 3, prev(hc1, hc2), hc2);
        let (l, h) = (&mut lo[8 * k..8 * k + 8], &mut hi[8 * k..8 * k + 8]);
        // SAFETY: `l` and `h` hold 8 floats each.
        unsafe {
            _mm256_storeu_ps(l.as_mut_ptr(), _mm256_mul_ps(ld2, kl));
            _mm256_storeu_ps(h.as_mut_ptr(), _mm256_mul_ps(hc2, kh));
        }
        (ha1, ha2, lb2, hc1, l3, h3) = (ha2, ha3, lb3, hc2, l4, h4);
    }
    let _ = ha1;
}

/// `x + c * (a + b)` over whole rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn vstep_avx512(c: f32, x: &mut [f32], a: &[f32], b: &[f32]) {
    use std::arch::x86_64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let k = _mm512_set1_ps(c);
    let (xs, tail) = x.as_chunks_mut::<16>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<16>().0)
        .zip(b.as_chunks::<16>().0)
    {
        // SAFETY: each of `x`, `a` and `b` is an array of 16 floats.
        unsafe {
            let s = _mm512_add_ps(_mm512_loadu_ps(a.as_ptr()), _mm512_loadu_ps(b.as_ptr()));
            let v = _mm512_add_ps(_mm512_loadu_ps(x.as_ptr()), _mm512_mul_ps(k, s));
            _mm512_storeu_ps(x.as_mut_ptr(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x += c * (a + b);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vstep_neon(c: f32, x: &mut [f32], a: &[f32], b: &[f32]) {
    use std::arch::aarch64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let k = vdupq_n_f32(c);
    let (xs, tail) = x.as_chunks_mut::<4>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<4>().0)
        .zip(b.as_chunks::<4>().0)
    {
        // SAFETY: each of `x`, `a` and `b` holds 4 floats.
        unsafe {
            let s = vaddq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
            let v = vaddq_f32(vld1q_f32(x.as_ptr()), vmulq_f32(k, s));
            vst1q_f32(x.as_mut_ptr(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x += c * (a + b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vstep_avx2(c: f32, x: &mut [f32], a: &[f32], b: &[f32]) {
    use std::arch::x86_64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let k = _mm256_set1_ps(c);
    let (xs, tail) = x.as_chunks_mut::<8>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<8>().0)
        .zip(b.as_chunks::<8>().0)
    {
        // SAFETY: each of `x`, `a` and `b` holds 8 floats.
        unsafe {
            let s = _mm256_add_ps(_mm256_loadu_ps(a.as_ptr()), _mm256_loadu_ps(b.as_ptr()));
            let v = _mm256_add_ps(_mm256_loadu_ps(x.as_ptr()), _mm256_mul_ps(k, s));
            _mm256_storeu_ps(x.as_mut_ptr(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x += c * (a + b);
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn hrow_f32(_: &[f32], _: usize, _: bool, _: &mut Vec<f32>, _: &mut Vec<f32>) -> bool {
    false
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
thread_local! {
    static EDGES_I: std::cell::RefCell<(Vec<i32>, Vec<i32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// [`hrow`] for reversible rows, laid out like [`hrow_f32`].
#[cfg(target_arch = "x86_64")]
fn hrow_i32(row: &[i32], px: usize, lo: &mut Vec<i32>, hi: &mut Vec<i32>) -> bool {
    hrow_i32_on(crate::decode::simd::isa(), row, px, lo, hi)
}

#[cfg(target_arch = "x86_64")]
fn hrow_i32_on(
    isa: crate::decode::simd::Isa,
    row: &[i32],
    px: usize,
    lo: &mut Vec<i32>,
    hi: &mut Vec<i32>,
) -> bool {
    let w = row.len();
    if px != 0 || w < 8 * EDGE || isa == crate::decode::simd::Isa::Base {
        return false;
    }
    let (nl, nh) = (w.div_ceil(2), w / 2);
    if lo.len() != nl || hi.len() != nh {
        lo.clear();
        hi.clear();
        lo.resize(nl, 0);
        hi.resize(nh, 0);
    }
    let tail = (nh - EDGE) & !15;
    let from = tail - EDGE;
    EDGES_I.with_borrow_mut(|(l, h)| {
        for (at, end, keep) in [(0, 4 * EDGE, 0..EDGE), (from, w, EDGE..usize::MAX)] {
            split(&row[2 * at..end], 0, l, h);
            i32::hlift(l, h, 0);
            let (kl, kh) = (keep.end.min(l.len()), keep.end.min(h.len()));
            lo[at + keep.start..at + kl].copy_from_slice(&l[keep.start..kl]);
            hi[at + keep.start..at + kh].copy_from_slice(&h[keep.start..kh]);
        }
    });
    // SAFETY: `isa` reports the unit each kernel needs; blocks run from EDGE to `tail`, at least
    // EDGE short of `nh`, so every block read or written lies inside `row`, `lo` and `hi`.
    unsafe {
        match isa {
            crate::decode::simd::Isa::Avx512 => hrow_avx512_i32(row, lo, hi, tail),
            _ => hrow_avx2_i32(row, lo, hi, tail),
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn hrow_avx512_i32(row: &[i32], lo: &mut [i32], hi: &mut [i32], tail: usize) {
    use std::arch::x86_64::*;
    let even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    let odd = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    let two = _mm512_set1_epi32(2);
    let load = |k: usize| {
        let p = &row[32 * k..32 * k + 32];
        // SAFETY: `p` holds 32 values, read as two unaligned vectors.
        let (a, b) = unsafe {
            (
                _mm512_loadu_si512(p.as_ptr().cast()),
                _mm512_loadu_si512(p[16..].as_ptr().cast()),
            )
        };
        (
            _mm512_permutex2var_epi32(a, even, b),
            _mm512_permutex2var_epi32(a, odd, b),
        )
    };
    let next = |a: __m512i, b: __m512i| _mm512_alignr_epi32(b, a, 1);
    let prev = |a: __m512i, b: __m512i| _mm512_alignr_epi32(b, a, 15);
    let high = |x: __m512i, a: __m512i, b: __m512i| {
        _mm512_sub_epi32(x, _mm512_srai_epi32(_mm512_add_epi32(a, b), 1))
    };
    let low = |x: __m512i, a: __m512i, b: __m512i| {
        let s = _mm512_add_epi32(_mm512_add_epi32(a, b), two);
        _mm512_add_epi32(x, _mm512_srai_epi32(s, 2))
    };
    let first = EDGE / 16;
    let (l0, h0) = load(first - 1);
    let (l1, h1) = load(first);
    let mut ha0 = high(h0, l0, next(l0, l1));
    let (mut l1, mut h1) = (l1, h1);
    for k in first..tail / 16 {
        let (l2, h2) = load(k + 1);
        let ha1 = high(h1, l1, next(l1, l2));
        let lb1 = low(l1, prev(ha0, ha1), ha1);
        let (l, h) = (&mut lo[16 * k..16 * k + 16], &mut hi[16 * k..16 * k + 16]);
        // SAFETY: `l` and `h` hold 16 values each.
        unsafe {
            _mm512_storeu_si512(l.as_mut_ptr().cast(), lb1);
            _mm512_storeu_si512(h.as_mut_ptr().cast(), ha1);
        }
        (ha0, l1, h1) = (ha1, l2, h2);
    }
}

/// [`hrow_avx512_i32`] on 8 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hrow_avx2_i32(row: &[i32], lo: &mut [i32], hi: &mut [i32], tail: usize) {
    use std::arch::x86_64::*;
    let two = _mm256_set1_epi32(2);
    // SAFETY: `row[16 * k..]` holds at least 16 values for every block read; AVX2 is enabled.
    let load = |k: usize| unsafe { halves_avx2(&row[16 * k..16 * k + 16]) };
    // SAFETY: AVX2 is enabled.
    let next = |a, b| unsafe { next_avx2(a, b) };
    // SAFETY: AVX2 is enabled.
    let prev = |a, b| unsafe { prev_avx2(a, b) };
    let high = |x: __m256i, a: __m256i, b: __m256i| {
        _mm256_sub_epi32(x, _mm256_srai_epi32(_mm256_add_epi32(a, b), 1))
    };
    let low = |x: __m256i, a: __m256i, b: __m256i| {
        let s = _mm256_add_epi32(_mm256_add_epi32(a, b), two);
        _mm256_add_epi32(x, _mm256_srai_epi32(s, 2))
    };
    let first = EDGE / 8;
    let (l0, h0) = load(first - 1);
    let (l1, h1) = load(first);
    let mut ha0 = high(h0, l0, next(l0, l1));
    let (mut l1, mut h1) = (l1, h1);
    for k in first..tail / 8 {
        let (l2, h2) = load(k + 1);
        let ha1 = high(h1, l1, next(l1, l2));
        let lb1 = low(l1, prev(ha0, ha1), ha1);
        let (l, h) = (&mut lo[8 * k..8 * k + 8], &mut hi[8 * k..8 * k + 8]);
        // SAFETY: `l` and `h` hold 8 values each.
        unsafe {
            _mm256_storeu_si256(l.as_mut_ptr().cast(), lb1);
            _mm256_storeu_si256(h.as_mut_ptr().cast(), ha1);
        }
        (ha0, l1, h1) = (ha1, l2, h2);
    }
}

/// The 5/3 vertical step `s` over whole rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn vstep_avx512_i32(s: usize, x: &mut [i32], a: &[i32], b: &[i32]) {
    use std::arch::x86_64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let two = _mm512_set1_epi32(2);
    let (xs, tail) = x.as_chunks_mut::<16>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<16>().0)
        .zip(b.as_chunks::<16>().0)
    {
        // SAFETY: each of `x`, `a` and `b` is an array of 16 values.
        unsafe {
            let t = _mm512_add_epi32(
                _mm512_loadu_si512(a.as_ptr().cast()),
                _mm512_loadu_si512(b.as_ptr().cast()),
            );
            let v = _mm512_loadu_si512(x.as_ptr().cast());
            let v = match s {
                0 => _mm512_sub_epi32(v, _mm512_srai_epi32(t, 1)),
                _ => _mm512_add_epi32(v, _mm512_srai_epi32(_mm512_add_epi32(t, two), 2)),
            };
            _mm512_storeu_si512(x.as_mut_ptr().cast(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x = match s {
            0 => x.wrapping_sub(a.wrapping_add(b) >> 1),
            _ => x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2),
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vstep_avx2_i32(s: usize, x: &mut [i32], a: &[i32], b: &[i32]) {
    use std::arch::x86_64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let two = _mm256_set1_epi32(2);
    let (xs, tail) = x.as_chunks_mut::<8>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<8>().0)
        .zip(b.as_chunks::<8>().0)
    {
        // SAFETY: each of `x`, `a` and `b` holds 8 i32 values.
        unsafe {
            let t = _mm256_add_epi32(
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(b.as_ptr().cast()),
            );
            let v = _mm256_loadu_si256(x.as_ptr().cast());
            let v = match s {
                0 => _mm256_sub_epi32(v, _mm256_srai_epi32::<1>(t)),
                _ => _mm256_add_epi32(v, _mm256_srai_epi32::<2>(_mm256_add_epi32(t, two))),
            };
            _mm256_storeu_si256(x.as_mut_ptr().cast(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x = match s {
            0 => x.wrapping_sub(a.wrapping_add(b) >> 1),
            _ => x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2),
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn vstep_avx512_i16(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) {
    use std::arch::x86_64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let two = _mm512_set1_epi16(2);
    let (xs, tail) = x.as_chunks_mut::<32>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<32>().0)
        .zip(b.as_chunks::<32>().0)
    {
        // SAFETY: each of `x`, `a` and `b` holds 32 i16 values.
        unsafe {
            let t = _mm512_add_epi16(
                _mm512_loadu_si512(a.as_ptr().cast()),
                _mm512_loadu_si512(b.as_ptr().cast()),
            );
            let v = _mm512_loadu_si512(x.as_ptr().cast());
            let v = match s {
                0 => _mm512_sub_epi16(v, _mm512_srai_epi16::<1>(t)),
                _ => _mm512_add_epi16(v, _mm512_srai_epi16::<2>(_mm512_add_epi16(t, two))),
            };
            _mm512_storeu_si512(x.as_mut_ptr().cast(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x = match s {
            0 => x.wrapping_sub(a.wrapping_add(b) >> 1),
            _ => x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2),
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vstep_avx2_i16(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) {
    use std::arch::x86_64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let two = _mm256_set1_epi16(2);
    let (xs, tail) = x.as_chunks_mut::<16>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<16>().0)
        .zip(b.as_chunks::<16>().0)
    {
        // SAFETY: each of `x`, `a` and `b` holds 16 i16 values.
        unsafe {
            let t = _mm256_add_epi16(
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(b.as_ptr().cast()),
            );
            let v = _mm256_loadu_si256(x.as_ptr().cast());
            let v = match s {
                0 => _mm256_sub_epi16(v, _mm256_srai_epi16::<1>(t)),
                _ => _mm256_add_epi16(v, _mm256_srai_epi16::<2>(_mm256_add_epi16(t, two))),
            };
            _mm256_storeu_si256(x.as_mut_ptr().cast(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x = match s {
            0 => x.wrapping_sub(a.wrapping_add(b) >> 1),
            _ => x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2),
        };
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vstep_neon_i32(s: usize, x: &mut [i32], a: &[i32], b: &[i32]) {
    use std::arch::aarch64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let two = vdupq_n_s32(2);
    let (xs, tail) = x.as_chunks_mut::<4>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<4>().0)
        .zip(b.as_chunks::<4>().0)
    {
        // SAFETY: each of `x`, `a` and `b` holds 4 i32 values.
        unsafe {
            let t = vaddq_s32(vld1q_s32(a.as_ptr()), vld1q_s32(b.as_ptr()));
            let v = vld1q_s32(x.as_ptr());
            let v = match s {
                0 => vsubq_s32(v, vshrq_n_s32::<1>(t)),
                _ => vaddq_s32(v, vshrq_n_s32::<2>(vaddq_s32(t, two))),
            };
            vst1q_s32(x.as_mut_ptr(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x = match s {
            0 => x.wrapping_sub(a.wrapping_add(b) >> 1),
            _ => x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2),
        };
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vstep_neon_i16(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) {
    use std::arch::aarch64::*;
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let two = vdupq_n_s16(2);
    let (xs, tail) = x.as_chunks_mut::<8>();
    let m = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<8>().0)
        .zip(b.as_chunks::<8>().0)
    {
        // SAFETY: each of `x`, `a` and `b` holds 8 i16 values.
        unsafe {
            let t = vaddq_s16(vld1q_s16(a.as_ptr()), vld1q_s16(b.as_ptr()));
            let v = vld1q_s16(x.as_ptr());
            let v = match s {
                0 => vsubq_s16(v, vshrq_n_s16::<1>(t)),
                _ => vaddq_s16(v, vshrq_n_s16::<2>(vaddq_s16(t, two))),
            };
            vst1q_s16(x.as_mut_ptr(), v);
        }
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[m..]).zip(&b[m..]) {
        *x = match s {
            0 => x.wrapping_sub(a.wrapping_add(b) >> 1),
            _ => x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2),
        };
    }
}

#[cfg(target_arch = "aarch64")]
fn hrow_i32(row: &[i32], px: usize, lo: &mut Vec<i32>, hi: &mut Vec<i32>) -> bool {
    let w = row.len();
    if px != 0 || w < 8 * EDGE {
        return false;
    }
    let (nl, nh) = (w.div_ceil(2), w / 2);
    if lo.len() != nl || hi.len() != nh {
        lo.clear();
        hi.clear();
        lo.resize(nl, 0);
        hi.resize(nh, 0);
    }
    let tail = (nh - EDGE) & !15;
    let from = tail - EDGE;
    EDGES_I.with_borrow_mut(|(l, h)| {
        for (at, end, keep) in [(0, 4 * EDGE, 0..EDGE), (from, w, EDGE..usize::MAX)] {
            split(&row[2 * at..end], 0, l, h);
            i32::hlift(l, h, 0);
            let (kl, kh) = (keep.end.min(l.len()), keep.end.min(h.len()));
            lo[at + keep.start..at + kl].copy_from_slice(&l[keep.start..kl]);
            hi[at + keep.start..at + kh].copy_from_slice(&h[keep.start..kh]);
        }
    });
    // SAFETY: NEON is part of every aarch64 target; blocks run from EDGE to `tail`, at least
    // EDGE short of `nh`, so every read and write lies inside `row`, `lo` and `hi`.
    unsafe { hrow_neon_i32(row, lo, hi, tail) };
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hrow_neon_i32(row: &[i32], lo: &mut [i32], hi: &mut [i32], tail: usize) {
    use std::arch::aarch64::*;
    let two = vdupq_n_s32(2);
    let load = |k: usize| {
        let p = &row[8 * k..8 * k + 8];
        // SAFETY: `p` holds 8 values.
        let v = unsafe { vld2q_s32(p.as_ptr()) };
        (v.0, v.1)
    };
    let next = |a: int32x4_t, b: int32x4_t| vextq_s32::<1>(a, b);
    let prev = |a: int32x4_t, b: int32x4_t| vextq_s32::<3>(a, b);
    let high =
        |x: int32x4_t, a: int32x4_t, b: int32x4_t| vsubq_s32(x, vshrq_n_s32::<1>(vaddq_s32(a, b)));
    let low = |x: int32x4_t, a: int32x4_t, b: int32x4_t| {
        vaddq_s32(x, vshrq_n_s32::<2>(vaddq_s32(vaddq_s32(a, b), two)))
    };
    let first = EDGE / 4;
    let (l0, h0) = load(first - 1);
    let (l1, h1) = load(first);
    let mut ha0 = high(h0, l0, next(l0, l1));
    let (mut l1, mut h1) = (l1, h1);
    for k in first..tail / 4 {
        let (l2, h2) = load(k + 1);
        let ha1 = high(h1, l1, next(l1, l2));
        let lb1 = low(l1, prev(ha0, ha1), ha1);
        let (l, h) = (&mut lo[4 * k..4 * k + 4], &mut hi[4 * k..4 * k + 4]);
        // SAFETY: `l` and `h` hold 4 values each.
        unsafe {
            vst1q_s32(l.as_mut_ptr(), lb1);
            vst1q_s32(h.as_mut_ptr(), ha1);
        }
        (ha0, l1, h1) = (ha1, l2, h2);
    }
}

#[cfg(target_arch = "aarch64")]
fn hrow_i16(row: &[i16], px: usize, lo: &mut Vec<i16>, hi: &mut Vec<i16>) -> bool {
    let w = row.len();
    if px != 0 || w < 8 * EDGE {
        return false;
    }
    let (nl, nh) = (w.div_ceil(2), w / 2);
    if lo.len() != nl || hi.len() != nh {
        lo.clear();
        hi.clear();
        lo.resize(nl, 0);
        hi.resize(nh, 0);
    }
    let tail = (nh - EDGE) & !15;
    let from = tail - EDGE;
    EDGES_S.with_borrow_mut(|(l, h)| {
        for (at, end, keep) in [(0, 4 * EDGE, 0..EDGE), (from, w, EDGE..usize::MAX)] {
            split(&row[2 * at..end], 0, l, h);
            i16::hlift(l, h, 0);
            let (kl, kh) = (keep.end.min(l.len()), keep.end.min(h.len()));
            lo[at + keep.start..at + kl].copy_from_slice(&l[keep.start..kl]);
            hi[at + keep.start..at + kh].copy_from_slice(&h[keep.start..kh]);
        }
    });
    // SAFETY: NEON is part of every aarch64 target; blocks run from EDGE to `tail`, at least
    // EDGE short of `nh`, so every read and write lies inside `row`, `lo` and `hi`.
    unsafe { hrow_neon_i16(row, lo, hi, tail) };
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hrow_neon_i16(row: &[i16], lo: &mut [i16], hi: &mut [i16], tail: usize) {
    use std::arch::aarch64::*;
    let two = vdupq_n_s16(2);
    let load = |k: usize| {
        let p = &row[16 * k..16 * k + 16];
        // SAFETY: `p` holds 16 values.
        let v = unsafe { vld2q_s16(p.as_ptr()) };
        (v.0, v.1)
    };
    let next = |a: int16x8_t, b: int16x8_t| vextq_s16::<1>(a, b);
    let prev = |a: int16x8_t, b: int16x8_t| vextq_s16::<7>(a, b);
    let high =
        |x: int16x8_t, a: int16x8_t, b: int16x8_t| vsubq_s16(x, vshrq_n_s16::<1>(vaddq_s16(a, b)));
    let low = |x: int16x8_t, a: int16x8_t, b: int16x8_t| {
        vaddq_s16(x, vshrq_n_s16::<2>(vaddq_s16(vaddq_s16(a, b), two)))
    };
    let first = EDGE / 8;
    let (l0, h0) = load(first - 1);
    let (l1, h1) = load(first);
    let mut ha0 = high(h0, l0, next(l0, l1));
    let (mut l1, mut h1) = (l1, h1);
    for k in first..tail / 8 {
        let (l2, h2) = load(k + 1);
        let ha1 = high(h1, l1, next(l1, l2));
        let lb1 = low(l1, prev(ha0, ha1), ha1);
        let (l, h) = (&mut lo[8 * k..8 * k + 8], &mut hi[8 * k..8 * k + 8]);
        // SAFETY: `l` and `h` hold 8 values each.
        unsafe {
            vst1q_s16(l.as_mut_ptr(), lb1);
            vst1q_s16(h.as_mut_ptr(), ha1);
        }
        (ha0, l1, h1) = (ha1, l2, h2);
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn hrow_i32(_: &[i32], _: usize, _: &mut Vec<i32>, _: &mut Vec<i32>) -> bool {
    false
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn hrow_i16(_: &[i16], _: usize, _: &mut Vec<i16>, _: &mut Vec<i16>) -> bool {
    false
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
thread_local! {
    static EDGES_S: std::cell::RefCell<(Vec<i16>, Vec<i16>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// [`hrow`] for reversible rows on 16-bit lanes, laid out like [`hrow_i32`].
#[cfg(target_arch = "x86_64")]
fn hrow_i16(row: &[i16], px: usize, lo: &mut Vec<i16>, hi: &mut Vec<i16>) -> bool {
    hrow_i16_on(crate::decode::simd::isa(), row, px, lo, hi)
}

#[cfg(target_arch = "x86_64")]
fn hrow_i16_on(
    isa: crate::decode::simd::Isa,
    row: &[i16],
    px: usize,
    lo: &mut Vec<i16>,
    hi: &mut Vec<i16>,
) -> bool {
    let w = row.len();
    if px != 0 || w < 8 * EDGE || isa == crate::decode::simd::Isa::Base {
        return false;
    }
    let (nl, nh) = (w.div_ceil(2), w / 2);
    if lo.len() != nl || hi.len() != nh {
        lo.clear();
        hi.clear();
        lo.resize(nl, 0);
        hi.resize(nh, 0);
    }
    let avx512 =
        isa == crate::decode::simd::Isa::Avx512 && std::is_x86_feature_detected!("avx512bw");
    let tail = if avx512 {
        (nh - EDGE) & !31
    } else {
        (nh - EDGE) & !15
    };
    let from = tail - EDGE;
    EDGES_S.with_borrow_mut(|(l, h)| {
        for (at, end, keep) in [(0, 4 * EDGE, 0..EDGE), (from, w, EDGE..usize::MAX)] {
            split(&row[2 * at..end], 0, l, h);
            i16::hlift(l, h, 0);
            let (kl, kh) = (keep.end.min(l.len()), keep.end.min(h.len()));
            lo[at + keep.start..at + kl].copy_from_slice(&l[keep.start..kl]);
            hi[at + keep.start..at + kh].copy_from_slice(&h[keep.start..kh]);
        }
    });
    // SAFETY: ISA was checked above; blocks run from EDGE to `tail`, at least EDGE short of `nh`,
    // so every block read or written lies inside `row`, `lo` and `hi`.
    unsafe {
        if avx512 {
            hrow_avx512_i16(row, lo, hi, tail);
        } else {
            hrow_avx2_i16(row, lo, hi, tail);
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn halves_avx512_i16(p: &[i16]) -> (std::arch::x86_64::__m512i, std::arch::x86_64::__m512i) {
    use std::arch::x86_64::*;
    // SAFETY: the caller passes at least 64 values and enables AVX-512BW.
    unsafe {
        let a = _mm512_loadu_si512(p.as_ptr().cast());
        let b = _mm512_loadu_si512(p[32..].as_ptr().cast());
        let even = |v: __m512i| _mm512_srai_epi32(_mm512_slli_epi32(v, 16), 16);
        let odd = |v: __m512i| _mm512_srai_epi32(v, 16);
        let order = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
        (
            _mm512_permutexvar_epi64(order, _mm512_packs_epi32(even(a), even(b))),
            _mm512_permutexvar_epi64(order, _mm512_packs_epi32(odd(a), odd(b))),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn hrow_avx512_i16(row: &[i16], lo: &mut [i16], hi: &mut [i16], tail: usize) {
    use std::arch::x86_64::*;
    let two = _mm512_set1_epi16(2);
    // SAFETY: `row[64 * k..]` holds at least 64 values for every block read; AVX-512BW is enabled.
    let load = |k: usize| unsafe { halves_avx512_i16(&row[64 * k..64 * k + 64]) };
    let next = |a: __m512i, b: __m512i| _mm512_alignr_epi8(_mm512_alignr_epi32(b, a, 4), a, 2);
    let prev = |a: __m512i, b: __m512i| _mm512_alignr_epi8(b, _mm512_alignr_epi32(b, a, 12), 14);
    let high = |x: __m512i, a: __m512i, b: __m512i| {
        _mm512_sub_epi16(x, _mm512_srai_epi16(_mm512_add_epi16(a, b), 1))
    };
    let low = |x: __m512i, a: __m512i, b: __m512i| {
        let s = _mm512_add_epi16(_mm512_add_epi16(a, b), two);
        _mm512_add_epi16(x, _mm512_srai_epi16(s, 2))
    };
    let first = EDGE / 32;
    let (l0, h0) = load(first - 1);
    let (l1, h1) = load(first);
    let mut ha0 = high(h0, l0, next(l0, l1));
    let (mut l1, mut h1) = (l1, h1);
    for k in first..tail / 32 {
        let (l2, h2) = load(k + 1);
        let ha1 = high(h1, l1, next(l1, l2));
        let lb1 = low(l1, prev(ha0, ha1), ha1);
        let (l, h) = (&mut lo[32 * k..32 * k + 32], &mut hi[32 * k..32 * k + 32]);
        // SAFETY: `l` and `h` hold 32 values each.
        unsafe {
            _mm512_storeu_si512(l.as_mut_ptr().cast(), lb1);
            _mm512_storeu_si512(h.as_mut_ptr().cast(), ha1);
        }
        (ha0, l1, h1) = (ha1, l2, h2);
    }
}

/// The even and odd samples of `p[..32]`, 16 each.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn halves_avx2_i16(p: &[i16]) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    // SAFETY: the caller passes at least 32 values and enables AVX2.
    unsafe {
        let a = _mm256_loadu_si256(p.as_ptr().cast());
        let b = _mm256_loadu_si256(p[16..].as_ptr().cast());
        let even = |v: __m256i| _mm256_srai_epi32(_mm256_slli_epi32(v, 16), 16);
        let odd = |v: __m256i| _mm256_srai_epi32(v, 16);
        (
            _mm256_permute4x64_epi64(_mm256_packs_epi32(even(a), even(b)), 0xd8),
            _mm256_permute4x64_epi64(_mm256_packs_epi32(odd(a), odd(b)), 0xd8),
        )
    }
}

/// [`hrow_avx2_i32`] on 16 lanes of 16 bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hrow_avx2_i16(row: &[i16], lo: &mut [i16], hi: &mut [i16], tail: usize) {
    use std::arch::x86_64::*;
    let two = _mm256_set1_epi16(2);
    // SAFETY: `row[32 * k..]` holds at least 32 values for every block read; AVX2 is enabled.
    let load = |k: usize| unsafe { halves_avx2_i16(&row[32 * k..32 * k + 32]) };
    let next =
        |a: __m256i, b: __m256i| _mm256_alignr_epi8(_mm256_permute2x128_si256(a, b, 0x21), a, 2);
    let prev =
        |a: __m256i, b: __m256i| _mm256_alignr_epi8(b, _mm256_permute2x128_si256(a, b, 0x21), 14);
    let high = |x: __m256i, a: __m256i, b: __m256i| {
        _mm256_sub_epi16(x, _mm256_srai_epi16(_mm256_add_epi16(a, b), 1))
    };
    let low = |x: __m256i, a: __m256i, b: __m256i| {
        let s = _mm256_add_epi16(_mm256_add_epi16(a, b), two);
        _mm256_add_epi16(x, _mm256_srai_epi16(s, 2))
    };
    let first = EDGE / 16;
    let (l0, h0) = load(first - 1);
    let (l1, h1) = load(first);
    let mut ha0 = high(h0, l0, next(l0, l1));
    let (mut l1, mut h1) = (l1, h1);
    for k in first..tail / 16 {
        let (l2, h2) = load(k + 1);
        let ha1 = high(h1, l1, next(l1, l2));
        let lb1 = low(l1, prev(ha0, ha1), ha1);
        let (l, h) = (&mut lo[16 * k..16 * k + 16], &mut hi[16 * k..16 * k + 16]);
        // SAFETY: `l` and `h` hold 16 values each.
        unsafe {
            _mm256_storeu_si256(l.as_mut_ptr().cast(), lb1);
            _mm256_storeu_si256(h.as_mut_ptr().cast(), ha1);
        }
        (ha0, l1, h1) = (ha1, l2, h2);
    }
}

struct Level<'a, T> {
    data: &'a [T],
    shape: Shape,
    rows: usize,
    out: [Rows<T>; 4],
}

#[inline(always)]
fn level_task<T: Lift>(l: &Level<T>, scratch: &mut Scratch<T::Work>, t: usize) {
    let (r0, r1) = (t * l.rows, ((t + 1) * l.rows).min(l.shape.h));
    let b0 = r0.saturating_sub(T::STEPS);
    let data = &l.data[b0 * l.shape.w..];
    stripe(data, &l.shape, b0, (r0, r1), scratch, |k, y, src| {
        let dst = l.out[k].segment(0, y, src.len());
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = T::narrow(v);
        }
    });
}

pub(crate) fn regular(res: Rect, bands: [Rect; 4]) -> bool {
    let xs = halves(res.x0, res.x1);
    let ys = halves(res.y0, res.y1);
    res.width() >= 2
        && res.height() >= 2
        && [xs[0], xs[1], xs[0], xs[1]]
            .into_iter()
            .zip([ys[0], ys[0], ys[1], ys[1]])
            .zip(bands)
            .all(|((x, y), r)| (r.x0, r.x1) == x && (r.y0, r.y1) == y)
}

/// One level of the forward transform: vertical then horizontal lifting, in row bands.
pub(crate) fn forward_2d<T: Lift>(data: &[T], res: Rect, bands: [Rect; 4]) -> Split<T> {
    let w = res.width() as usize;
    let h = res.height() as usize;
    if data.len() != w * h || !regular(res, bands) {
        let wide: Vec<T::Work> = data.iter().map(|&v| v.widen()).collect();
        let s = forward_lines(&wide, res, T::line);
        let narrow = |v: Vec<T::Work>| v.into_iter().map(T::narrow).collect();
        return Split {
            ll: narrow(s.ll),
            hl: narrow(s.hl),
            lh: narrow(s.lh),
            hh: narrow(s.hh),
        };
    }
    let mut out = bands_of(bands);
    let px = (res.x0 % 2) as usize;
    let nl = (w + 1 - px) / 2;
    let [ll, hl, lh, hh] = &mut out;
    let level = Level {
        data,
        shape: Shape {
            w,
            h,
            px,
            py: (res.y0 % 2) as usize,
        },
        rows: (BAND / w).max(8 * T::STEPS).next_multiple_of(2),
        out: [
            Rows::new(ll, nl),
            Rows::new(hl, w - nl),
            Rows::new(lh, nl),
            Rows::new(hh, w - nl),
        ],
    };
    (0..h.div_ceil(level.rows))
        .into_par_iter()
        .for_each_init(Scratch::default, |s, t| {
            wide(
                #[inline(always)]
                || level_task(&level, s, t),
            )
        });
    let [ll, hl, lh, hh] = out;
    Split { ll, hl, lh, hh }
}

/// One level of the forward transform fed rows in order and lifted in place: each vertical
/// step runs on a row once its neighbours are ready, and band rows come out in order.
pub(crate) struct Stream<T: Lift> {
    res: Rect,
    bands: [Rect; 4],
    shape: Shape,
    whole: bool,
    data: Vec<T>,
    base: usize,
    have: usize,
    at: [usize; 4],
    next: usize,
    lo: Vec<T>,
    hi: Vec<T>,
    ops: Vec<[usize; 4]>,
}

const COLS: usize = 512;
/// Dead rows a level buffer collects before they are dropped.
const SLACK: usize = 8;

impl<T: Lift<Work = T>> Stream<T> {
    pub fn new(res: Rect, bands: [Rect; 4]) -> Stream<T> {
        Stream {
            res,
            bands,
            shape: Shape {
                w: res.width() as usize,
                h: res.height() as usize,
                px: (res.x0 % 2) as usize,
                py: (res.y0 % 2) as usize,
            },
            whole: !regular(res, bands),
            data: Vec::new(),
            base: 0,
            have: 0,
            at: [0; 4],
            next: 0,
            lo: Vec::new(),
            hi: Vec::new(),
            ops: Vec::new(),
        }
    }

    /// Takes the next whole rows of the level; `put(band, rows)` gets finished band rows.
    pub fn push(&mut self, rows: &[T], put: &mut impl FnMut(usize, &[T])) {
        let n = rows.len() / self.shape.w;
        self.room(n).copy_from_slice(rows);
        self.have += n;
        self.advance(put);
    }

    /// Takes the next `n` rows, written in parallel by `fill(row, i)`.
    pub fn fill(
        &mut self,
        n: usize,
        fill: impl Fn(&mut [T], usize) + Sync,
        put: &mut impl FnMut(usize, &[T]),
    ) {
        let w = self.shape.w;
        self.room(n)
            .par_chunks_mut(w)
            .with_min_len(8)
            .enumerate()
            .for_each(|(i, row)| {
                wide(
                    #[inline(always)]
                    || fill(row, i),
                )
            });
        self.have += n;
        self.advance(put);
    }

    /// Space for the next `n` rows after the buffered ones, dropping rows no step reads again.
    fn room(&mut self, n: usize) -> &mut [T] {
        let w = self.shape.w;
        let keep = self.at[..T::STEPS]
            .iter()
            .fold(self.next, |m, &a| m.min(a))
            .saturating_sub(1)
            .max(self.base);
        // Dead rows are dropped only once enough have piled up or the rows would not fit: moving
        // the live rows down after every push would copy them again and again.
        let live = self.have - keep;
        let fits = (self.have - self.base + n) * w <= self.data.capacity();
        if keep > self.base && (keep - self.base >= SLACK || !fits) {
            self.data
                .copy_within((keep - self.base) * w..(self.have - self.base) * w, 0);
            self.base = keep;
        }
        let at = (self.have - self.base) * w;
        if self.data.len() < at + n * w {
            if self.data.capacity() < at + n * w {
                let want = (live + n + SLACK) * w;
                self.data
                    .reserve_exact(want.max(at + n * w) - self.data.len());
            }
            self.data.resize(at + n * w, T::default());
        }
        &mut self.data[at..at + n * w]
    }

    fn advance(&mut self, put: &mut impl FnMut(usize, &[T])) {
        let h = self.shape.h;
        if self.whole {
            if self.have == h {
                self.whole(put);
            }
            return;
        }
        wide(
            #[inline(always)]
            || self.lift(put),
        );
    }

    #[inline(always)]
    fn lift(&mut self, put: &mut impl FnMut(usize, &[T])) {
        let Shape { w, h, px, py } = self.shape;
        let base = self.base;
        for s in 0..T::STEPS {
            loop {
                let mut r = self.at[s];
                if !(r + py + s + 1).is_multiple_of(2) {
                    r += 1;
                }
                if r >= h {
                    self.at[s] = h;
                    break;
                }
                let up = if r == 0 { 1 } else { r - 1 };
                let down = if r + 1 == h { r - 1 } else { r + 1 };
                let near = up.max(down);
                let own = match s {
                    0 | 1 => r < self.have,
                    _ => self.at[s - 2] > r,
                };
                let ready = own
                    && match s {
                        0 => near < self.have,
                        _ => self.at[s - 1] > near,
                    };
                if !ready {
                    self.at[s] = r;
                    break;
                }
                self.ops.push([s, r - base, up - base, down - base]);
                self.at[s] = r + 1;
            }
        }
        for c in (0..w).step_by(COLS) {
            let n = COLS.min(w - c);
            for &[s, r, up, down] in &self.ops {
                let (head, tail) = self.data.split_at_mut(r * w);
                let (x, tail) = tail.split_at_mut(w);
                let row = |k: usize| -> &[T] {
                    match k < r {
                        true => &head[k * w + c..][..n],
                        false => &tail[(k - r - 1) * w + c..][..n],
                    }
                };
                T::vstep(s, &mut x[c..c + n], row(up), row(down));
            }
        }
        self.ops.clear();
        while self.next < h {
            let r = self.next;
            let last = T::STEPS - 1 - (r + py + T::STEPS) % 2;
            if self.at[last] <= r {
                break;
            }
            let high = (r + py) % 2 == 1;
            hrow(
                &self.data[(r - base) * w..][..w],
                px,
                high,
                &mut self.lo,
                &mut self.hi,
            );
            let o = 2 * usize::from(high);
            put(o, &self.lo);
            put(o + 1, &self.hi);
            self.next += 1;
        }
    }

    fn whole(&mut self, put: &mut impl FnMut(usize, &[T])) {
        self.data.truncate(self.have * self.shape.w);
        let s = forward_2d(&self.data, self.res, self.bands);
        for (k, band) in [s.ll, s.hl, s.lh, s.hh].into_iter().enumerate() {
            if !band.is_empty() {
                put(k, &band);
            }
        }
        self.data = Vec::new();
    }
}

const BAND: usize = 1 << 17;

fn synth_line(buf: &mut [f64], reversible: bool) {
    let n = buf.len() as isize;
    let lifts: &[(isize, f64)] = if reversible {
        &[(0, -0.25), (1, 0.5)]
    } else {
        for (k, v) in buf.iter_mut().enumerate() {
            *v *= if k % 2 == 0 { K } else { 1.0 / K };
        }
        &[(0, -DELTA), (1, -GAMMA), (0, -BETA), (1, -ALPHA)]
    };
    for &(start, coeff) in lifts {
        let mut k = start;
        while k < n {
            buf[k as usize] += coeff * (buf[mirror(k - 1, n)] + buf[mirror(k + 1, n)]);
            k += 2;
        }
    }
}

fn norm_1d(depth: u32, high: bool, reversible: bool) -> f64 {
    let mut cur = vec![0f64; 16];
    if !high {
        cur[8] = 1.0;
    }
    for level in (1..=depth).rev() {
        let mut next = vec![0f64; cur.len() * 2];
        for (k, v) in cur.iter().enumerate() {
            next[2 * k] = *v;
        }
        if high && level == depth {
            next[17] = 1.0;
        }
        synth_line(&mut next, reversible);
        cur = next;
    }
    cur.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Synthesis gain along one axis of a band `depth` halvings deep, high-pass at the last.
pub(crate) fn axis_norm(depth: u32, high: bool, reversible: bool) -> f64 {
    const CAP: u32 = 14;
    type Seen = Vec<((u32, bool, bool), f64)>;
    static SEEN: std::sync::Mutex<Seen> = std::sync::Mutex::new(Vec::new());
    let norm = |depth: u32| {
        let key = (depth, high, reversible);
        let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, v)) = seen.iter().find(|(k, _)| *k == key) {
            return v;
        }
        drop(seen);
        let v = norm_1d(depth, high, reversible);
        SEEN.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((key, v));
        v
    };
    if depth <= CAP {
        return norm(depth);
    }
    let (a, b) = (norm(CAP), norm(CAP - 1));
    a * (a / b).powi((depth - CAP) as i32)
}

/// Largest analysis gain along one axis of a band `depth` halvings deep, high-pass at the
/// last: the summed magnitudes of the cascaded filter, which no input in range can exceed.
pub(crate) fn axis_bound(depth: u32, high: bool, reversible: bool) -> f64 {
    type Seen = Vec<((u32, bool, bool), f64)>;
    static SEEN: std::sync::Mutex<Seen> = std::sync::Mutex::new(Vec::new());
    let key = (depth, high, reversible);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, v)) = seen.iter().find(|(k, _)| *k == key) {
        return v;
    }
    let taps = |high: bool| -> Vec<f64> {
        if reversible {
            return match high {
                false => vec![-0.125, 0.25, 0.75, 0.25, -0.125],
                true => vec![-0.5, 1.0, -0.5],
            };
        }
        // One level of the transform itself, read back tap by tap.
        let at = 32 + usize::from(high);
        (24..44)
            .map(|j| {
                let mut line = vec![0f64; 64];
                line[j] = 1.0;
                analyze_97(&mut line, 0);
                line[at]
            })
            .collect()
    };
    let (lo, hi) = (taps(false), taps(true));
    let mut g = vec![1.0f64];
    for s in 0..depth {
        let h = if high && s + 1 == depth { &hi } else { &lo };
        let step = 1usize << s;
        let mut next = vec![0f64; g.len() + (h.len() - 1) * step];
        for (i, &a) in g.iter().enumerate().filter(|(_, a)| **a != 0.0) {
            for (k, &b) in h.iter().enumerate() {
                next[i + k * step] += a * b;
            }
        }
        g = next;
    }
    let v = g.iter().map(|v| v.abs()).sum();
    seen.push((key, v));
    v
}

pub(crate) fn band_norm(depth: u32, xhigh: bool, yhigh: bool, reversible: bool) -> f64 {
    axis_norm(depth, xhigh, reversible) * axis_norm(depth, yhigh, reversible)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::dwt::{synth_53, synth_97};

    #[test]
    fn analysis_inverts_synthesis() {
        for n in 1..20usize {
            for i0 in 0..3u32 {
                let x: Vec<i32> = (0..n as i32).map(|v| (v * 37 % 23) - 11).collect();
                let mut y = x.clone();
                analyze_53(&mut y, i0);
                synth_53(&mut y, i0);
                assert_eq!(x, y);
                let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                let mut yf = xf.clone();
                analyze_97(&mut yf, i0);
                synth_97(&mut yf, i0);
                for (a, b) in xf.iter().zip(&yf) {
                    assert!((a - b).abs() < 1e-9);
                }
            }
        }
        assert!((band_norm(5, false, false, false) - 33.9249).abs() < 1e-3);
        // Low-pass gains one at constant input, high-pass two at the fastest; the summed
        // magnitudes are larger.
        assert!((axis_bound(1, false, true) - 1.5).abs() < 1e-9);
        assert!((axis_bound(1, true, true) - 2.0).abs() < 1e-9);
        let (l, h) = (axis_bound(1, false, false), axis_bound(1, true, false));
        assert!(
            (1.37..1.39).contains(&l) && (2.5..2.7).contains(&h),
            "{l} {h}"
        );
        assert!((band_norm(1, true, true, true) - 0.7188).abs() < 1e-3);
    }

    #[test]
    fn overlapping_cells_invert_and_stay_apart() {
        use crate::decode::dwt::Kernel;
        let irr53 = Lifting {
            reversible: false,
            k: 1.0,
            high: 1.0,
            symmetric: true,
            steps: Kernel::Rev53
                .whole_sample()
                .unwrap()
                .steps
                .into_iter()
                .zip([0.25, -0.5])
                .map(|(s, c)| crate::decode::dwt::Step {
                    coeffs: vec![c, c],
                    int_coeffs: None,
                    eps: 0,
                    beta: 0.0,
                    ..s
                })
                .collect(),
        };
        let kernels = [
            Kernel::Rev53.whole_sample().unwrap(),
            Kernel::Irr97.whole_sample().unwrap(),
            irr53,
        ];
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) % 201) as i32 - 100
        };
        for k in &kernels {
            for dc in [2u32, 4, 8] {
                for i0 in 0..5u32 {
                    for n in 2..30usize {
                        let x: Vec<i32> = (0..n).map(|_| next()).collect();
                        let cell = |a: i64| a.rem_euclid(dc as i64) != 0;
                        if k.reversible {
                            let mut y = x.clone();
                            analyze_sso_int(k, &mut y, i0, dc);
                            // Corners stay as they were.
                            for (p, (&a, &b)) in x.iter().zip(&y).enumerate() {
                                if !cell(i0 as i64 + p as i64) {
                                    assert_eq!(a, b);
                                }
                            }
                            let mut z = y.clone();
                            k.sso_synth_int(&mut z, i0, dc);
                            assert_eq!(x, z, "dc {dc} i0 {i0} n {n}");
                            // A sample inside a cell moves no coefficient outside it.
                            for q in (0..n).filter(|&q| cell(i0 as i64 + q as i64)) {
                                let mut w = x.clone();
                                w[q] += 57;
                                analyze_sso_int(k, &mut w, i0, dc);
                                let a = i0 as i64 + q as i64;
                                let (lo, hi) = (
                                    a.div_euclid(dc as i64) * dc as i64,
                                    (a.div_euclid(dc as i64) + 1) * dc as i64,
                                );
                                for (p, (&u, &v)) in y.iter().zip(&w).enumerate() {
                                    let b = i0 as i64 + p as i64;
                                    if u != v {
                                        assert!(
                                            b > lo && b < hi,
                                            "dc {dc} i0 {i0} n {n} q {q} p {p}"
                                        );
                                    }
                                }
                            }
                        } else {
                            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                            let mut y = xf.clone();
                            analyze_sso_float(k, &mut y, i0, dc);
                            // A corner's low-pass coefficient is the sample itself.
                            for (p, (&a, &b)) in xf.iter().zip(&y).enumerate() {
                                if !cell(i0 as i64 + p as i64) {
                                    assert!((a - b).abs() < 1e-9, "{a} {b}");
                                }
                            }
                            let mut z = y.clone();
                            k.sso_synth_float(&mut z, i0, dc);
                            for (a, b) in xf.iter().zip(&z) {
                                assert!((a - b).abs() < 1e-9, "dc {dc} i0 {i0} n {n}: {a} {b}");
                            }
                        }
                    }
                }
            }
        }
    }

    fn split_rects(res: Rect) -> [Rect; 4] {
        let [xl, xh] = halves(res.x0, res.x1);
        let [yl, yh] = halves(res.y0, res.y1);
        [(xl, yl), (xh, yl), (xl, yh), (xh, yh)].map(|((x0, x1), (y0, y1))| Rect { x0, y0, x1, y1 })
    }

    #[test]
    fn row_bands_match_whole_columns() {
        for (x0, y0, w, h) in [
            (0, 0, 1500, 200),
            (3, 1, 1501, 181),
            (1, 2, 9, 2),
            (0, 5, 2, 3),
        ] {
            let res = Rect {
                x0,
                y0,
                x1: x0 + w,
                y1: y0 + h,
            };
            let bands = split_rects(res);
            let n = (w * h) as i32;
            let ints: Vec<i32> = (0..n).map(|v| (v % 4096 * 7919 % 511) - 255).collect();
            let fast = forward_2d(&ints, res, bands);
            let slow = forward_lines(&ints, res, analyze_53);
            assert!(
                fast.ll == slow.ll
                    && fast.hl == slow.hl
                    && fast.lh == slow.lh
                    && fast.hh == slow.hh
            );
            let floats: Vec<f32> = ints.iter().map(|&v| v as f32).collect();
            let wide: Vec<f64> = ints.iter().map(|&v| v as f64).collect();
            let fast = forward_2d(&floats, res, bands);
            let slow = forward_lines(&wide, res, analyze_97);
            for (a, b) in [
                (fast.ll, slow.ll),
                (fast.hl, slow.hl),
                (fast.lh, slow.lh),
                (fast.hh, slow.hh),
            ] {
                assert!(
                    a.iter()
                        .zip(&b)
                        .all(|(&p, &q)| (p as f64 - q).abs() <= 1e-4 * q.abs().max(1.0))
                );
            }
        }
    }

    fn streamed<T: Lift<Work = T> + PartialEq + std::fmt::Debug>(
        data: &[T],
        res: Rect,
        bands: [Rect; 4],
    ) {
        let whole = forward_2d(data, res, bands);
        let mut got: [Vec<T>; 4] = Default::default();
        let mut s = Stream::new(res, bands);
        for row in data.chunks(res.width() as usize) {
            s.push(row, &mut |k, r: &[T]| got[k].extend_from_slice(r));
        }
        assert_eq!(got, [whole.ll, whole.hl, whole.lh, whole.hh]);
    }

    /// Vector units this machine runs, widest first, then the plain path.
    #[cfg(target_arch = "x86_64")]
    fn units() -> impl Iterator<Item = crate::decode::simd::Isa> + Clone {
        use crate::decode::simd::Isa;
        let top = crate::decode::simd::isa();
        [Isa::Avx512, Isa::Avx2, Isa::Base]
            .into_iter()
            .skip_while(move |&u| u != top)
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn fused_reversible_rows_match_the_plain_lifting() {
        for w in [256, 257, 300, 512, 513, 600, 1001, 3264, 4097] {
            let row: Vec<i32> = (0..w).map(|i| (i * 7919) % 65521 - 30000).collect();
            let (mut l, mut h) = (Vec::new(), Vec::new());
            split(&row, 0, &mut l, &mut h);
            i32::hlift(&mut l, &mut h, 0);
            for isa in units() {
                let (mut lo, mut hi) = (Vec::new(), Vec::new());
                if !hrow_i32_on(isa, &row, 0, &mut lo, &mut hi) {
                    hrow(&row, 0, false, &mut lo, &mut hi);
                }
                assert_eq!((&lo, &hi), (&l, &h), "{w} {isa:?}");
            }
            let (a, b): (Vec<i32>, Vec<i32>) = (
                row.iter().map(|v| v / 3).collect(),
                row.iter().rev().copied().collect(),
            );
            for s in 0..2 {
                let (mut x, mut y) = (row.clone(), row.clone());
                i32::vstep(s, &mut x, &a, &b);
                rows3(&mut y, &a, &b, |x, a, b| match s {
                    0 => x.wrapping_sub(a.wrapping_add(b) >> 1),
                    _ => x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2),
                });
                assert_eq!(x, y, "{w} {s}");
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn short_rows_lift_like_wide_ones() {
        for w in [256, 257, 300, 512, 513, 600, 1001, 3264, 4097] {
            let row: Vec<i16> = (0..w).map(|i| ((i * 7919) % 8191 - 4095) as i16).collect();
            let wide: Vec<i32> = row.iter().map(|&v| v.into()).collect();
            let (mut l, mut h) = (Vec::new(), Vec::new());
            split(&wide, 0, &mut l, &mut h);
            i32::hlift(&mut l, &mut h, 0);
            let narrow = |v: &[i32]| v.iter().map(|&x| x as i16).collect::<Vec<i16>>();
            let (l, h) = (narrow(&l), narrow(&h));
            for isa in units() {
                let (mut lo, mut hi) = (Vec::new(), Vec::new());
                if !hrow_i16_on(isa, &row, 0, &mut lo, &mut hi) {
                    hrow(&row, 0, false, &mut lo, &mut hi);
                }
                assert_eq!((&lo, &hi), (&l, &h), "{w} {isa:?}");
            }
        }
    }

    #[test]
    fn short_levels_stop_before_a_sum_can_overflow() {
        for (bound, levels, want) in [
            (128, 5, 5),
            (128, 9, 5),
            (256, 5, 4),
            (512, 5, 3),
            (1024, 5, 2),
            (4094, 5, 1),
            (4095, 5, 0),
            (1 << 15, 5, 0),
            (256, 0, 0),
        ] {
            assert_eq!(short_levels(bound, levels), want, "{bound} {levels}");
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_rows_match_the_plain_lifting() {
        for w in [255, 256, 257, 300, 512, 513, 600, 1001, 3264, 4097] {
            let row: Vec<f32> = (0..w)
                .map(|i| ((i * 7919) % 511) as f32 * 0.37 - 90.0)
                .collect();
            for high in [false, true] {
                let (mut lo, mut hi) = (Vec::new(), Vec::new());
                assert_eq!(hrow_f32(&row, 0, high, &mut lo, &mut hi), w >= 256, "{w}");
                if w < 256 {
                    continue;
                }
                let (mut l, mut h) = (Vec::new(), Vec::new());
                split(&row, 0, &mut l, &mut h);
                f32::vscale(&mut l, high);
                f32::vscale(&mut h, high);
                f32::hlift(&mut l, &mut h, 0);
                let same =
                    |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    lo.len() == l.len() && same(&lo, &l) && same(&hi, &h),
                    "{w} {high}"
                );
            }
            let r32: Vec<i32> = (0..w).map(|i| ((i * 7919) % 2001) - 1000).collect();
            let (mut lo32, mut hi32) = (Vec::new(), Vec::new());
            assert_eq!(hrow_i32(&r32, 0, &mut lo32, &mut hi32), w >= 256, "{w}");
            if w >= 256 {
                let (mut l, mut h) = (Vec::new(), Vec::new());
                split(&r32, 0, &mut l, &mut h);
                i32::hlift(&mut l, &mut h, 0);
                assert_eq!((&lo32, &hi32), (&l, &h), "i32 {w}");
            }
            let r16: Vec<i16> = r32.iter().map(|&v| v as i16).collect();
            let (mut lo16, mut hi16) = (Vec::new(), Vec::new());
            assert_eq!(hrow_i16(&r16, 0, &mut lo16, &mut hi16), w >= 256, "{w}");
            if w >= 256 {
                let (mut l, mut h) = (Vec::new(), Vec::new());
                split(&r16, 0, &mut l, &mut h);
                i16::hlift(&mut l, &mut h, 0);
                assert_eq!((&lo16, &hi16), (&l, &h), "i16 {w}");
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn fused_rows_match_the_plain_lifting() {
        for w in [256, 257, 300, 512, 513, 600, 1001, 3264, 4097] {
            let row: Vec<f32> = (0..w)
                .map(|i| ((i * 7919) % 511) as f32 * 0.37 - 90.0)
                .collect();
            for (high, isa) in [false, true]
                .into_iter()
                .flat_map(|h| units().map(move |u| (h, u)))
            {
                let (mut lo, mut hi) = (Vec::new(), Vec::new());
                if !hrow_f32_on(isa, &row, 0, high, &mut lo, &mut hi) {
                    hrow(&row, 0, high, &mut lo, &mut hi);
                }
                let (mut l, mut h) = (Vec::new(), Vec::new());
                split(&row, 0, &mut l, &mut h);
                f32::vscale(&mut l, high);
                f32::vscale(&mut h, high);
                f32::hlift(&mut l, &mut h, 0);
                assert!(
                    lo.iter().zip(&l).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{w}"
                );
                assert!(
                    hi.iter().zip(&h).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{w}"
                );
                assert_eq!((lo.len(), hi.len()), (l.len(), h.len()));
            }
        }
    }

    #[test]
    fn streamed_rows_match_the_whole_level() {
        for (x0, y0, w, h) in [
            (0, 0, 150, 200),
            (3, 1, 151, 181),
            (1, 2, 9, 2),
            (0, 5, 2, 3),
            (4, 4, 7, 1),
        ] {
            let res = Rect {
                x0,
                y0,
                x1: x0 + w,
                y1: y0 + h,
            };
            let ints: Vec<i32> = (0..(w * h) as i32)
                .map(|v| (v % 4096 * 7919 % 511) - 255)
                .collect();
            let floats: Vec<f32> = ints.iter().map(|&v| v as f32).collect();
            streamed(&ints, res, split_rects(res));
            streamed(&floats, res, split_rects(res));
        }
    }
}
