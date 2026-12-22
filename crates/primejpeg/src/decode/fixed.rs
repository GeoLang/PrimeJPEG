//! Irreversible (9/7, and the irreversible 5/3 of Part 2) synthesis in 16-bit fixed point.
//!
//! Samples are whole multiples of one over [`UNIT`], and bands come with the synthesis
//! scaling already in them, as [`Bands::scaled`](super::dwt::Bands::scaled) has it. Sums
//! saturate rather than wrap. A high sample between its second and fourth steps is up to
//! 4.2 times what the level puts out, so a level that puts out the nominal range of 8-bit
//! samples uses a little over half of what 16 bits hold.

use super::dwt::{ALPHA, BETA, DELTA, Fast, GAMMA, K, Op, vlift, vrow};
use super::geom::Band;
use super::image::BlockDecode;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_feature = "simd128")]
use std::arch::wasm32::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// A 9/7 sample in 16 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Fix(pub i16);

/// A sample of the irreversible 5/3 kernel (steps of a quarter and a half, no scaling) in the
/// 16 bits and units of [`Fix`]. Its levels keep samples within the range of the picture, so
/// every level is lifted in fixed point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Fix53(pub i16);

/// Fixed samples to one level of the samples coded.
pub(crate) const UNIT: u32 = 32;

/// Deepest samples that leave room for the unit.
pub(crate) const DEPTH: u8 = 8;

/// Levels that are lifted in fixed point, counted from the last. They hold fifteen
/// sixteenths of the samples; each one more adds its rounding to every level after it.
pub(crate) const LEVELS: usize = 2;

/// `b` with the scaling of synthesis and the unit in its step.
pub(super) fn fold(b: BlockDecode, band: &Band) -> BlockDecode {
    let mut b = super::image::folded::<Fix>(b, band);
    b.delta *= UNIT as f64;
    b
}

pub(crate) const fn q15(x: f64) -> i16 {
    (x * 32768.0 + if x < 0.0 { -0.5 } else { 0.5 }) as i16
}

/// What each lifting step multiplies by, in units of 2^-15: the neighbour sum in the first
/// two, the sum of the halved neighbours in the third, and in the last the sum again, which
/// is added whole as well.
const STEP: [i16; 4] = [
    q15(-DELTA),
    q15(-GAMMA),
    q15(-2.0 * BETA),
    q15(-ALPHA - 1.0),
];

/// What a low row gains on its way up a level, less one.
const GAIN: i16 = q15(K * K - 1.0);

/// `a * c / 2^15`, rounded half up.
#[inline(always)]
pub(crate) fn mulhrs(a: i16, c: i16) -> i16 {
    ((((a as i32 * c as i32) >> 14) + 1) >> 1) as i16
}

/// The lifting steps of a kernel on 16-bit samples: each adds to a sample what it takes
/// from the sample's two neighbours, which is nothing where both are zero.
pub(crate) trait Steps {
    /// Step `s` of one sample from its two neighbours.
    fn one(s: usize, x: i16, a: i16, b: i16) -> i16;

    /// What step `S` takes from two neighbours, 16 samples a vector.
    ///
    /// # Safety
    /// AVX2 is there.
    #[cfg(target_arch = "x86_64")]
    unsafe fn near<const S: usize>(a: __m256i, b: __m256i) -> __m256i;

    /// Samples `x` after step `S` took `t`; `x` itself where `t` is zero.
    ///
    /// # Safety
    /// AVX2 is there.
    #[cfg(target_arch = "x86_64")]
    unsafe fn lifted<const S: usize>(x: __m256i, t: __m256i) -> __m256i;

    /// [`Steps::near`] without AVX2, 8 samples a vector.
    ///
    /// # Safety
    /// SSE4.1 is there.
    #[cfg(target_arch = "x86_64")]
    unsafe fn near128<const S: usize>(a: __m128i, b: __m128i) -> __m128i;

    /// [`Steps::lifted`] without AVX2.
    ///
    /// # Safety
    /// SSE4.1 is there.
    #[cfg(target_arch = "x86_64")]
    unsafe fn lifted128<const S: usize>(x: __m128i, t: __m128i) -> __m128i;

    /// [`Steps::near`] on Arm, 8 samples a vector.
    ///
    /// # Safety
    /// NEON is there.
    #[cfg(target_arch = "aarch64")]
    unsafe fn near<const S: usize>(a: int16x8_t, b: int16x8_t) -> int16x8_t;

    /// [`Steps::lifted`] on Arm.
    ///
    /// # Safety
    /// NEON is there.
    #[cfg(target_arch = "aarch64")]
    unsafe fn lifted<const S: usize>(x: int16x8_t, t: int16x8_t) -> int16x8_t;

    /// [`Steps::near`] in WebAssembly, 8 samples a vector.
    #[cfg(target_feature = "simd128")]
    fn near<const S: usize>(a: v128, b: v128) -> v128;

    /// [`Steps::lifted`] in WebAssembly.
    #[cfg(target_feature = "simd128")]
    fn lifted<const S: usize>(x: v128, t: v128) -> v128;
}

impl Steps for Fix {
    #[inline(always)]
    fn one(s: usize, x: i16, a: i16, b: i16) -> i16 {
        let t = match s {
            2 => (a >> 1) + (b >> 1),
            _ => a.saturating_add(b),
        };
        let x = x.saturating_add(mulhrs(t, STEP[s]));
        match s {
            3 => x.saturating_add(t),
            _ => x,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn near<const S: usize>(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: the caller's.
        unsafe {
            match S {
                2 => _mm256_add_epi16(_mm256_srai_epi16::<1>(a), _mm256_srai_epi16::<1>(b)),
                _ => _mm256_adds_epi16(a, b),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn near128<const S: usize>(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: the caller's.
        unsafe {
            match S {
                2 => _mm_add_epi16(_mm_srai_epi16::<1>(a), _mm_srai_epi16::<1>(b)),
                _ => _mm_adds_epi16(a, b),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn lifted<const S: usize>(x: __m256i, t: __m256i) -> __m256i {
        // SAFETY: the caller's.
        unsafe {
            let v = _mm256_adds_epi16(x, _mm256_mulhrs_epi16(t, _mm256_set1_epi16(STEP[S])));
            match S {
                3 => _mm256_adds_epi16(v, t),
                _ => v,
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn lifted128<const S: usize>(x: __m128i, t: __m128i) -> __m128i {
        // SAFETY: the caller's.
        unsafe {
            let v = _mm_adds_epi16(x, _mm_mulhrs_epi16(t, _mm_set1_epi16(STEP[S])));
            match S {
                3 => _mm_adds_epi16(v, t),
                _ => v,
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn near<const S: usize>(a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: the caller's.
        unsafe {
            match S {
                2 => vaddq_s16(vshrq_n_s16::<1>(a), vshrq_n_s16::<1>(b)),
                _ => vqaddq_s16(a, b),
            }
        }
    }

    // The rounding multiply is [`mulhrs`] wherever one factor is not the lowest number
    // there is, and no step's multiplier is; added to `x` in one instruction where there is
    // one, it rounds and saturates as the two would.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn lifted<const S: usize>(x: int16x8_t, t: int16x8_t) -> int16x8_t {
        // SAFETY: the caller's.
        unsafe {
            #[cfg(target_feature = "rdm")]
            let v = vqrdmlahq_s16(x, t, vdupq_n_s16(STEP[S]));
            #[cfg(not(target_feature = "rdm"))]
            let v = vqaddq_s16(x, vqrdmulhq_s16(t, vdupq_n_s16(STEP[S])));
            match S {
                3 => vqaddq_s16(v, t),
                _ => v,
            }
        }
    }

    #[cfg(target_feature = "simd128")]
    #[inline(always)]
    fn near<const S: usize>(a: v128, b: v128) -> v128 {
        match S {
            2 => i16x8_add(i16x8_shr(a, 1), i16x8_shr(b, 1)),
            _ => i16x8_add_sat(a, b),
        }
    }

    // As on Arm, the rounding multiply is [`mulhrs`] for every multiplier a step has.
    #[cfg(target_feature = "simd128")]
    #[inline(always)]
    fn lifted<const S: usize>(x: v128, t: v128) -> v128 {
        let v = i16x8_add_sat(x, i16x8_q15mulr_sat(t, i16x8_splat(STEP[S])));
        match S {
            3 => i16x8_add_sat(v, t),
            _ => v,
        }
    }
}

/// The reversible 5/3 steps, on sums that wrap.
impl Steps for i16 {
    #[inline(always)]
    fn one(s: usize, x: i16, a: i16, b: i16) -> i16 {
        match s {
            0 => x.wrapping_sub(a.wrapping_add(b).wrapping_add(2) >> 2),
            _ => x.wrapping_add(a.wrapping_add(b) >> 1),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn near<const S: usize>(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: the caller's.
        unsafe {
            let t = _mm256_add_epi16(a, b);
            match S {
                0 => _mm256_srai_epi16::<2>(_mm256_add_epi16(t, _mm256_set1_epi16(2))),
                _ => _mm256_srai_epi16::<1>(t),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn near128<const S: usize>(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: the caller's.
        unsafe {
            let t = _mm_add_epi16(a, b);
            match S {
                0 => _mm_srai_epi16::<2>(_mm_add_epi16(t, _mm_set1_epi16(2))),
                _ => _mm_srai_epi16::<1>(t),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn lifted<const S: usize>(x: __m256i, t: __m256i) -> __m256i {
        // SAFETY: the caller's.
        unsafe {
            match S {
                0 => _mm256_sub_epi16(x, t),
                _ => _mm256_add_epi16(x, t),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn lifted128<const S: usize>(x: __m128i, t: __m128i) -> __m128i {
        // SAFETY: the caller's.
        unsafe {
            match S {
                0 => _mm_sub_epi16(x, t),
                _ => _mm_add_epi16(x, t),
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn near<const S: usize>(a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: the caller's.
        unsafe {
            let t = vaddq_s16(a, b);
            match S {
                0 => vshrq_n_s16::<2>(vaddq_s16(t, vdupq_n_s16(2))),
                _ => vshrq_n_s16::<1>(t),
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn lifted<const S: usize>(x: int16x8_t, t: int16x8_t) -> int16x8_t {
        // SAFETY: the caller's.
        unsafe {
            match S {
                0 => vsubq_s16(x, t),
                _ => vaddq_s16(x, t),
            }
        }
    }

    #[cfg(target_feature = "simd128")]
    #[inline(always)]
    fn near<const S: usize>(a: v128, b: v128) -> v128 {
        let t = i16x8_add(a, b);
        match S {
            0 => i16x8_shr(i16x8_add(t, i16x8_splat(2)), 2),
            _ => i16x8_shr(t, 1),
        }
    }

    #[cfg(target_feature = "simd128")]
    #[inline(always)]
    fn lifted<const S: usize>(x: v128, t: v128) -> v128 {
        match S {
            0 => i16x8_sub(x, t),
            _ => i16x8_add(x, t),
        }
    }
}

/// The irreversible 5/3 steps. Neighbour sums are halved as they are formed, so they never
/// saturate: the second step adds half the sum rounded half up, the first takes away a
/// quarter of it, from the halved sum rounded down and then halved again rounding half up.
impl Steps for Fix53 {
    #[inline(always)]
    fn one(s: usize, x: i16, a: i16, b: i16) -> i16 {
        let t = a as i32 + b as i32;
        match s {
            0 => x.saturating_sub((((t >> 1) + 1) >> 1) as i16),
            _ => x.saturating_add(((t + 1) >> 1) as i16),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn near<const S: usize>(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: the caller's.
        unsafe {
            let half = _mm256_srai_epi16::<1>(_mm256_xor_si256(a, b));
            match S {
                0 => {
                    let t = _mm256_add_epi16(_mm256_and_si256(a, b), half);
                    let odd = _mm256_and_si256(t, _mm256_set1_epi16(1));
                    _mm256_add_epi16(_mm256_srai_epi16::<1>(t), odd)
                }
                _ => _mm256_sub_epi16(_mm256_or_si256(a, b), half),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn near128<const S: usize>(a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: the caller's.
        unsafe {
            let half = _mm_srai_epi16::<1>(_mm_xor_si128(a, b));
            match S {
                0 => {
                    let t = _mm_add_epi16(_mm_and_si128(a, b), half);
                    let odd = _mm_and_si128(t, _mm_set1_epi16(1));
                    _mm_add_epi16(_mm_srai_epi16::<1>(t), odd)
                }
                _ => _mm_sub_epi16(_mm_or_si128(a, b), half),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn lifted<const S: usize>(x: __m256i, t: __m256i) -> __m256i {
        // SAFETY: the caller's.
        unsafe {
            match S {
                0 => _mm256_subs_epi16(x, t),
                _ => _mm256_adds_epi16(x, t),
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn lifted128<const S: usize>(x: __m128i, t: __m128i) -> __m128i {
        // SAFETY: the caller's.
        unsafe {
            match S {
                0 => _mm_subs_epi16(x, t),
                _ => _mm_adds_epi16(x, t),
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn near<const S: usize>(a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: the caller's.
        unsafe {
            match S {
                0 => vrshrq_n_s16::<1>(vhaddq_s16(a, b)),
                _ => vrhaddq_s16(a, b),
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn lifted<const S: usize>(x: int16x8_t, t: int16x8_t) -> int16x8_t {
        // SAFETY: the caller's.
        unsafe {
            match S {
                0 => vqsubq_s16(x, t),
                _ => vqaddq_s16(x, t),
            }
        }
    }

    #[cfg(target_feature = "simd128")]
    #[inline(always)]
    fn near<const S: usize>(a: v128, b: v128) -> v128 {
        let half = i16x8_shr(v128_xor(a, b), 1);
        match S {
            0 => {
                let t = i16x8_add(v128_and(a, b), half);
                i16x8_add(i16x8_shr(t, 1), v128_and(t, i16x8_splat(1)))
            }
            _ => i16x8_sub(v128_or(a, b), half),
        }
    }

    #[cfg(target_feature = "simd128")]
    #[inline(always)]
    fn lifted<const S: usize>(x: v128, t: v128) -> v128 {
        match S {
            0 => i16x8_sub_sat(x, t),
            _ => i16x8_add_sat(x, t),
        }
    }
}

pub(crate) fn raw(x: &[Fix]) -> &[i16] {
    // SAFETY: `Fix` is an `i16` and nothing else.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
}

pub(crate) fn raw_mut(x: &mut [Fix]) -> &mut [i16] {
    // SAFETY: `Fix` is an `i16` and nothing else.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), x.len()) }
}

/// Whether the vector kernels of [`wide`] run here.
#[inline(always)]
pub(crate) fn vectors() -> bool {
    // WebAssembly has no asking: a build for its vector unit runs nowhere else.
    cfg!(target_feature = "simd128") || super::simd::vectors() || super::simd::narrow()
}

/// Lifting step `s` of `x` from `a` and `b`, as far as the shortest of them goes.
#[inline(always)]
pub(crate) fn step<K: Steps>(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) {
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    ))]
    let done = match vectors() {
        // SAFETY: `vectors` has seen to it that the unit `wide` is built for is there.
        true => unsafe { wide::step::<K>(s, x, a, b) },
        false => 0,
    };
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    )))]
    let done = 0;
    for ((x, &a), &b) in x[done..].iter_mut().zip(&a[done..]).zip(&b[done..]) {
        *x = K::one(s, *x, a, b);
    }
}

/// Lifting step `s` along a line: `a[j]` from `b[j + o - 1]` and `b[j + o]`, with the ends of
/// `b` repeated past them.
#[inline(always)]
pub(crate) fn along<K: Steps>(s: usize, a: &mut [i16], b: &[i16], o: usize) {
    let (na, nb) = (a.len(), b.len());
    let cl = |i: isize| i.clamp(0, nb as isize - 1) as usize;
    let start = (1 - o).min(na);
    let end = (nb - o).clamp(start, na);
    for j in (0..start).chain(end..na) {
        let (p, q) = (
            b[cl(j as isize + o as isize - 1)],
            b[cl(j as isize + o as isize)],
        );
        a[j] = K::one(s, a[j], p, q);
    }
    let lo = start + o - 1;
    step::<K>(
        s,
        &mut a[start..end],
        &b[lo..lo + end - start],
        &b[lo + 1..lo + 1 + end - start],
    );
}

/// [`Fast::sweep`] of rows of 16-bit samples of type `T` through the steps of `K`.
///
/// # Safety
/// As [`Fast::sweep`], and `T` is 16 bits of sample and nothing else.
#[inline(always)]
pub(crate) unsafe fn sweep<K: Steps, T>(ops: &[Op<T>], n: usize) {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    ))]
    if vectors()
        && let Some((units, m, first)) = units(ops)
    {
        // SAFETY: as below, the units being the ops in an order that reads and writes
        // every row as theirs does.
        let done = unsafe { wide::units::<K>(&units[..m], first, n) };
        for i in done..n {
            for u in &units[..m] {
                // SAFETY: the caller's.
                unsafe {
                    let p = u.map(|p| if p.is_null() { p } else { p.add(i) });
                    *p[0] = K::one(first, *p[0], *p[1], *p[2]);
                    let (mut before, mut at) = (p[0], p[1]);
                    for s in first + 1..4 {
                        let next = p[s - first + 2];
                        *at = K::one(s, *at, *next, *before);
                        (before, at) = (at, next);
                    }
                }
            }
        }
        return;
    }
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    ))]
    let done = match vectors() {
        // SAFETY: `vectors` has seen to it that the unit `wide` is built for is there, and
        // the rest is the caller's.
        true => unsafe { wide::sweep::<K, T>(ops, n) },
        false => 0,
    };
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    )))]
    let done = 0;
    for &(s, x, a, b) in ops {
        let (x, a, b) = (x.cast::<i16>(), a.cast::<i16>(), b.cast::<i16>());
        for i in done..n {
            // SAFETY: the caller's.
            unsafe { *x.add(i) = K::one(s, *x.add(i), *a.add(i), *b.add(i)) };
        }
    }
}

/// Rows of one unit of the lifting steps from `first` on: the first step's row and its two
/// neighbours, the first of them being the next step's row; then each later step's other
/// neighbour, which is the row of the step after it.
#[cfg_attr(
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    )),
    allow(dead_code)
)]
pub(crate) type Unit = [*mut i16; 6];

/// `ops` as units of the steps from one on to the last, when they are: as many of each step,
/// the steps in turn, and each step's row a neighbour of the next step's, which takes the row
/// the step before updated as its other neighbour. Taken a unit at a time they must read and
/// write every row in the order they do a step at a time, which rows mirrored at an edge may
/// break. Returns the units, their count and the first step.
#[cfg_attr(
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    )),
    allow(dead_code)
)]
pub(crate) fn units<T>(ops: &[Op<T>]) -> Option<([Unit; 4], usize, usize)> {
    let first = ops.first()?.0;
    let steps = 4 - first;
    let m = ops.len() / steps;
    if steps < 3 || m == 0 || m > 4 || ops.len() != steps * m {
        return None;
    }
    let r = |p: *const T| p.cast::<i16>().cast_mut();
    let other = |op: &Op<T>, known: *mut i16| match (r(op.2), r(op.3)) {
        (p, q) if p == known => Some(q),
        (p, q) if q == known => Some(p),
        _ => None,
    };
    let mut units = [[std::ptr::null_mut(); 6]; 4];
    for (i, u) in units.iter_mut().enumerate().take(m) {
        let o: [Op<T>; 4] = std::array::from_fn(|k| ops[(k % steps) * m + i]);
        let o = &o[..steps];
        if o.iter().enumerate().any(|(k, op)| op.0 != first + k) {
            return None;
        }
        let (x, mut a, mut b) = (r(o[0].1), r(o[0].2), r(o[0].3));
        if r(o[1].1) == b {
            std::mem::swap(&mut a, &mut b);
        }
        if r(o[1].1) != a {
            return None;
        }
        u[..3].copy_from_slice(&[x, a, b]);
        // Each step's row is the neighbour of the one before other than the row before that.
        let (mut prev, mut row) = (x, a);
        for (k, op) in o.iter().enumerate().skip(1) {
            let next = other(op, prev)?;
            if k + 1 < steps && r(o[k + 1].1) != next {
                return None;
            }
            u[2 + k] = next;
            (prev, row) = (row, next);
        }
        let _ = row;
    }
    // Ops taken in unit order that the step order has the other way round must not share a
    // row one of them writes.
    let order: [usize; 16] = std::array::from_fn(|f| (f % steps) * m + f / steps);
    let order = &order[..ops.len()];
    let rows = |k: usize| [ops[k].1.cast_const(), ops[k].2, ops[k].3];
    for (f, &u) in order.iter().enumerate() {
        for &w in &order[f + 1..] {
            if w < u {
                let (ru, rw) = (rows(u), rows(w));
                if rw.contains(&ru[0]) || ru.contains(&rw[0]) {
                    return None;
                }
            }
        }
    }
    Some((units, m, first))
}

/// Lifting step `s` of one sample from its two neighbours.
#[inline(always)]
fn one(s: usize, x: i16, a: i16, b: i16) -> i16 {
    <Fix as Steps>::one(s, x, a, b)
}

impl Fast for Fix {
    const STEPS: usize = 4;
    const GAIN: f64 = K * K;

    #[inline(always)]
    fn step(s: usize, x: &mut [Fix], a: &[Fix], b: &[Fix]) {
        step::<Fix>(s, raw_mut(x), raw(a), raw(b))
    }

    #[inline(always)]
    unsafe fn sweep(ops: &[Op<Fix>], n: usize) {
        // SAFETY: the caller's, and `Fix` is an `i16` and nothing else.
        unsafe { sweep::<Fix, Fix>(ops, n) }
    }

    #[inline(always)]
    fn hsynth(lo: &mut [Fix], hi: &mut [Fix], p: usize) {
        Self::hlift(lo, hi, p)
    }

    #[inline(always)]
    fn hlift(lo: &mut [Fix], hi: &mut [Fix], p: usize) {
        along::<Fix>(0, raw_mut(lo), raw(hi), p);
        Self::hlift_flat(lo, hi, p)
    }

    #[inline(always)]
    fn hlift_flat(lo: &mut [Fix], hi: &mut [Fix], p: usize) {
        let (lo, hi) = (raw_mut(lo), raw_mut(hi));
        along::<Fix>(1, hi, lo, 1 - p);
        along::<Fix>(2, lo, hi, p);
        along::<Fix>(3, hi, lo, 1 - p);
    }

    #[inline(always)]
    fn scale(_: bool, _: &mut [Fix]) {}

    fn lone(x: &mut [Fix], high: bool, _: bool) {
        let k = match high {
            false => q15(1.0 / K),
            true => q15(K / 2.0),
        };
        raw_mut(x).iter_mut().for_each(|x| *x = mulhrs(*x, k));
    }

    #[inline(always)]
    fn gain(x: &mut [Fix]) {
        let x = raw_mut(x);
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        ))]
        let done = match vectors() {
            false => 0,
            // SAFETY: `vectors` has seen to it that the unit `wide` is built for is there.
            true => unsafe { wide::gain(x) },
        };
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_feature = "simd128"
        )))]
        let done = 0;
        for x in &mut x[done..] {
            *x = x.saturating_add(mulhrs(*x, GAIN));
        }
    }

    fn vsynth(lo: &mut [Fix], hi: &mut [Fix], w: usize, p: usize) {
        for s in 0..4 {
            let f = |x: Fix, a: Fix, b: Fix| Fix(one(s, x.0, a.0, b.0));
            match s % 2 {
                0 => vlift(lo, hi, w, p, f),
                _ => vlift(hi, lo, w, 1 - p, f),
            }
        }
    }

    #[inline(always)]
    fn vsynth_rows(lo: &mut [&mut [Fix]], hi: &mut [&mut [Fix]], p: usize) {
        for k in -2..=lo.len().max(hi.len()) as isize + 2 {
            vrow(0, lo, hi, k + 1, p);
            vrow(1, hi, lo, k, 1 - p);
            vrow(2, lo, hi, k - 1, p);
            vrow(3, hi, lo, k - 2, 1 - p);
        }
    }
}

/// `x` as the 16-bit words they are.
pub(crate) fn words53(x: &[Fix53]) -> &[i16] {
    // SAFETY: `Fix53` is an `i16` and nothing else.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len()) }
}

/// [`words53`] to change.
pub(crate) fn words53_mut(x: &mut [Fix53]) -> &mut [i16] {
    // SAFETY: `Fix53` is an `i16` and nothing else.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), x.len()) }
}

impl Fast for Fix53 {
    const STEPS: usize = 2;

    #[inline(always)]
    fn step(s: usize, x: &mut [Fix53], a: &[Fix53], b: &[Fix53]) {
        step::<Fix53>(s, words53_mut(x), words53(a), words53(b))
    }

    #[inline(always)]
    unsafe fn sweep(ops: &[Op<Fix53>], n: usize) {
        // SAFETY: the caller's, and `Fix53` is an `i16` and nothing else.
        unsafe { sweep::<Fix53, Fix53>(ops, n) }
    }

    #[inline(always)]
    fn hsynth(lo: &mut [Fix53], hi: &mut [Fix53], p: usize) {
        let (lo, hi) = (words53_mut(lo), words53_mut(hi));
        along::<Fix53>(0, lo, hi, p);
        along::<Fix53>(1, hi, lo, 1 - p);
    }

    #[inline(always)]
    fn scale(_: bool, _: &mut [Fix53]) {}

    fn lone(x: &mut [Fix53], high: bool, _: bool) {
        if high {
            words53_mut(x)
                .iter_mut()
                .for_each(|x| *x = ((*x as i32 + 1) >> 1) as i16);
        }
    }

    fn vsynth(lo: &mut [Fix53], hi: &mut [Fix53], w: usize, p: usize) {
        let f = |s: usize| move |x: Fix53, a: Fix53, b: Fix53| Fix53(Fix53::one(s, x.0, a.0, b.0));
        vlift(lo, hi, w, p, f(0));
        vlift(hi, lo, w, 1 - p, f(1));
    }

    #[inline(always)]
    fn vsynth_rows(lo: &mut [&mut [Fix53]], hi: &mut [&mut [Fix53]], p: usize) {
        for k in 0..=lo.len().max(hi.len()) as isize {
            vrow(0, lo, hi, k, p);
            vrow(1, hi, lo, k - 1, 1 - p);
        }
    }
}

/// The kernels of [`broad`] where the processor has AVX2 and of [`thin`] where it has not.
#[cfg(target_arch = "x86_64")]
pub(crate) mod wide {
    use super::{Op, Steps, Unit, broad, thin};
    use crate::decode::simd::narrow;

    /// # Safety
    /// [`super::vectors`] is true.
    #[inline(always)]
    pub(super) unsafe fn step<K: Steps>(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) -> usize {
        // SAFETY: the caller's: the unit of whichever is called is there.
        unsafe {
            match narrow() {
                true => thin::step::<K>(s, x, a, b),
                false => broad::step::<K>(s, x, a, b),
            }
        }
    }

    /// # Safety
    /// As the kernels', and [`super::vectors`] is true.
    #[inline(always)]
    pub(super) unsafe fn units<K: Steps>(units: &[Unit], first: usize, n: usize) -> usize {
        // SAFETY: the caller's.
        unsafe {
            match narrow() {
                true => thin::units::<K>(units, first, n),
                false => broad::units::<K>(units, first, n),
            }
        }
    }

    /// # Safety
    /// As the kernels', and [`super::vectors`] is true.
    #[inline(always)]
    pub(super) unsafe fn sweep<K: Steps, T>(ops: &[Op<T>], n: usize) -> usize {
        // SAFETY: the caller's.
        unsafe {
            match narrow() {
                true => thin::sweep::<K, T>(ops, n),
                false => broad::sweep::<K, T>(ops, n),
            }
        }
    }

    /// # Safety
    /// [`super::vectors`] is true.
    #[inline(always)]
    pub(super) unsafe fn gain(x: &mut [i16]) -> usize {
        // SAFETY: the caller's.
        unsafe {
            match narrow() {
                true => thin::gain(x),
                false => broad::gain(x),
            }
        }
    }

    /// # Safety
    /// As the kernels', and [`super::vectors`] is true.
    #[inline(always)]
    pub(crate) unsafe fn interleave(d: *mut i16, l: &[i16], h: &[i16]) -> usize {
        // SAFETY: the caller's.
        unsafe {
            match narrow() {
                true => thin::interleave(d, l, h),
                false => broad::interleave(d, l, h),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod broad {
    use super::{GAIN, Op, Steps};
    use std::arch::x86_64::*;

    /// Lifting step `S` of `n` samples, a multiple of 16, at `x` from those at `a` and `b`.
    ///
    /// # Safety
    /// The three are good for `n` samples, and `x` overlaps neither of the others.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn span<K: Steps, const S: usize>(x: *mut i16, a: *const i16, b: *const i16, n: usize) {
        let mut i = 0;
        while i < n {
            // SAFETY: the caller's, for 16 samples of each.
            unsafe {
                let t = K::near::<S>(
                    _mm256_loadu_si256(a.add(i).cast()),
                    _mm256_loadu_si256(b.add(i).cast()),
                );
                let x = x.add(i).cast();
                _mm256_storeu_si256(x, K::lifted::<S>(_mm256_loadu_si256(x), t));
            }
            i += 16;
        }
    }

    /// Runs of 64 samples that go unprobed after one that was not all zero.
    const REST: u8 = 7;

    /// Lifting step `S` of 64 samples at `x`; with `probe`, nothing where the step takes
    /// nothing from the neighbours all along, which leaves `x` as it is. Returns whether
    /// that was so.
    ///
    /// # Safety
    /// As [`span`], for 64 samples.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn run<K: Steps, const S: usize>(
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        probe: bool,
    ) -> bool {
        // SAFETY: the caller's, for four vectors of each.
        unsafe {
            let t: [__m256i; 4] = std::array::from_fn(|k| {
                K::near::<S>(
                    _mm256_loadu_si256(a.add(16 * k).cast()),
                    _mm256_loadu_si256(b.add(16 * k).cast()),
                )
            });
            if probe {
                let all = _mm256_or_si256(_mm256_or_si256(t[0], t[1]), _mm256_or_si256(t[2], t[3]));
                if _mm256_testz_si256(all, all) != 0 {
                    return true;
                }
            }
            for (k, &t) in t.iter().enumerate() {
                let x = x.add(16 * k).cast();
                _mm256_storeu_si256(x, K::lifted::<S>(_mm256_loadu_si256(x), t));
            }
        }
        false
    }

    /// [`run`] of step `s`, probing when `rest` has run out and resting after a run that
    /// had something in it: empty stretches are probed all along, full ones now and then.
    ///
    /// # Safety
    /// As [`run`].
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn probed<K: Steps>(s: usize, x: *mut i16, a: *const i16, b: *const i16, rest: &mut u8) {
        let probe = *rest == 0;
        // SAFETY: the caller's.
        let empty = unsafe {
            match s {
                0 => run::<K, 0>(x, a, b, probe),
                1 => run::<K, 1>(x, a, b, probe),
                2 => run::<K, 2>(x, a, b, probe),
                _ => run::<K, 3>(x, a, b, probe),
            }
        };
        *rest = match (probe, empty) {
            (true, true) => 0,
            (true, false) => REST,
            _ => *rest - 1,
        };
    }

    /// [`span`] of step `s`.
    ///
    /// # Safety
    /// As [`span`].
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn any<K: Steps>(s: usize, x: *mut i16, a: *const i16, b: *const i16, n: usize) {
        // SAFETY: the caller's.
        unsafe {
            match s {
                0 => span::<K, 0>(x, a, b, n),
                1 => span::<K, 1>(x, a, b, n),
                2 => span::<K, 2>(x, a, b, n),
                _ => span::<K, 3>(x, a, b, n),
            }
        }
    }

    /// Lifting step `S` of samples `done..n` of rows `n` long, done with the vector that
    /// ends the rows: its lanes before `done` are left as they are.
    ///
    /// # Safety
    /// As [`span`] for `n` samples, of which there are 16 or more, fewer than 16 from `done`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn last<K: Steps, const S: usize>(
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        done: usize,
        n: usize,
    ) {
        const LANES: [i16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let at = n - 16;
        // SAFETY: the caller's, for the last 16 samples of each row.
        unsafe {
            let lanes = _mm256_loadu_si256(LANES.as_ptr().cast());
            let old = _mm256_cmpgt_epi16(_mm256_set1_epi16((done - at) as i16), lanes);
            let t = K::near::<S>(
                _mm256_loadu_si256(a.add(at).cast()),
                _mm256_loadu_si256(b.add(at).cast()),
            );
            let x = x.add(at).cast();
            let was = _mm256_loadu_si256(x);
            _mm256_storeu_si256(x, _mm256_blendv_epi8(K::lifted::<S>(was, t), was, old));
        }
    }

    /// [`last`] of step `s` where the rows hold a vector; returns the samples then done.
    ///
    /// # Safety
    /// As [`span`] for `n` samples, fewer than 16 of them from `done`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn ends<K: Steps>(
        s: usize,
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        done: usize,
        n: usize,
    ) -> usize {
        if n < 16 || done == n {
            return done;
        }
        // SAFETY: the caller's.
        unsafe {
            match s {
                0 => last::<K, 0>(x, a, b, done, n),
                1 => last::<K, 1>(x, a, b, done, n),
                2 => last::<K, 2>(x, a, b, done, n),
                _ => last::<K, 3>(x, a, b, done, n),
            }
        }
        n
    }

    /// [`Steps::one`] over three slices of one length, all of it when they hold a vector;
    /// returns the samples done.
    #[target_feature(enable = "avx2")]
    pub(super) fn step<K: Steps>(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) -> usize {
        let all = x.len().min(a.len()).min(b.len());
        let n = all / 16 * 16;
        let (x, a, b) = (x.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let (mut i, mut rest) = (0, 0);
        // SAFETY: `all` samples are in each slice, and `x` is borrowed apart from the others.
        unsafe {
            while i + 64 <= n {
                probed::<K>(s, x.add(i), a.add(i), b.add(i), &mut rest);
                i += 64;
            }
            any::<K>(s, x.add(i), a.add(i), b.add(i), n - i);
            ends::<K>(s, x, a, b, n, all)
        }
    }

    /// The steps of each unit over rows of `n` samples, as the Arm kernel of that name;
    /// returns the samples done, the whole vectors.
    ///
    /// # Safety
    /// As [`super::sweep`] for the ops the units are made of.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn units<K: Steps>(units: &[super::Unit], first: usize, n: usize) -> usize {
        let done = n / 16 * 16;
        let ld = |p: *const i16| unsafe { _mm256_loadu_si256(p.cast()) };
        let st = |p: *mut i16, v: __m256i| unsafe { _mm256_storeu_si256(p.cast(), v) };
        for at in (0..done).step_by(256) {
            let end = done.min(at + 256);
            for u in units {
                let mut i = at;
                while i < end {
                    // SAFETY: the caller's: every row holds `n` samples.
                    unsafe {
                        let row = |k: usize| u[k].add(i);
                        let (a, b) = (ld(row(1)), ld(row(2)));
                        if first == 0 {
                            let x = K::lifted::<0>(ld(row(0)), K::near::<0>(a, b));
                            st(row(0), x);
                            let p = ld(row(3));
                            let a = K::lifted::<1>(a, K::near::<1>(p, x));
                            st(row(1), a);
                            let q = ld(row(4));
                            let p = K::lifted::<2>(p, K::near::<2>(q, a));
                            st(row(3), p);
                            let r = ld(row(5));
                            st(row(4), K::lifted::<3>(q, K::near::<3>(r, p)));
                        } else {
                            let x = K::lifted::<1>(ld(row(0)), K::near::<1>(a, b));
                            st(row(0), x);
                            let p = ld(row(3));
                            let a = K::lifted::<2>(a, K::near::<2>(p, x));
                            st(row(1), a);
                            let q = ld(row(4));
                            st(row(3), K::lifted::<3>(p, K::near::<3>(q, a)));
                        }
                    }
                    i += 16;
                }
            }
        }
        done
    }

    /// [`super::sweep`] over rows of `n` samples, runs of 64 at a time, all of them when
    /// the rows hold a vector; returns the samples done.
    ///
    /// # Safety
    /// As [`super::sweep`].
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sweep<K: Steps, T>(ops: &[Op<T>], n: usize) -> usize {
        let mut rest = [0u8; 32];
        let mut i = 0;
        while i + 64 <= n {
            for (&(s, x, a, b), rest) in ops.iter().zip(&mut rest) {
                // SAFETY: 64 samples from `i` are within every row.
                unsafe { probed::<K>(s, x.add(i).cast(), a.add(i).cast(), b.add(i).cast(), rest) };
            }
            i += 64;
        }
        let rest = (n - i) / 16 * 16;
        let mut done = i + rest;
        for &(s, x, a, b) in ops {
            // SAFETY: `rest` samples from `i` are within every row, and no step's row is one
            // of its neighbours.
            unsafe {
                let (x, a, b) = (x.cast::<i16>(), a.cast::<i16>(), b.cast::<i16>());
                any::<K>(s, x.add(i), a.add(i), b.add(i), rest);
                done = ends::<K>(s, x, a, b, i + rest, n);
            }
        }
        done
    }

    /// `x` times what a low row gains on its way up a level, over whole vectors; returns the
    /// samples done.
    #[target_feature(enable = "avx2")]
    pub(super) fn gain(x: &mut [i16]) -> usize {
        let g = _mm256_set1_epi16(GAIN);
        let (xs, _) = x.as_chunks_mut::<16>();
        for x in xs.iter_mut() {
            // SAFETY: a chunk of 16 samples.
            unsafe {
                let v = _mm256_loadu_si256(x.as_ptr().cast());
                let v = _mm256_adds_epi16(v, _mm256_mulhrs_epi16(v, g));
                _mm256_storeu_si256(x.as_mut_ptr().cast(), v);
            }
        }
        xs.len() * 16
    }

    /// Low and high samples of 16 bits by turns into `d`, 16 of each a step; returns how
    /// many of each it took.
    ///
    /// # Safety
    /// `d` is good for twice as many samples as the shorter of `l` and `h` holds.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn interleave(d: *mut i16, l: &[i16], h: &[i16]) -> usize {
        let n = l.len().min(h.len()) / 16 * 16;
        let mut i = 0;
        while i < n {
            // SAFETY: 16 samples from `i` are in `l` and `h`, and 32 from `2 * i` in `d`.
            unsafe {
                let (a, b) = (
                    _mm256_loadu_si256(l.as_ptr().add(i).cast()),
                    _mm256_loadu_si256(h.as_ptr().add(i).cast()),
                );
                let (lo, hi) = (_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b));
                let d = d.add(2 * i);
                _mm256_storeu_si256(d.cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
                _mm256_storeu_si256(d.add(16).cast(), _mm256_permute2x128_si256::<0x31>(lo, hi));
            }
            i += 16;
        }
        n
    }
}

/// The kernels of [`broad`] for processors without AVX2, 8 samples a vector.
#[cfg(target_arch = "x86_64")]
mod thin {
    use super::{GAIN, Op, Steps};
    use std::arch::x86_64::*;

    /// Lifting step `S` of `n` samples, a multiple of 8, at `x` from those at `a` and `b`.
    ///
    /// # Safety
    /// The three are good for `n` samples, and `x` overlaps neither of the others.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn span<K: Steps, const S: usize>(x: *mut i16, a: *const i16, b: *const i16, n: usize) {
        let mut i = 0;
        while i < n {
            // SAFETY: the caller's, for 8 samples of each.
            unsafe {
                let t = K::near128::<S>(
                    _mm_loadu_si128(a.add(i).cast()),
                    _mm_loadu_si128(b.add(i).cast()),
                );
                let x = x.add(i);
                _mm_storeu_si128(x.cast(), K::lifted128::<S>(_mm_loadu_si128(x.cast()), t));
            }
            i += 8;
        }
    }

    /// Runs of 64 samples that go unprobed after one that was not all zero.
    const REST: u8 = 7;

    /// Lifting step `S` of 64 samples at `x`; with `probe`, nothing where the step takes
    /// nothing from the neighbours all along, which leaves `x` as it is. Returns whether
    /// that was so.
    ///
    /// # Safety
    /// As [`span`], for 64 samples.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn run<K: Steps, const S: usize>(
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        probe: bool,
    ) -> bool {
        // SAFETY: the caller's, for eight vectors of each.
        unsafe {
            let t: [__m128i; 8] = std::array::from_fn(|k| {
                K::near128::<S>(
                    _mm_loadu_si128(a.add(8 * k).cast()),
                    _mm_loadu_si128(b.add(8 * k).cast()),
                )
            });
            if probe {
                let all = t
                    .iter()
                    .fold(_mm_setzero_si128(), |all, &t| _mm_or_si128(all, t));
                if _mm_testz_si128(all, all) != 0 {
                    return true;
                }
            }
            for (k, &t) in t.iter().enumerate() {
                let x = x.add(8 * k);
                _mm_storeu_si128(x.cast(), K::lifted128::<S>(_mm_loadu_si128(x.cast()), t));
            }
        }
        false
    }

    /// [`run`] of step `s`, probing when `rest` has run out and resting after a run that
    /// had something in it: empty stretches are probed all along, full ones now and then.
    ///
    /// # Safety
    /// As [`run`].
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn probed<K: Steps>(s: usize, x: *mut i16, a: *const i16, b: *const i16, rest: &mut u8) {
        let probe = *rest == 0;
        // SAFETY: the caller's.
        let empty = unsafe {
            match s {
                0 => run::<K, 0>(x, a, b, probe),
                1 => run::<K, 1>(x, a, b, probe),
                2 => run::<K, 2>(x, a, b, probe),
                _ => run::<K, 3>(x, a, b, probe),
            }
        };
        *rest = match (probe, empty) {
            (true, true) => 0,
            (true, false) => REST,
            _ => *rest - 1,
        };
    }

    /// [`span`] of step `s`.
    ///
    /// # Safety
    /// As [`span`].
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn any<K: Steps>(s: usize, x: *mut i16, a: *const i16, b: *const i16, n: usize) {
        // SAFETY: the caller's.
        unsafe {
            match s {
                0 => span::<K, 0>(x, a, b, n),
                1 => span::<K, 1>(x, a, b, n),
                2 => span::<K, 2>(x, a, b, n),
                _ => span::<K, 3>(x, a, b, n),
            }
        }
    }

    /// Lifting step `S` of samples `done..n` of rows `n` long, done with the vector that
    /// ends the rows: its lanes before `done` are left as they are.
    ///
    /// # Safety
    /// As [`span`] for `n` samples, of which there are 8 or more, fewer than 8 from `done`.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn last<K: Steps, const S: usize>(
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        done: usize,
        n: usize,
    ) {
        const LANES: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let at = n - 8;
        // SAFETY: the caller's, for the last 8 samples of each row.
        unsafe {
            let old = _mm_cmpgt_epi16(
                _mm_set1_epi16((done - at) as i16),
                _mm_loadu_si128(LANES.as_ptr().cast()),
            );
            let t = K::near128::<S>(
                _mm_loadu_si128(a.add(at).cast()),
                _mm_loadu_si128(b.add(at).cast()),
            );
            let x = x.add(at);
            let was = _mm_loadu_si128(x.cast());
            _mm_storeu_si128(
                x.cast(),
                _mm_blendv_epi8(K::lifted128::<S>(was, t), was, old),
            );
        }
    }

    /// [`last`] of step `s` where the rows hold a vector; returns the samples then done.
    ///
    /// # Safety
    /// As [`span`] for `n` samples, fewer than 8 of them from `done`.
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    unsafe fn ends<K: Steps>(
        s: usize,
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        done: usize,
        n: usize,
    ) -> usize {
        if n < 8 || done == n {
            return done;
        }
        // SAFETY: the caller's.
        unsafe {
            match s {
                0 => last::<K, 0>(x, a, b, done, n),
                1 => last::<K, 1>(x, a, b, done, n),
                2 => last::<K, 2>(x, a, b, done, n),
                _ => last::<K, 3>(x, a, b, done, n),
            }
        }
        n
    }

    /// [`Steps::one`] over three slices of one length, all of it when they hold a vector;
    /// returns the samples done.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn step<K: Steps>(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) -> usize {
        let all = x.len().min(a.len()).min(b.len());
        let n = all / 8 * 8;
        let (x, a, b) = (x.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let (mut i, mut rest) = (0, 0);
        // SAFETY: `all` samples are in each slice, and `x` is borrowed apart from the others.
        unsafe {
            while i + 64 <= n {
                probed::<K>(s, x.add(i), a.add(i), b.add(i), &mut rest);
                i += 64;
            }
            any::<K>(s, x.add(i), a.add(i), b.add(i), n - i);
            ends::<K>(s, x, a, b, n, all)
        }
    }

    /// The four steps of each unit over rows of `n` samples, a unit's rows held in
    /// registers from step to step, 256 columns of every unit before the next; returns the
    /// samples done, the whole vectors.
    ///
    /// # Safety
    /// As [`super::sweep`] for the ops the units are made of.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) unsafe fn units<K: Steps>(units: &[super::Unit], first: usize, n: usize) -> usize {
        let done = n / 8 * 8;
        for at in (0..done).step_by(256) {
            let end = done.min(at + 256);
            for u in units {
                let mut i = at;
                while i < end {
                    // SAFETY: the caller's: every row holds `n` samples.
                    unsafe {
                        let row = |k: usize| u[k].add(i);
                        let (a, b) = (
                            _mm_loadu_si128(row(1).cast()),
                            _mm_loadu_si128(row(2).cast()),
                        );
                        if first == 0 {
                            let x = K::lifted128::<0>(
                                _mm_loadu_si128(row(0).cast()),
                                K::near128::<0>(a, b),
                            );
                            _mm_storeu_si128(row(0).cast(), x);
                            let p = _mm_loadu_si128(row(3).cast());
                            let a = K::lifted128::<1>(a, K::near128::<1>(p, x));
                            _mm_storeu_si128(row(1).cast(), a);
                            let q = _mm_loadu_si128(row(4).cast());
                            let p = K::lifted128::<2>(p, K::near128::<2>(q, a));
                            _mm_storeu_si128(row(3).cast(), p);
                            let r = _mm_loadu_si128(row(5).cast());
                            _mm_storeu_si128(
                                row(4).cast(),
                                K::lifted128::<3>(q, K::near128::<3>(r, p)),
                            );
                        } else {
                            let x = K::lifted128::<1>(
                                _mm_loadu_si128(row(0).cast()),
                                K::near128::<1>(a, b),
                            );
                            _mm_storeu_si128(row(0).cast(), x);
                            let p = _mm_loadu_si128(row(3).cast());
                            let a = K::lifted128::<2>(a, K::near128::<2>(p, x));
                            _mm_storeu_si128(row(1).cast(), a);
                            let q = _mm_loadu_si128(row(4).cast());
                            _mm_storeu_si128(
                                row(3).cast(),
                                K::lifted128::<3>(p, K::near128::<3>(q, a)),
                            );
                        }
                    }
                    i += 8;
                }
            }
        }
        done
    }

    /// [`super::sweep`] over rows of `n` samples, runs of 64 at a time, all of them when
    /// the rows hold a vector; returns the samples done.
    ///
    /// # Safety
    /// As [`super::sweep`].
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) unsafe fn sweep<K: Steps, T>(ops: &[Op<T>], n: usize) -> usize {
        let mut rest = [0u8; 32];
        let mut i = 0;
        while i + 64 <= n {
            for (&(s, x, a, b), rest) in ops.iter().zip(&mut rest) {
                // SAFETY: 64 samples from `i` are within every row.
                unsafe { probed::<K>(s, x.add(i).cast(), a.add(i).cast(), b.add(i).cast(), rest) };
            }
            i += 64;
        }
        let rest = (n - i) / 8 * 8;
        let mut done = i + rest;
        for &(s, x, a, b) in ops {
            // SAFETY: `rest` samples from `i` are within every row, and no step's row is one
            // of its neighbours.
            unsafe {
                let (x, a, b) = (x.cast::<i16>(), a.cast::<i16>(), b.cast::<i16>());
                any::<K>(s, x.add(i), a.add(i), b.add(i), rest);
                done = ends::<K>(s, x, a, b, i + rest, n);
            }
        }
        done
    }

    /// `x` times what a low row gains on its way up a level, over whole vectors; returns the
    /// samples done.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) fn gain(x: &mut [i16]) -> usize {
        let g = _mm_set1_epi16(GAIN);
        let (xs, _) = x.as_chunks_mut::<8>();
        for x in xs.iter_mut() {
            // SAFETY: a chunk of 8 samples.
            unsafe {
                let v = _mm_loadu_si128(x.as_ptr().cast());
                _mm_storeu_si128(
                    x.as_mut_ptr().cast(),
                    _mm_adds_epi16(v, _mm_mulhrs_epi16(v, g)),
                );
            }
        }
        xs.len() * 8
    }

    /// Low and high samples of 16 bits by turns into `d`, 8 of each a step; returns how
    /// many of each it took.
    ///
    /// # Safety
    /// `d` is good for twice as many samples as the shorter of `l` and `h` holds.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub(super) unsafe fn interleave(d: *mut i16, l: &[i16], h: &[i16]) -> usize {
        let n = l.len().min(h.len()) / 8 * 8;
        let mut i = 0;
        while i < n {
            // SAFETY: 8 samples from `i` are in `l` and `h`, and 16 from `2 * i` in `d`.
            unsafe {
                let (a, b) = (
                    _mm_loadu_si128(l.as_ptr().add(i).cast()),
                    _mm_loadu_si128(h.as_ptr().add(i).cast()),
                );
                let d = d.add(2 * i);
                _mm_storeu_si128(d.cast(), _mm_unpacklo_epi16(a, b));
                _mm_storeu_si128(d.add(8).cast(), _mm_unpackhi_epi16(a, b));
            }
            i += 8;
        }
        n
    }
}

/// The kernels of the x86 `broad` for Arm's vector unit, 8 samples a vector.
#[cfg(target_arch = "aarch64")]
pub(crate) mod wide {
    use super::{GAIN, Op, Steps};
    use std::arch::aarch64::*;

    /// Lifting step `S` of `n` samples, a multiple of 8, at `x` from those at `a` and `b`.
    ///
    /// # Safety
    /// The three are good for `n` samples, and `x` overlaps neither of the others.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn span<K: Steps, const S: usize>(x: *mut i16, a: *const i16, b: *const i16, n: usize) {
        let mut i = 0;
        while i < n {
            // SAFETY: the caller's, for 8 samples of each.
            unsafe {
                let t = K::near::<S>(vld1q_s16(a.add(i)), vld1q_s16(b.add(i)));
                let x = x.add(i);
                vst1q_s16(x, K::lifted::<S>(vld1q_s16(x), t));
            }
            i += 8;
        }
    }

    /// Runs of 64 samples that go unprobed after one that was not all zero.
    const REST: u8 = 7;

    /// Lifting step `S` of 64 samples at `x`; with `probe`, nothing where the step takes
    /// nothing from the neighbours all along, which leaves `x` as it is. Returns whether
    /// that was so.
    ///
    /// # Safety
    /// As [`span`], for 64 samples.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn run<K: Steps, const S: usize>(
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        probe: bool,
    ) -> bool {
        // SAFETY: the caller's, for eight vectors of each.
        unsafe {
            let t: [int16x8_t; 8] = std::array::from_fn(|k| {
                K::near::<S>(vld1q_s16(a.add(8 * k)), vld1q_s16(b.add(8 * k)))
            });
            if probe {
                let all = t.iter().fold(vdupq_n_s16(0), |all, &t| vorrq_s16(all, t));
                if vmaxvq_u16(vreinterpretq_u16_s16(all)) == 0 {
                    return true;
                }
            }
            for (k, &t) in t.iter().enumerate() {
                let x = x.add(8 * k);
                vst1q_s16(x, K::lifted::<S>(vld1q_s16(x), t));
            }
        }
        false
    }

    /// [`run`] of step `s`, probing when `rest` has run out and resting after a run that
    /// had something in it: empty stretches are probed all along, full ones now and then.
    ///
    /// # Safety
    /// As [`run`].
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn probed<K: Steps>(s: usize, x: *mut i16, a: *const i16, b: *const i16, rest: &mut u8) {
        let probe = *rest == 0;
        // SAFETY: the caller's.
        let empty = unsafe {
            match s {
                0 => run::<K, 0>(x, a, b, probe),
                1 => run::<K, 1>(x, a, b, probe),
                2 => run::<K, 2>(x, a, b, probe),
                _ => run::<K, 3>(x, a, b, probe),
            }
        };
        *rest = match (probe, empty) {
            (true, true) => 0,
            (true, false) => REST,
            _ => *rest - 1,
        };
    }

    /// [`span`] of step `s`.
    ///
    /// # Safety
    /// As [`span`].
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn any<K: Steps>(s: usize, x: *mut i16, a: *const i16, b: *const i16, n: usize) {
        // SAFETY: the caller's.
        unsafe {
            match s {
                0 => span::<K, 0>(x, a, b, n),
                1 => span::<K, 1>(x, a, b, n),
                2 => span::<K, 2>(x, a, b, n),
                _ => span::<K, 3>(x, a, b, n),
            }
        }
    }

    /// Lifting step `S` of samples `done..n` of rows `n` long, done with the vector that
    /// ends the rows: its lanes before `done` are left as they are.
    ///
    /// # Safety
    /// As [`span`] for `n` samples, of which there are 8 or more, fewer than 8 from `done`.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn last<K: Steps, const S: usize>(
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        done: usize,
        n: usize,
    ) {
        const LANES: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let at = n - 8;
        // SAFETY: the caller's, for the last 8 samples of each row.
        unsafe {
            let old = vcgtq_s16(vdupq_n_s16((done - at) as i16), vld1q_s16(LANES.as_ptr()));
            let t = K::near::<S>(vld1q_s16(a.add(at)), vld1q_s16(b.add(at)));
            let x = x.add(at);
            let was = vld1q_s16(x);
            vst1q_s16(x, vbslq_s16(old, was, K::lifted::<S>(was, t)));
        }
    }

    /// [`last`] of step `s` where the rows hold a vector; returns the samples then done.
    ///
    /// # Safety
    /// As [`span`] for `n` samples, fewer than 8 of them from `done`.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ends<K: Steps>(
        s: usize,
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        done: usize,
        n: usize,
    ) -> usize {
        if n < 8 || done == n {
            return done;
        }
        // SAFETY: the caller's.
        unsafe {
            match s {
                0 => last::<K, 0>(x, a, b, done, n),
                1 => last::<K, 1>(x, a, b, done, n),
                2 => last::<K, 2>(x, a, b, done, n),
                _ => last::<K, 3>(x, a, b, done, n),
            }
        }
        n
    }

    /// [`Steps::one`] over three slices of one length, all of it when they hold a vector;
    /// returns the samples done.
    #[target_feature(enable = "neon")]
    pub(super) fn step<K: Steps>(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) -> usize {
        let all = x.len().min(a.len()).min(b.len());
        let n = all / 8 * 8;
        let (x, a, b) = (x.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let (mut i, mut rest) = (0, 0);
        // SAFETY: `all` samples are in each slice, and `x` is borrowed apart from the others.
        unsafe {
            while i + 64 <= n {
                probed::<K>(s, x.add(i), a.add(i), b.add(i), &mut rest);
                i += 64;
            }
            any::<K>(s, x.add(i), a.add(i), b.add(i), n - i);
            ends::<K>(s, x, a, b, n, all)
        }
    }

    /// The four steps of each unit over rows of `n` samples, a unit's rows held in
    /// registers from step to step, 256 columns of every unit before the next; returns the
    /// samples done, the whole vectors.
    ///
    /// # Safety
    /// As [`super::sweep`] for the ops the units are made of.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn units<K: Steps>(units: &[super::Unit], first: usize, n: usize) -> usize {
        let done = n / 8 * 8;
        for at in (0..done).step_by(256) {
            let end = done.min(at + 256);
            for u in units {
                let mut i = at;
                while i < end {
                    // SAFETY: the caller's: every row holds `n` samples.
                    unsafe {
                        let row = |k: usize| u[k].add(i);
                        let (a, b) = (vld1q_s16(row(1)), vld1q_s16(row(2)));
                        if first == 0 {
                            let x = K::lifted::<0>(vld1q_s16(row(0)), K::near::<0>(a, b));
                            vst1q_s16(row(0), x);
                            let p = vld1q_s16(row(3));
                            let a = K::lifted::<1>(a, K::near::<1>(p, x));
                            vst1q_s16(row(1), a);
                            let q = vld1q_s16(row(4));
                            let p = K::lifted::<2>(p, K::near::<2>(q, a));
                            vst1q_s16(row(3), p);
                            let r = vld1q_s16(row(5));
                            vst1q_s16(row(4), K::lifted::<3>(q, K::near::<3>(r, p)));
                        } else {
                            let x = K::lifted::<1>(vld1q_s16(row(0)), K::near::<1>(a, b));
                            vst1q_s16(row(0), x);
                            let p = vld1q_s16(row(3));
                            let a = K::lifted::<2>(a, K::near::<2>(p, x));
                            vst1q_s16(row(1), a);
                            let q = vld1q_s16(row(4));
                            vst1q_s16(row(3), K::lifted::<3>(p, K::near::<3>(q, a)));
                        }
                    }
                    i += 8;
                }
            }
        }
        done
    }

    /// [`super::sweep`] over rows of `n` samples, runs of 64 at a time, all of them when
    /// the rows hold a vector; returns the samples done.
    ///
    /// # Safety
    /// As [`super::sweep`].
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sweep<K: Steps, T>(ops: &[Op<T>], n: usize) -> usize {
        let mut rest = [0u8; 32];
        let mut i = 0;
        while i + 64 <= n {
            for (&(s, x, a, b), rest) in ops.iter().zip(&mut rest) {
                // SAFETY: 64 samples from `i` are within every row.
                unsafe { probed::<K>(s, x.add(i).cast(), a.add(i).cast(), b.add(i).cast(), rest) };
            }
            i += 64;
        }
        let rest = (n - i) / 8 * 8;
        let mut done = i + rest;
        for &(s, x, a, b) in ops {
            // SAFETY: `rest` samples from `i` are within every row, and no step's row is one
            // of its neighbours.
            unsafe {
                let (x, a, b) = (x.cast::<i16>(), a.cast::<i16>(), b.cast::<i16>());
                any::<K>(s, x.add(i), a.add(i), b.add(i), rest);
                done = ends::<K>(s, x, a, b, i + rest, n);
            }
        }
        done
    }

    /// `x` times what a low row gains on its way up a level, over whole vectors; returns the
    /// samples done.
    #[target_feature(enable = "neon")]
    pub(super) fn gain(x: &mut [i16]) -> usize {
        let g = vdupq_n_s16(GAIN);
        let (xs, _) = x.as_chunks_mut::<8>();
        for x in xs.iter_mut() {
            // SAFETY: a chunk of 8 samples.
            unsafe {
                let v = vld1q_s16(x.as_ptr());
                vst1q_s16(x.as_mut_ptr(), vqaddq_s16(v, vqrdmulhq_s16(v, g)));
            }
        }
        xs.len() * 8
    }

    /// Low and high samples of 16 bits by turns into `d`, 8 of each a step; returns how
    /// many of each it took.
    ///
    /// # Safety
    /// `d` is good for twice as many samples as the shorter of `l` and `h` holds.
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn interleave(d: *mut i16, l: &[i16], h: &[i16]) -> usize {
        let n = l.len().min(h.len()) / 8 * 8;
        let mut i = 0;
        while i < n {
            // SAFETY: 8 samples from `i` are in `l` and `h`, and 16 from `2 * i` in `d`.
            unsafe {
                let (a, b) = (vld1q_s16(l.as_ptr().add(i)), vld1q_s16(h.as_ptr().add(i)));
                let d = d.add(2 * i);
                vst1q_s16(d, vzip1q_s16(a, b));
                vst1q_s16(d.add(8), vzip2q_s16(a, b));
            }
            i += 8;
        }
        n
    }
}

/// The kernels of the x86 `broad` for WebAssembly's vector unit, 8 samples a vector.
#[cfg(target_feature = "simd128")]
pub(crate) mod wide {
    use super::{GAIN, Op, Steps};
    use std::arch::wasm32::*;

    /// Lifting step `S` of `n` samples, a multiple of 8, at `x` from those at `a` and `b`.
    ///
    /// # Safety
    /// The three are good for `n` samples, and `x` overlaps neither of the others.
    #[inline]
    unsafe fn span<K: Steps, const S: usize>(x: *mut i16, a: *const i16, b: *const i16, n: usize) {
        let mut i = 0;
        while i < n {
            // SAFETY: the caller's, for 8 samples of each.
            unsafe {
                let t = K::near::<S>(v128_load(a.add(i).cast()), v128_load(b.add(i).cast()));
                let x = x.add(i);
                v128_store(x.cast(), K::lifted::<S>(v128_load(x.cast()), t));
            }
            i += 8;
        }
    }

    /// Runs of 64 samples that go unprobed after one that was not all zero.
    const REST: u8 = 7;

    /// Lifting step `S` of 64 samples at `x`; with `probe`, nothing where the step takes
    /// nothing from the neighbours all along, which leaves `x` as it is. Returns whether
    /// that was so.
    ///
    /// # Safety
    /// As [`span`], for 64 samples.
    #[inline]
    unsafe fn run<K: Steps, const S: usize>(
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        probe: bool,
    ) -> bool {
        // SAFETY: the caller's, for eight vectors of each.
        unsafe {
            let t: [v128; 8] = std::array::from_fn(|k| {
                K::near::<S>(
                    v128_load(a.add(8 * k).cast()),
                    v128_load(b.add(8 * k).cast()),
                )
            });
            if probe {
                let all = t.iter().fold(i16x8_splat(0), |all, &t| v128_or(all, t));
                if !v128_any_true(all) {
                    return true;
                }
            }
            for (k, &t) in t.iter().enumerate() {
                let x = x.add(8 * k);
                v128_store(x.cast(), K::lifted::<S>(v128_load(x.cast()), t));
            }
        }
        false
    }

    /// [`run`] of step `s`, probing when `rest` has run out and resting after a run that
    /// had something in it: empty stretches are probed all along, full ones now and then.
    ///
    /// # Safety
    /// As [`run`].
    #[inline]
    unsafe fn probed<K: Steps>(s: usize, x: *mut i16, a: *const i16, b: *const i16, rest: &mut u8) {
        let probe = *rest == 0;
        // SAFETY: the caller's.
        let empty = unsafe {
            match s {
                0 => run::<K, 0>(x, a, b, probe),
                1 => run::<K, 1>(x, a, b, probe),
                2 => run::<K, 2>(x, a, b, probe),
                _ => run::<K, 3>(x, a, b, probe),
            }
        };
        *rest = match (probe, empty) {
            (true, true) => 0,
            (true, false) => REST,
            _ => *rest - 1,
        };
    }

    /// [`span`] of step `s`.
    ///
    /// # Safety
    /// As [`span`].
    #[inline]
    unsafe fn any<K: Steps>(s: usize, x: *mut i16, a: *const i16, b: *const i16, n: usize) {
        // SAFETY: the caller's.
        unsafe {
            match s {
                0 => span::<K, 0>(x, a, b, n),
                1 => span::<K, 1>(x, a, b, n),
                2 => span::<K, 2>(x, a, b, n),
                _ => span::<K, 3>(x, a, b, n),
            }
        }
    }

    /// Lifting step `S` of samples `done..n` of rows `n` long, done with the vector that
    /// ends the rows: its lanes before `done` are left as they are.
    ///
    /// # Safety
    /// As [`span`] for `n` samples, of which there are 8 or more, fewer than 8 from `done`.
    #[inline]
    unsafe fn last<K: Steps, const S: usize>(
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        done: usize,
        n: usize,
    ) {
        const LANES: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let at = n - 8;
        // SAFETY: the caller's, for the last 8 samples of each row.
        unsafe {
            let old = i16x8_gt(
                i16x8_splat((done - at) as i16),
                v128_load(LANES.as_ptr().cast()),
            );
            let t = K::near::<S>(v128_load(a.add(at).cast()), v128_load(b.add(at).cast()));
            let x = x.add(at);
            let was = v128_load(x.cast());
            v128_store(x.cast(), v128_bitselect(was, K::lifted::<S>(was, t), old));
        }
    }

    /// [`last`] of step `s` where the rows hold a vector; returns the samples then done.
    ///
    /// # Safety
    /// As [`span`] for `n` samples, fewer than 8 of them from `done`.
    #[inline]
    unsafe fn ends<K: Steps>(
        s: usize,
        x: *mut i16,
        a: *const i16,
        b: *const i16,
        done: usize,
        n: usize,
    ) -> usize {
        if n < 8 || done == n {
            return done;
        }
        // SAFETY: the caller's.
        unsafe {
            match s {
                0 => last::<K, 0>(x, a, b, done, n),
                1 => last::<K, 1>(x, a, b, done, n),
                2 => last::<K, 2>(x, a, b, done, n),
                _ => last::<K, 3>(x, a, b, done, n),
            }
        }
        n
    }

    /// [`Steps::one`] over three slices of one length, all of it when they hold a vector;
    /// returns the samples done.
    ///
    /// # Safety
    /// None to keep: it is unsafe as its namesakes for other units are, whose callers it shares.
    pub(super) unsafe fn step<K: Steps>(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) -> usize {
        let all = x.len().min(a.len()).min(b.len());
        let n = all / 8 * 8;
        let (x, a, b) = (x.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let (mut i, mut rest) = (0, 0);
        // SAFETY: `all` samples are in each slice, and `x` is borrowed apart from the others.
        unsafe {
            while i + 64 <= n {
                probed::<K>(s, x.add(i), a.add(i), b.add(i), &mut rest);
                i += 64;
            }
            any::<K>(s, x.add(i), a.add(i), b.add(i), n - i);
            ends::<K>(s, x, a, b, n, all)
        }
    }

    /// The four steps of each unit over rows of `n` samples, a unit's rows held in
    /// registers from step to step, 256 columns of every unit before the next; returns the
    /// samples done, the whole vectors.
    ///
    /// # Safety
    /// As [`super::sweep`] for the ops the units are made of.
    pub(super) unsafe fn units<K: Steps>(units: &[super::Unit], first: usize, n: usize) -> usize {
        let done = n / 8 * 8;
        for at in (0..done).step_by(256) {
            let end = done.min(at + 256);
            for u in units {
                let mut i = at;
                while i < end {
                    // SAFETY: the caller's: every row holds `n` samples.
                    unsafe {
                        let row = |k: usize| u[k].add(i);
                        let (a, b) = (v128_load(row(1).cast()), v128_load(row(2).cast()));
                        if first == 0 {
                            let x = K::lifted::<0>(v128_load(row(0).cast()), K::near::<0>(a, b));
                            v128_store(row(0).cast(), x);
                            let p = v128_load(row(3).cast());
                            let a = K::lifted::<1>(a, K::near::<1>(p, x));
                            v128_store(row(1).cast(), a);
                            let q = v128_load(row(4).cast());
                            let p = K::lifted::<2>(p, K::near::<2>(q, a));
                            v128_store(row(3).cast(), p);
                            let r = v128_load(row(5).cast());
                            v128_store(row(4).cast(), K::lifted::<3>(q, K::near::<3>(r, p)));
                        } else {
                            let x = K::lifted::<1>(v128_load(row(0).cast()), K::near::<1>(a, b));
                            v128_store(row(0).cast(), x);
                            let p = v128_load(row(3).cast());
                            let a = K::lifted::<2>(a, K::near::<2>(p, x));
                            v128_store(row(1).cast(), a);
                            let q = v128_load(row(4).cast());
                            v128_store(row(3).cast(), K::lifted::<3>(p, K::near::<3>(q, a)));
                        }
                    }
                    i += 8;
                }
            }
        }
        done
    }

    /// [`super::sweep`] over rows of `n` samples, runs of 64 at a time, all of them when
    /// the rows hold a vector; returns the samples done.
    ///
    /// # Safety
    /// As [`super::sweep`].
    pub(super) unsafe fn sweep<K: Steps, T>(ops: &[Op<T>], n: usize) -> usize {
        let mut rest = [0u8; 32];
        let mut i = 0;
        while i + 64 <= n {
            for (&(s, x, a, b), rest) in ops.iter().zip(&mut rest) {
                // SAFETY: 64 samples from `i` are within every row.
                unsafe { probed::<K>(s, x.add(i).cast(), a.add(i).cast(), b.add(i).cast(), rest) };
            }
            i += 64;
        }
        let rest = (n - i) / 8 * 8;
        let mut done = i + rest;
        for &(s, x, a, b) in ops {
            // SAFETY: `rest` samples from `i` are within every row, and no step's row is one
            // of its neighbours.
            unsafe {
                let (x, a, b) = (x.cast::<i16>(), a.cast::<i16>(), b.cast::<i16>());
                any::<K>(s, x.add(i), a.add(i), b.add(i), rest);
                done = ends::<K>(s, x, a, b, i + rest, n);
            }
        }
        done
    }

    /// `x` times what a low row gains on its way up a level, over whole vectors; returns the
    /// samples done.
    ///
    /// # Safety
    /// None to keep: it is unsafe as its namesakes for other units are, whose callers it shares.
    pub(super) unsafe fn gain(x: &mut [i16]) -> usize {
        let g = i16x8_splat(GAIN);
        let (xs, _) = x.as_chunks_mut::<8>();
        for x in xs.iter_mut() {
            // SAFETY: a chunk of 8 samples.
            unsafe {
                let v = v128_load(x.as_ptr().cast());
                v128_store(
                    x.as_mut_ptr().cast(),
                    i16x8_add_sat(v, i16x8_q15mulr_sat(v, g)),
                );
            }
        }
        xs.len() * 8
    }

    /// Low and high samples of 16 bits by turns into `d`, 8 of each a step; returns how
    /// many of each it took.
    ///
    /// # Safety
    /// `d` is good for twice as many samples as the shorter of `l` and `h` holds.
    pub(crate) unsafe fn interleave(d: *mut i16, l: &[i16], h: &[i16]) -> usize {
        let n = l.len().min(h.len()) / 8 * 8;
        let mut i = 0;
        while i < n {
            // SAFETY: 8 samples from `i` are in `l` and `h`, and 16 from `2 * i` in `d`.
            unsafe {
                let (a, b) = (
                    v128_load(l.as_ptr().add(i).cast()),
                    v128_load(h.as_ptr().add(i).cast()),
                );
                let d = d.add(2 * i);
                v128_store(d.cast(), i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b));
                v128_store(
                    d.add(8).cast(),
                    i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b),
                );
            }
            i += 8;
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((self.0 >> 33) as u32) % n
        }
    }

    /// One line of lifting in floating point, as [`Fast::hlift`] orders it.
    fn exact(lo: &[f64], hi: &[f64], p: usize) -> [Vec<f64>; 2] {
        let lift = |a: &[f64], b: &[f64], o: usize, c: f64| -> Vec<f64> {
            let cl = |i: isize| b[i.clamp(0, b.len() as isize - 1) as usize];
            let near = |j: usize| cl(j as isize + o as isize - 1) + cl(j as isize + o as isize);
            a.iter().enumerate().map(|(j, x)| x - c * near(j)).collect()
        };
        let l1 = lift(lo, hi, p, DELTA);
        let h1 = lift(hi, &l1, 1 - p, GAMMA);
        let l2 = lift(&l1, &h1, p, BETA);
        let h2 = lift(&h1, &l2, 1 - p, ALPHA);
        [l2, h2]
    }

    #[test]
    fn lifting_matches_floating_point() {
        let mut g = Lcg(11);
        for round in 0..300 {
            let (nl, p) = (1 + g.next(40) as usize, g.next(2) as usize);
            let nh = match (p, g.next(2)) {
                (0, 0) => nl - 1,
                (1, 0) => nl + 1,
                _ => nl,
            };
            if nh == 0 {
                continue;
            }
            let mut band = |n: usize, m: i32| -> Vec<Fix> {
                (0..n)
                    .map(|_| Fix((g.next(2 * m as u32 + 1) as i32 - m) as i16))
                    .collect()
            };
            let (mut lo, mut hi) = (band(nl, 5000), band(nh, 2500));
            let real = |v: &[Fix]| v.iter().map(|x| x.0 as f64).collect::<Vec<_>>();
            let want = exact(&real(&lo), &real(&hi), p);
            Fix::hlift(&mut lo, &mut hi, p);
            for (got, want) in [&lo, &hi].into_iter().zip(&want) {
                for (g, w) in got.iter().zip(want) {
                    assert!(
                        (g.0 as f64 - w).abs() < 6.0,
                        "round {round}: {} for {w}",
                        g.0
                    );
                }
            }
        }
    }

    #[test]
    fn vectors_match_single_samples() {
        let mut g = Lcg(5);
        for s in 0..4 {
            let mut v = |n: usize| -> Vec<Fix> {
                (0..n)
                    .map(|_| Fix((g.next(65536) as i32 - 32768) as i16))
                    .collect()
            };
            let (mut x, a, b) = (v(77), v(77), v(77));
            let want: Vec<Fix> = (0..77)
                .map(|i| Fix(one(s, x[i].0, a[i].0, b[i].0)))
                .collect();
            Fix::step(s, &mut x, &a, &b);
            assert_eq!(x, want, "step {s}");
        }
    }

    /// Batches of steps as lifting makes them, from the first step and from the second, swept
    /// unit by unit, match the steps taken one row and one sample at a time.
    #[test]
    fn units_match_steps_in_turn() {
        let mut g = Lcg(9);
        for first in [0, 1] {
            let (rows, n) = (12, 203);
            let mut v: Vec<Vec<i16>> = (0..rows)
                .map(|_| {
                    (0..n)
                        .map(|_| (g.next(8192) as i32 - 4096) as i16)
                        .collect()
                })
                .collect();
            // Low rows even, high rows odd; two units, each step's row two rows below the
            // one before it took.
            let mut ops: Vec<(usize, usize, usize, usize)> = Vec::new();
            for s in first..4 {
                for i in 0..2 {
                    let x = 6 + 2 * i - s;
                    ops.push((s, x, x - 1, x + 1));
                }
            }
            let mut want = v.clone();
            for &(s, x, a, b) in &ops {
                want[x] = (0..n)
                    .map(|c| one(s, want[x][c], want[a][c], want[b][c]))
                    .collect();
            }
            let p = |r: usize, v: &mut Vec<Vec<i16>>| v[r].as_mut_ptr().cast::<Fix>();
            let raw: Vec<Op<Fix>> = ops
                .iter()
                .map(|&(s, x, a, b)| {
                    (
                        s,
                        p(x, &mut v),
                        p(a, &mut v).cast_const(),
                        p(b, &mut v).cast_const(),
                    )
                })
                .collect();
            assert!(units(&raw).is_some(), "units from step {first}");
            // SAFETY: every row holds `n` samples, and no step's row is one of its neighbours.
            unsafe { <Fix as Fast>::sweep(&raw, n) };
            assert_eq!(v, want, "from step {first}");
        }
    }

    #[test]
    fn five_three_vectors_match_single_samples() {
        let mut g = Lcg(7);
        for s in 0..2 {
            let mut v = |n: usize| -> Vec<Fix53> {
                (0..n)
                    .map(|_| Fix53((g.next(65536) as i32 - 32768) as i16))
                    .collect()
            };
            let (mut x, a, b) = (v(77), v(77), v(77));
            let want: Vec<Fix53> = (0..77)
                .map(|i| Fix53(Fix53::one(s, x[i].0, a[i].0, b[i].0)))
                .collect();
            Fix53::step(s, &mut x, &a, &b);
            assert_eq!(x, want, "step {s}");
        }
    }

    /// Rows long enough for every vector width's runs, with stretches where a step takes
    /// nothing, lifted, interleaved and gained by the kernels, match one sample at a time.
    #[test]
    fn long_rows_match_single_samples() {
        fn check<K: Steps>(steps: usize, g: &mut Lcg, what: &str) {
            for n in [0, 5, 31, 32, 33, 77, 127, 128, 129, 200, 300, 515] {
                for s in 0..steps {
                    let mut v = |quiet: bool| -> Vec<i16> {
                        (0..n)
                            .map(|i| match quiet && (i < 256 || (266..450).contains(&i)) {
                                true => 0,
                                false => (g.next(65536) as i32 - 32768) as i16,
                            })
                            .collect()
                    };
                    let (mut x, a, b) = (v(false), v(true), v(true));
                    let want: Vec<i16> = (0..n).map(|i| K::one(s, x[i], a[i], b[i])).collect();
                    step::<K>(s, &mut x, &a, &b);
                    assert_eq!(x, want, "{what} step {s}, {n} samples");
                    // The same step as the only op of a sweep.
                    let mut y = v(false);
                    let want: Vec<i16> = (0..n).map(|i| K::one(s, y[i], a[i], b[i])).collect();
                    let op: Op<i16> = (s, y.as_mut_ptr(), a.as_ptr(), b.as_ptr());
                    // SAFETY: the rows hold `n` samples and `y` is neither neighbour.
                    unsafe { sweep::<K, i16>(&[op], n) };
                    assert_eq!(y, want, "{what} sweep of step {s}, {n} samples");
                }
            }
        }
        let mut g = Lcg(17);
        check::<Fix>(4, &mut g, "9/7");
        check::<i16>(2, &mut g, "5/3");
        check::<Fix53>(2, &mut g, "irreversible 5/3");
        for n in [0, 7, 32, 77, 300] {
            let mut x: Vec<Fix> = (0..n)
                .map(|_| Fix((g.next(65536) as i32 - 32768) as i16))
                .collect();
            let want: Vec<Fix> = x
                .iter()
                .map(|v| Fix(v.0.saturating_add(mulhrs(v.0, GAIN))))
                .collect();
            Fix::gain(&mut x);
            assert_eq!(x, want, "gain of {n}");
            #[cfg(target_arch = "x86_64")]
            if vectors() {
                let (l, h): (Vec<i16>, Vec<i16>) =
                    (0..n).map(|i| (i as i16, -(i as i16) - 1)).unzip();
                let mut d = vec![0i16; 2 * n];
                // SAFETY: `d` holds twice the samples of `l` and `h`.
                let k = unsafe { wide::interleave(d.as_mut_ptr(), &l, &h) };
                let want: Vec<i16> = (0..k).flat_map(|i| [l[i], h[i]]).collect();
                assert_eq!(&d[..2 * k], &want[..], "interleave of {n}");
            }
        }
    }

    #[test]
    fn five_three_lifting_matches_floating_point() {
        let mut g = Lcg(13);
        for round in 0..300 {
            let (nl, p) = (1 + g.next(40) as usize, g.next(2) as usize);
            let nh = match (p, g.next(2)) {
                (0, 0) => nl - 1,
                (1, 0) => nl + 1,
                _ => nl,
            };
            if nh == 0 {
                continue;
            }
            let mut band = |n: usize, m: i32| -> Vec<Fix53> {
                (0..n)
                    .map(|_| Fix53((g.next(2 * m as u32 + 1) as i32 - m) as i16))
                    .collect()
            };
            let (mut lo, mut hi) = (band(nl, 8000), band(nh, 8000));
            let real = |v: &[Fix53]| v.iter().map(|x| x.0 as f64).collect::<Vec<_>>();
            let (rl, rh) = (real(&lo), real(&hi));
            let lift = |a: &[f64], b: &[f64], o: usize, c: f64| -> Vec<f64> {
                let cl = |i: isize| b[i.clamp(0, b.len() as isize - 1) as usize];
                let near = |j: usize| cl(j as isize + o as isize - 1) + cl(j as isize + o as isize);
                a.iter().enumerate().map(|(j, x)| x + c * near(j)).collect()
            };
            let l = lift(&rl, &rh, p, -0.25);
            let h = lift(&rh, &l, 1 - p, 0.5);
            Fix53::hsynth(&mut lo, &mut hi, p);
            for (got, want) in [&lo, &hi].into_iter().zip([&l, &h]) {
                for (g, w) in got.iter().zip(want) {
                    assert!(
                        (g.0 as f64 - w).abs() <= 1.0,
                        "round {round}: {} for {w}",
                        g.0
                    );
                }
            }
        }
    }

    #[test]
    fn sums_saturate() {
        assert_eq!(one(0, 0, i16::MAX, i16::MAX), mulhrs(i16::MAX, STEP[0]));
        assert_eq!(one(3, i16::MAX, i16::MAX, 1), i16::MAX);
        assert_eq!(one(3, i16::MIN, i16::MIN, -1), i16::MIN);
    }
}
