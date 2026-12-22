//! Inverse discrete wavelet transforms.

use super::geom::Rect;
use super::simd::wide;
use crate::codestream::part2::Atk;
use rayon::prelude::*;
use std::sync::Arc;

/// 9/7 lifting step alpha.
pub const ALPHA: f64 = -1.586_134_342_059_924;
/// 9/7 lifting step beta.
pub const BETA: f64 = -0.052_980_118_572_961;
/// 9/7 lifting step gamma.
pub const GAMMA: f64 = 0.882_911_075_530_934;
/// 9/7 lifting step delta.
pub const DELTA: f64 = 0.443_506_852_043_971;
/// 9/7 scaling factor.
pub const K: f64 = 1.230_174_104_914_001;

/// A multiply-add rounded once, which every build of the lifting must give alike.
pub(crate) trait Madd: Copy {
    /// `self * m + a` with one rounding.
    fn madd(self, m: Self, a: Self) -> Self;
}

impl Madd for f64 {
    #[inline(always)]
    fn madd(self, m: f64, a: f64) -> f64 {
        self.mul_add(m, a)
    }
}

impl Madd for f32 {
    #[inline(always)]
    fn madd(self, m: f32, a: f32) -> f32 {
        // WebAssembly has no fused instruction that rounds the same everywhere, and the
        // library routine behind `mul_add` there takes one sample at a time.
        #[cfg(target_arch = "wasm32")]
        return once(self, m, a);
        #[cfg(not(target_arch = "wasm32"))]
        self.mul_add(m, a)
    }
}

/// `x * m + a` with one rounding, from arithmetic every processor has: the product is exact
/// in an `f64`, and a sum that is not is set to its odd neighbour, which narrows to the
/// `f32` the exact sum rounds to.
#[cfg_attr(
    not(any(test, target_arch = "wasm32", target_arch = "x86_64")),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) fn once(x: f32, m: f32, a: f32) -> f32 {
    let (p, a) = (f64::from(x) * f64::from(m), f64::from(a));
    let s = p + a;
    let t = s - p;
    let lost = (p - (s - t)) + (a - t);
    let bits = s.to_bits();
    let away = (lost > 0.0) == (s > 0.0);
    let odd = if away { bits + 1 } else { bits - 1 };
    // A sum of infinities loses a NaN, which is no loss to make up.
    let sticky = lost.abs() > 0.0 && bits & 1 == 0;
    f64::from_bits(if sticky { odd } else { bits }) as f32
}

#[inline]
fn mirror(j: isize, n: isize) -> usize {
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

/// Integer samples of reversible synthesis: 32-bit, or 64-bit for components of 30 bits and
/// more, whose coefficients outgrow 32.
pub trait Int: Fast + Into<i64> {
    /// `v` cut to this type.
    fn of(v: i64) -> Self;
}

impl Int for i32 {
    #[inline(always)]
    fn of(v: i64) -> i32 {
        v as i32
    }
}

impl Int for i64 {
    #[inline(always)]
    fn of(v: i64) -> i64 {
        v
    }
}

/// One-dimensional 5/3 synthesis in place; `i0` is the first sample's coordinate.
pub fn synth_53<T: Int>(buf: &mut [T], i0: u32) {
    let n = buf.len() as isize;
    if n == 0 {
        return;
    }
    if n == 1 {
        if i0 % 2 == 1 {
            buf[0] = T::of(buf[0].into() >> 1);
        }
        return;
    }
    let at = |buf: &[T], k: isize| -> i64 { buf[mirror(k, n)].into() };
    let first_even = (i0 % 2) as isize;
    let mut k = first_even;
    while k < n {
        let (a, b) = (at(buf, k - 1), at(buf, k + 1));
        buf[k as usize] = T::of(at(buf, k).wrapping_sub(a.wrapping_add(b).wrapping_add(2) >> 2));
        k += 2;
    }
    let mut k = 1 - first_even;
    while k < n {
        let (a, b) = (at(buf, k - 1), at(buf, k + 1));
        buf[k as usize] = T::of(at(buf, k).wrapping_add(a.wrapping_add(b) >> 1));
        k += 2;
    }
}

/// One-dimensional 9/7 synthesis in place; `i0` is the first sample's coordinate.
pub fn synth_97(buf: &mut [f64], i0: u32) {
    let n = buf.len() as isize;
    if n == 0 {
        return;
    }
    if n == 1 {
        if i0 % 2 == 1 {
            buf[0] /= 2.0;
        }
        return;
    }
    let even = (i0 % 2) as isize;
    let odd = 1 - even;
    let mut k = even;
    while k < n {
        buf[k as usize] *= K;
        k += 2;
    }
    let mut k = odd;
    while k < n {
        buf[k as usize] *= 1.0 / K;
        k += 2;
    }
    for (start, coeff) in [(even, DELTA), (odd, GAMMA), (even, BETA), (odd, ALPHA)] {
        let mut k = start;
        while k < n {
            let a = buf[mirror(k - 1, n)];
            let b = buf[mirror(k + 1, n)];
            buf[k as usize] -= coeff * (a + b);
            k += 2;
        }
    }
}

/// A lifting step of an arbitrary kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// Updates odd samples.
    pub odd: bool,
    /// Offset of the first tap.
    pub off: i64,
    /// Taps.
    pub coeffs: Vec<f64>,
    /// Integer taps when the step is exact in integers.
    pub int_coeffs: Option<Vec<i64>>,
    /// Rounding shift for reversible kernels.
    pub eps: u32,
    /// Rounding offset for reversible kernels.
    pub beta: f64,
}

/// Arbitrary lifting kernel from an ATK segment.
#[derive(Debug, Clone, PartialEq)]
pub struct Lifting {
    /// Integer-to-integer.
    pub reversible: bool,
    /// What synthesis scales even samples by before lifting.
    pub k: f64,
    /// What it scales odd samples by.
    pub high: f64,
    /// Symmetric boundary extension.
    pub symmetric: bool,
    /// Lifting steps.
    pub steps: Vec<Step>,
}

/// Wavelet kernel.
#[derive(Debug, Clone, PartialEq)]
pub enum Kernel {
    /// Reversible 5/3.
    Rev53,
    /// Irreversible 9/7.
    Irr97,
    /// Kernel from an ATK segment.
    Lifting(Lifting),
}

impl Kernel {
    /// Expands ATK lifting steps into taps.
    pub fn from_atk(atk: &Atk) -> Kernel {
        let mut odd = atk.odd_first;
        let steps: Vec<Step> = atk
            .steps
            .iter()
            .map(|s| {
                let ms = odd as i64;
                let (coeffs, off) = match s.offset {
                    Some(o) => (s.coeffs.clone(), o as i64),
                    None => {
                        let mut c: Vec<f64> = s.coeffs.iter().rev().copied().collect();
                        c.extend_from_slice(&s.coeffs);
                        (c, ms - s.coeffs.len() as i64)
                    }
                };
                let exact = atk.reversible
                    && s.beta.fract() == 0.0
                    && coeffs.iter().all(|c| c.fract() == 0.0 && c.abs() < 1e15);
                let step = Step {
                    odd,
                    off,
                    int_coeffs: exact.then(|| coeffs.iter().map(|&c| c as i64).collect()),
                    coeffs,
                    eps: s.epsilon.min(62) as u32,
                    beta: s.beta,
                };
                odd = !odd;
                step
            })
            .collect();
        let (k, high) = match atk.reversible {
            true => (1.0, 1.0),
            false => scales(&steps).unwrap_or((atk.k, 1.0 / atk.k)),
        };
        Kernel::Lifting(Lifting {
            reversible: atk.reversible,
            k,
            high,
            symmetric: atk.symmetric_extension,
            steps,
        })
    }

    /// Integer-to-integer kernel.
    pub fn reversible(&self) -> bool {
        match self {
            Kernel::Rev53 => true,
            Kernel::Irr97 => false,
            Kernel::Lifting(l) => l.reversible,
        }
    }

    /// One-dimensional integer synthesis; a no-op for 9/7.
    pub fn synth_int<T: Int>(&self, buf: &mut [T], i0: u32) {
        match self {
            Kernel::Rev53 => synth_53(buf, i0),
            Kernel::Irr97 => {}
            Kernel::Lifting(l) => l.synth_int(buf, i0),
        }
    }

    /// One-dimensional floating point synthesis; a no-op for 5/3.
    pub fn synth_float(&self, buf: &mut [f64], i0: u32) {
        match self {
            Kernel::Rev53 => {}
            Kernel::Irr97 => synth_97(buf, i0),
            Kernel::Lifting(l) => l.synth_float(buf, i0),
        }
    }

    /// [`Kernel::synth_float`] down every column of `data`, whose rows are `w` samples and
    /// start at row `i0`, where the kernel can do it a row at a time; `false` leaves `data`
    /// as it was.
    /// Whether this is the irreversible 5/3 kernel [`Irr53`] does fast.
    pub(crate) fn irr53(&self) -> bool {
        let Kernel::Lifting(l) = self else {
            return false;
        };
        let taps = |s: &Step, odd, off, c: f64| {
            s.odd == odd && s.off == off && s.coeffs == [c, c] && s.beta == 0.0 && s.eps == 0
        };
        !l.reversible
            && l.symmetric
            && (l.k, l.high) == (1.0, 1.0)
            && matches!(&l.steps[..], [a, b] if taps(a, false, -1, 0.25) && taps(b, true, 0, -0.5))
    }

    pub(crate) fn synth_float_down(&self, data: &mut [f64], w: usize, i0: u32) -> bool {
        match self {
            Kernel::Lifting(l) => l.synth_float_down(data, w, i0),
            _ => return false,
        }
        true
    }

    /// The kernel as lifting steps, those of Part 1 included, when it is whole-sample
    /// symmetric: the kernels single sample overlap takes (T.801 I.3).
    pub(crate) fn whole_sample(&self) -> Option<Lifting> {
        let step = |odd: bool, c: f64, eps: u32, beta: f64, int: Option<i64>| Step {
            odd,
            off: odd as i64 - 1,
            coeffs: vec![c, c],
            int_coeffs: int.map(|i| vec![i, i]),
            eps,
            beta,
        };
        let l = match self {
            Kernel::Rev53 => Lifting {
                reversible: true,
                k: 1.0,
                high: 1.0,
                symmetric: true,
                steps: vec![
                    step(false, 1.0, 2, 2.0, Some(1)),
                    step(true, -1.0, 1, 1.0, Some(-1)),
                ],
            },
            Kernel::Irr97 => Lifting {
                reversible: false,
                k: K,
                high: 1.0 / K,
                symmetric: true,
                steps: [(false, DELTA), (true, GAMMA), (false, BETA), (true, ALPHA)]
                    .map(|(odd, c)| step(odd, c, 0, 0.0, None))
                    .to_vec(),
            },
            Kernel::Lifting(l) => l.clone(),
        };
        // Taps in pairs, the same on both sides of the sample lifted.
        let centred = |s: &Step| {
            let n = s.coeffs.len() as i64;
            n % 2 == 0 && s.off == s.odd as i64 - n / 2 && s.coeffs.iter().eq(s.coeffs.iter().rev())
        };
        (l.symmetric && l.steps.iter().all(centred)).then_some(l)
    }
}

/// What synthesis scales the even and the odd samples of an irreversible kernel by, taken
/// from its lifting steps: what analysis by them makes of a constant in the even samples,
/// and half of what it makes of an alternating signal in the odd ones.
///
/// The marker's factor K is the first of these for a kernel that keeps its normalisation
/// rule, and its inverse is the second whenever the high-pass rejects a constant. For a
/// kernel whose high-pass does not, files in circulation were written, and are read by the
/// decoders in use, with these scales and not with K and 1/K.
fn scales(steps: &[Step]) -> Option<(f64, f64)> {
    // Every tap of a step falls on samples of the other parity, which a constant or an
    // alternating signal keeps all alike: a step adds them its taps' sum times over.
    let lifted = |mut even: f64, mut odd: f64| {
        for s in steps.iter().rev() {
            let sum: f64 = s.coeffs.iter().sum();
            match s.odd {
                true => odd += sum * even,
                false => even += sum * odd,
            }
        }
        (even, odd)
    };
    let (low, high) = (lifted(1.0, 1.0).0, -lifted(1.0, -1.0).1 / 2.0);
    (low.is_normal() && high.is_normal()).then_some((low, high))
}

#[inline]
fn extend(j: i64, n: i64, symmetric: bool) -> usize {
    if (0..n).contains(&j) {
        return j as usize;
    }
    if symmetric {
        return mirror(j as isize, n as isize);
    }
    if j < 0 {
        (j.rem_euclid(2)) as usize
    } else if (j - (n - 1)) % 2 == 0 {
        (n - 1) as usize
    } else {
        (n - 2) as usize
    }
}

impl Lifting {
    fn synth_int<T: Int>(&self, buf: &mut [T], i0: u32) {
        let n = buf.len() as i64;
        if n == 0 {
            return;
        }
        if n == 1 {
            if i0 % 2 == 1 {
                buf[0] = T::of(buf[0].into() >> 1);
            }
            return;
        }
        let mut v: Vec<i64> = buf.iter().map(|&x| x.into()).collect();
        for s in &self.steps {
            let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
            while p < n {
                let u = self.int_update(s, &v, p);
                v[p as usize] = v[p as usize].wrapping_sub(u);
                p += 2;
            }
        }
        for (b, x) in buf.iter_mut().zip(v) {
            *b = T::of(x);
        }
    }

    /// Integer update of sample `p` by step `s`.
    pub(crate) fn int_update(&self, s: &Step, v: &[i64], p: i64) -> i64 {
        let n = v.len() as i64;
        self.int_update_at(s, v, p, |j| extend(j, n, self.symmetric))
    }

    /// [`Lifting::int_update`] with the taps placed by `at`.
    pub(crate) fn int_update_at(
        &self,
        s: &Step,
        v: &[i64],
        p: i64,
        at: impl Fn(i64) -> usize,
    ) -> i64 {
        let base = p + 1 - 2 * s.odd as i64 + 2 * s.off;
        match &s.int_coeffs {
            Some(ic) => {
                let mut acc: i64 = 0;
                for (k, &a) in ic.iter().enumerate() {
                    let j = at(base + 2 * k as i64);
                    acc = acc.wrapping_add(a.wrapping_mul(v[j]));
                }
                acc.wrapping_add(s.beta as i64)
                    .checked_shr(s.eps)
                    .unwrap_or(if acc < 0 { -1 } else { 0 })
            }
            None => {
                let mut acc = s.beta;
                for (k, &a) in s.coeffs.iter().enumerate() {
                    let j = at(base + 2 * k as i64);
                    acc += a * v[j] as f64;
                }
                (acc / 2f64.powi(s.eps as i32)).floor() as i64
            }
        }
    }

    /// Floating point update of sample `p` by step `s`.
    pub(crate) fn float_update(&self, s: &Step, v: &[f64], p: i64) -> f64 {
        let n = v.len() as i64;
        self.float_update_at(s, v, p, |j| extend(j, n, self.symmetric))
    }

    /// [`Lifting::float_update`] with the taps placed by `at`.
    pub(crate) fn float_update_at(
        &self,
        s: &Step,
        v: &[f64],
        p: i64,
        at: impl Fn(i64) -> usize,
    ) -> f64 {
        let base = p + 1 - 2 * s.odd as i64 + 2 * s.off;
        s.coeffs
            .iter()
            .enumerate()
            .map(|(k, &a)| a * v[at(base + 2 * k as i64)])
            .sum()
    }

    /// What each step, in synthesis order, multiplies a corner sample of the irreversible
    /// single-sample-overlap transform by, or its analysis inverse with `analysis`.
    ///
    /// A corner sample takes the value a constant signal would: after analysis step `s` of
    /// its parity, `B_s` times the sample (T.801 Equation G-1, I-13, I-16). The last such step
    /// has `B = K` (G.2.1.2), so after the `1/K` scaling the corner's low-pass coefficient is
    /// the sample itself.
    pub(crate) fn corner_scales(&self, analysis: bool) -> Vec<f64> {
        let n = self.steps.len();
        // B_{-2}, B_{-1}, then B_s at s + 2, s counted in analysis order.
        let mut b = vec![1.0f64, 1.0];
        for s in 0..n {
            let d: f64 = self.steps[n - 1 - s].coeffs.iter().sum();
            b.push(d * b[s + 1] + b[s]);
        }
        (0..n)
            .map(|j| {
                let s = n - 1 - j;
                let r = match analysis {
                    true => b[s + 2] / b[s],
                    false => b[s] / b[s + 2],
                };
                if r.is_finite() { r } else { 1.0 }
            })
            .collect()
    }

    /// One-dimensional synthesis of a line cut into cells of `dc` samples that share their
    /// corner samples (T.801 I.3.1.6): a sample lifts from the samples of its own cell, the
    /// cell mirrored at its ends, and the corners, at multiples of `dc`, are not lifted:
    /// reversible kernels leave them, irreversible ones scale them by [`corner_scales`].
    ///
    /// [`corner_scales`]: Lifting::corner_scales
    pub(crate) fn sso_synth_int<T: Int>(&self, buf: &mut [T], i0: u32, dc: u32) {
        if buf.len() < 2 {
            return self.synth_int(buf, i0);
        }
        let mut v: Vec<i64> = buf.iter().map(|&x| x.into()).collect();
        let cells = Cells::new(i0, buf.len(), dc);
        for s in &self.steps {
            let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
            while p < v.len() as i64 {
                if let Some(at) = cells.of(p) {
                    let u = self.int_update_at(s, &v, p, at);
                    v[p as usize] = v[p as usize].wrapping_sub(u);
                }
                p += 2;
            }
        }
        for (b, x) in buf.iter_mut().zip(v) {
            *b = T::of(x);
        }
    }

    /// [`Lifting::sso_synth_int`] in floating point.
    pub(crate) fn sso_synth_float(&self, buf: &mut [f64], i0: u32, dc: u32) {
        if buf.len() < 2 {
            return self.synth_float(buf, i0);
        }
        let even = (i0 % 2) as usize;
        if !self.reversible {
            for (p, x) in buf.iter_mut().enumerate() {
                *x *= if p % 2 == even { self.k } else { self.high };
            }
        }
        let cells = Cells::new(i0, buf.len(), dc);
        let corners = self.corner_scales(false);
        for (s, &corner) in self.steps.iter().zip(&corners) {
            let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
            while p < buf.len() as i64 {
                match cells.of(p) {
                    Some(at) => buf[p as usize] -= self.float_update_at(s, buf, p, at),
                    None if !self.reversible => buf[p as usize] *= corner,
                    None => {}
                }
                p += 2;
            }
        }
    }

    fn synth_float(&self, buf: &mut [f64], i0: u32) {
        let n = buf.len() as i64;
        if n == 0 {
            return;
        }
        if n == 1 {
            if i0 % 2 == 1 {
                buf[0] /= 2.0;
            }
            return;
        }
        let even = (i0 % 2) as usize;
        if !self.reversible && (self.k, self.high) != (1.0, 1.0) {
            for (p, x) in buf.iter_mut().enumerate() {
                if p % 2 == even {
                    *x *= self.k;
                } else {
                    *x *= self.high;
                }
            }
        }
        for s in &self.steps {
            let last = 2 * (s.coeffs.len() as i64 - 1);
            let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
            // Two taps, the common case: the samples whose taps both fall inside go in one
            // plain loop, the few at the ends through the extension rule.
            if let [a, b] = s.coeffs[..] {
                let lead = 1 - 2 * s.odd as i64 + 2 * s.off;
                let mut q = p;
                while q < n && q + lead < 0 {
                    buf[q as usize] -= self.float_update(s, buf, q);
                    q += 2;
                }
                let mut end = q;
                while end < n && end + lead + 2 < n {
                    end += 2;
                }
                let (start, stop) = (q as usize, end as usize);
                let off = lead as isize;
                let mut i = start;
                while i < stop {
                    let j = (i as isize + off) as usize;
                    buf[i] -= a * buf[j] + b * buf[j + 2];
                    i += 2;
                }
                let mut q = end;
                while q < n {
                    buf[q as usize] -= self.float_update(s, buf, q);
                    q += 2;
                }
                continue;
            }
            while p < n {
                let base = p + 1 - 2 * s.odd as i64 + 2 * s.off;
                // Away from the ends the taps are where they fall, with no extension to work out.
                let u = match (&s.coeffs[..], base >= 0 && base + last < n) {
                    (&[a, b], true) => a * buf[base as usize] + b * buf[base as usize + 2],
                    (taps, true) => {
                        let at = buf[base as usize..].iter().step_by(2);
                        taps.iter().zip(at).map(|(&a, &v)| a * v).sum()
                    }
                    _ => self.float_update(s, buf, p),
                };
                buf[p as usize] -= u;
                p += 2;
            }
        }
    }

    /// [`Lifting::synth_float`] down the columns of `data`: the same arithmetic on each
    /// sample, a row at a time. A step reads only rows of the other parity, which it leaves
    /// alone, so the order across a row does not matter.
    fn synth_float_down(&self, data: &mut [f64], w: usize, i0: u32) {
        let n = (data.len() / w.max(1)) as i64;
        if n == 0 || w == 0 {
            return;
        }
        if n == 1 {
            if i0 % 2 == 1 {
                data.iter_mut().for_each(|x| *x /= 2.0);
            }
            return;
        }
        let even = (i0 % 2) as usize;
        for (p, row) in data.chunks_exact_mut(w).enumerate() {
            if self.reversible || (self.k, self.high) == (1.0, 1.0) {
                break;
            }
            if p % 2 == even {
                row.iter_mut().for_each(|x| *x *= self.k);
            } else {
                row.iter_mut().for_each(|x| *x *= self.high);
            }
        }
        let mut acc = vec![0.0; w];
        for s in self.steps.iter().filter(|s| !s.coeffs.is_empty()) {
            let mut p = (s.odd as i64 - i0 as i64).rem_euclid(2);
            while p < n {
                let base = p + 1 - 2 * s.odd as i64 + 2 * s.off;
                // Two taps on rows other than this one: one pass over the row.
                if let [a, b] = s.coeffs[..] {
                    let (j0, j1) = (
                        extend(base, n, self.symmetric),
                        extend(base + 2, n, self.symmetric),
                    );
                    let (r0, r1, me) = (j0 * w, j1 * w, p as usize * w);
                    // SAFETY: the rows are w samples inside `data`, and both taps fall on rows
                    // of the other parity, so neither is the row written.
                    unsafe {
                        let d = data.as_mut_ptr();
                        for x in 0..w {
                            *d.add(me + x) -= a * *d.add(r0 + x) + b * *d.add(r1 + x);
                        }
                    }
                    p += 2;
                    continue;
                }
                for (k, &a) in s.coeffs.iter().enumerate() {
                    let j = extend(base + 2 * k as i64, n, self.symmetric);
                    let src = &data[j * w..][..w];
                    if k == 0 {
                        acc.iter_mut().zip(src).for_each(|(o, &v)| *o = a * v);
                    } else {
                        acc.iter_mut().zip(src).for_each(|(o, &v)| *o += a * v);
                    }
                }
                let row = &mut data[p as usize * w..][..w];
                row.iter_mut().zip(&acc).for_each(|(o, &v)| *o -= v);
                p += 2;
            }
        }
    }
}

/// The cells of a line under single sample overlap: samples `i0..i0 + n` cut at every
/// multiple of `dc`, each cut a corner sample that the cells on both sides share.
pub(crate) struct Cells {
    i0: i64,
    i1: i64,
    dc: i64,
}

impl Cells {
    pub(crate) fn new(i0: u32, n: usize, dc: u32) -> Cells {
        Cells {
            i0: i0 as i64,
            i1: i0 as i64 + n as i64,
            dc: dc.max(1) as i64,
        }
    }

    /// Where the taps of sample `p` (counted from the line's start) fall in the line, read
    /// within its cell mirrored at the cell's ends; `None` for a corner sample.
    pub(crate) fn of(&self, p: i64) -> Option<impl Fn(i64) -> usize + use<>> {
        let a = self.i0 + p;
        if a.rem_euclid(self.dc) == 0 {
            return None;
        }
        let k = a.div_euclid(self.dc);
        let lo = (k * self.dc).max(self.i0);
        let hi = ((k + 1) * self.dc).min(self.i1 - 1);
        let i0 = self.i0;
        Some(move |j: i64| {
            (mirror((i0 + j - lo) as isize, (hi - lo + 1) as isize) as i64 + lo - i0) as usize
        })
    }
}

/// Interleaves the parts of a split into one rectangle.
pub fn interleave<T: Copy + Default>(split: u8, rect: Rect, parts: &[(&[T], Rect)]) -> Vec<T> {
    let w = rect.width() as usize;
    let h = rect.height() as usize;
    let mut out = vec![T::default(); w * h];
    if w == 0 || h == 0 {
        return out;
    }
    let (across, down) = (matches!(split, 1 | 2), matches!(split, 1 | 3));
    let step = 1 + across as usize;
    for (v, row) in (rect.y0..rect.y1).zip(out.chunks_exact_mut(w)) {
        let bv = if down { v / 2 } else { v };
        for pu in 0..step as u32 {
            let k = pu * across as u32 + (v % 2) * down as u32 * step as u32;
            let Some(&(src, r)) = parts.get(k as usize) else {
                continue;
            };
            let bw = r.width() as usize;
            let by = bv.wrapping_sub(r.y0) as usize;
            let Some(line) = src.get(by * bw..).filter(|_| by < r.height() as usize) else {
                continue;
            };
            // The first column of this parity, then every `step`th.
            let u0 = rect.x0 + (pu + rect.x0) % step as u32;
            let us = (u0..rect.x1).step_by(step);
            let outs = row[((u0 - rect.x0) as usize).min(w)..]
                .iter_mut()
                .step_by(step);
            for (u, o) in us.zip(outs) {
                let bx = (u / step as u32).wrapping_sub(r.x0) as usize;
                if bx < bw
                    && let Some(&s) = line.get(bx)
                {
                    *o = s;
                }
            }
        }
    }
    out
}

/// Applies `line` to the rows and columns a split code halves.
pub fn inverse_split<T: Copy>(data: &mut [T], split: u8, rect: Rect, line: impl Fn(&mut [T], u32)) {
    inverse_split_down(data, split, rect, line, |_, _, _| false)
}

/// [`inverse_split`] that first offers the columns to `down` as whole rows of the given width
/// starting at the given row; `down` returns `false` to leave them to `line`.
pub(crate) fn inverse_split_down<T: Copy>(
    data: &mut [T],
    split: u8,
    rect: Rect,
    line: impl Fn(&mut [T], u32),
    down: impl Fn(&mut [T], usize, u32) -> bool,
) {
    let w = rect.width() as usize;
    let h = rect.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    if matches!(split, 1 | 2) {
        for row in data.chunks_mut(w) {
            line(row, rect.x0);
        }
    }
    if matches!(split, 1 | 3) && !down(data, w, rect.y0) {
        let mut col = Vec::with_capacity(h);
        for x in 0..w {
            col.clear();
            col.extend((0..h).map(|y| data[y * w + x]));
            line(&mut col, rect.y0);
            for (y, v) in col.iter().enumerate() {
                data[y * w + x] = *v;
            }
        }
    }
}

/// [`inverse_split`] with one line synthesis for the rows and another for the columns.
pub(crate) fn inverse_split_two<T: Copy>(
    data: &mut [T],
    split: u8,
    rect: Rect,
    rows: impl Fn(&mut [T], u32),
    cols: impl Fn(&mut [T], u32),
) {
    let w = rect.width() as usize;
    let h = rect.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    if matches!(split, 1 | 2) {
        for row in data.chunks_mut(w) {
            rows(row, rect.x0);
        }
    }
    if matches!(split, 1 | 3) {
        let mut col = Vec::with_capacity(h);
        for x in 0..w {
            col.clear();
            col.extend((0..h).map(|y| data[y * w + x]));
            cols(&mut col, rect.y0);
            for (y, v) in col.iter().enumerate() {
                data[y * w + x] = *v;
            }
        }
    }
}

/// One-dimensional multi-level synthesis of `coeffs` stored low band first.
pub fn synth_levels<T: Copy + Default>(
    coeffs: &[T],
    x0: u32,
    levels: u32,
    line: impl Fn(&mut [T], u32),
) -> Vec<T> {
    let x0 = x0.min(u32::MAX / 2);
    let x1 = x0 + coeffs.len() as u32;
    let mut ranges = vec![(x0, x1)];
    for _ in 0..levels {
        let (a, b) = ranges[ranges.len() - 1];
        ranges.push((a.div_ceil(2), b.div_ceil(2)));
    }
    let (a, b) = ranges[levels as usize];
    let mut pos = (b - a) as usize;
    let mut cur: Vec<T> = coeffs[..pos.min(coeffs.len())].to_vec();
    for lev in (1..=levels as usize).rev() {
        let (pa, pb) = ranges[lev - 1];
        let (ha, hb) = (pa / 2, pb / 2);
        let high = &coeffs[pos.min(coeffs.len())..(pos + (hb - ha) as usize).min(coeffs.len())];
        pos += (hb - ha) as usize;
        let row = |a: u32, b: u32| Rect {
            x0: a,
            y0: 0,
            x1: b,
            y1: 1,
        };
        let (la, lb) = ranges[lev];
        let mut next = interleave(2, row(pa, pb), &[(&cur, row(la, lb)), (high, row(ha, hb))]);
        line(&mut next, pa);
        cur = next;
    }
    cur
}

#[inline(always)]
pub(crate) fn lift<T: Copy, F: Fn(T, T, T) -> T>(a: &mut [T], b: &[T], o: usize, f: F) {
    let na = a.len();
    let nb = b.len();
    let cl = |i: isize| i.clamp(0, nb as isize - 1) as usize;
    let start = (1 - o).min(na);
    let end = (nb - o).clamp(start, na);
    for j in (0..start).chain(end..na) {
        let (p, q) = (
            b[cl(j as isize + o as isize - 1)],
            b[cl(j as isize + o as isize)],
        );
        a[j] = f(a[j], p, q);
    }
    let lo = start + o - 1;
    for ((x, &p), &q) in a[start..end]
        .iter_mut()
        .zip(&b[lo..lo + end - start])
        .zip(&b[lo + 1..lo + 1 + end - start])
    {
        *x = f(*x, p, q);
    }
}

/// [`lift`] reading the samples it updates from `x` instead of `a`.
#[inline(always)]
pub(crate) fn lift_from<T: Copy, F: Fn(T, T, T) -> T>(
    a: &mut [T],
    x: &[T],
    b: &[T],
    o: usize,
    f: F,
) {
    let na = a.len();
    let nb = b.len();
    let cl = |i: isize| i.clamp(0, nb as isize - 1) as usize;
    let start = (1 - o).min(na);
    let end = (nb - o).clamp(start, na);
    for j in (0..start).chain(end..na) {
        let (p, q) = (
            b[cl(j as isize + o as isize - 1)],
            b[cl(j as isize + o as isize)],
        );
        a[j] = f(x[j], p, q);
    }
    let lo = start + o - 1;
    for (((y, &x), &p), &q) in a[start..end]
        .iter_mut()
        .zip(&x[start..end])
        .zip(&b[lo..lo + end - start])
        .zip(&b[lo + 1..lo + 1 + end - start])
    {
        *y = f(x, p, q);
    }
}

/// `x[i] = f(x[i], a[i], b[i])`, each chunk read whole before it is written.
#[inline(always)]
pub(crate) fn rows3<T: Copy, F: Fn(T, T, T) -> T>(x: &mut [T], a: &[T], b: &[T], f: F) {
    let n = x.len().min(a.len()).min(b.len());
    let (x, a, b) = (&mut x[..n], &a[..n], &b[..n]);
    let (xs, tail) = x.as_chunks_mut::<16>();
    let k = n - tail.len();
    for ((x, a), b) in xs
        .iter_mut()
        .zip(a.as_chunks::<16>().0)
        .zip(b.as_chunks::<16>().0)
    {
        let (a, b, mut v) = (*a, *b, *x);
        for i in 0..16 {
            v[i] = f(v[i], a[i], b[i]);
        }
        *x = v;
    }
    for ((x, &a), &b) in tail.iter_mut().zip(&a[k..]).zip(&b[k..]) {
        *x = f(*x, a, b);
    }
}

pub(crate) fn vlift<T: Copy + Send + Sync, F: Fn(T, T, T) -> T + Sync>(
    a: &mut [T],
    b: &[T],
    w: usize,
    o: usize,
    f: F,
) {
    let nb = b.len() / w;
    let cl = |i: isize| i.clamp(0, nb as isize - 1) as usize;
    for (j, row) in a.chunks_mut(w).enumerate() {
        let p = cl(j as isize + o as isize - 1) * w;
        let q = cl(j as isize + o as isize) * w;
        for ((x, &p), &q) in row.iter_mut().zip(&b[p..p + w]).zip(&b[q..q + w]) {
            *x = f(*x, p, q);
        }
    }
}

pub(crate) struct Strips<T> {
    width: usize,
    parts: Vec<(usize, Vec<T>, Vec<T>)>,
}

impl<T: Copy + Default + Send + Sync> Strips<T> {
    pub(crate) fn new<'a, S, F>(w: usize, nlo: usize, nhi: usize, src: S, f: F) -> Strips<T>
    where
        T: 'a,
        S: Fn(bool, usize) -> &'a [T] + Sync,
        F: Fn(&mut [T], &mut [T], usize) + Sync,
    {
        let width = (32768 / (nlo + nhi).max(1)).clamp(16, w.max(16)) / 8 * 8;
        let parts = (0..w.div_ceil(width))
            .into_par_iter()
            .map(|s| {
                let x0 = s * width;
                let sw = width.min(w - x0);
                let gather = |hi: bool, n: usize| {
                    let mut v = Vec::with_capacity(n * sw);
                    for j in 0..n {
                        v.extend_from_slice(&src(hi, j)[x0..x0 + sw]);
                    }
                    v
                };
                let mut lo = gather(false, nlo);
                let mut hi = gather(true, nhi);
                f(&mut lo, &mut hi, sw);
                (x0, lo, hi)
            })
            .collect();
        Strips { width, parts }
    }

    pub(crate) fn row(&self, hi: bool, j: usize, out: &mut [T]) {
        for (x0, lo, h) in &self.parts {
            let sw = self.width.min(out.len() - x0);
            let src = if hi { h } else { lo };
            out[*x0..x0 + sw].copy_from_slice(&src[j * sw..j * sw + sw]);
        }
    }
}

/// A plane of samples that several threads write at once, each its own rows or parts of rows: a
/// slice's memory without the borrow that would keep it to one thread.
pub(crate) struct Rows<T> {
    ptr: *mut T,
    width: usize,
    len: usize,
}

impl<T> Clone for Rows<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Rows<T> {}

// SAFETY: a `Rows` stands for the `&mut [T]` it was made from, which may go to another thread when
// `T` may.
unsafe impl<T: Send> Send for Rows<T> {}
// SAFETY: threads that share a `Rows` take segments that do not overlap; that is the contract of
// `segment`, and `line` is used only on rows no one is writing.
unsafe impl<T: Send> Sync for Rows<T> {}

impl<T> Rows<T> {
    pub(crate) fn new(data: &mut [T], width: usize) -> Self {
        Rows {
            ptr: data.as_mut_ptr(),
            width,
            len: data.len(),
        }
    }

    #[allow(clippy::mut_from_ref)]
    pub(crate) fn segment(&self, x0: usize, y: usize, n: usize) -> &mut [T] {
        let at = y * self.width + x0;
        assert!(x0 + n <= self.width && at + n <= self.len);
        // SAFETY: the assertion keeps the range inside the plane; no other segment handed out
        // overlaps it, which callers see to by taking each place once.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(at), n) }
    }

    pub(crate) fn line(&self, x0: usize, y: usize, n: usize) -> &[T] {
        let at = y * self.width + x0;
        assert!(x0 + n <= self.width && at + n <= self.len);
        // SAFETY: the assertion keeps the range inside the plane, and its rows are finished.
        unsafe { std::slice::from_raw_parts(self.ptr.add(at), n) }
    }
}

#[inline(always)]
pub(super) fn vstep<T: Copy, F: Fn(T, T, T) -> T>(
    a: &mut [&mut [T]],
    b: &[&mut [T]],
    j: isize,
    o: usize,
    f: &F,
) {
    if j < 0 || j as usize >= a.len() {
        return;
    }
    let nb = b.len() as isize;
    let p = &b[(j + o as isize - 1).clamp(0, nb - 1) as usize];
    let q = &b[(j + o as isize).clamp(0, nb - 1) as usize];
    for ((x, &p), &q) in a[j as usize].iter_mut().zip(p.iter()).zip(q.iter()) {
        *x = f(*x, p, q);
    }
}

/// [`vstep`] of lifting step `s` through [`Fast::step`], for samples whose step has a
/// vector kernel that a closure over single samples would not be compiled into.
#[inline(always)]
pub(super) fn vrow<T: Fast>(s: usize, a: &mut [&mut [T]], b: &[&mut [T]], j: isize, o: usize) {
    if j < 0 || j as usize >= a.len() {
        return;
    }
    let nb = b.len() as isize;
    let at = |i: isize| &*b[i.clamp(0, nb - 1) as usize];
    T::step(s, a[j as usize], at(j + o as isize - 1), at(j + o as isize));
}

#[inline(always)]
fn vscale<T: Copy + std::ops::MulAssign>(rows: &mut [&mut [T]], j: isize, k: T) {
    if j >= 0 && (j as usize) < rows.len() {
        rows[j as usize].iter_mut().for_each(|x| *x *= k);
    }
}

/// Interleaves the first pairs of 16-bit `l` and `h` into `d` with the vector unit, where
/// samples are that size and it is there; returns the pairs done.
#[inline(always)]
fn pairs16<T: Copy>(d: &mut [T], l: &[T], h: &[T]) -> usize {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_feature = "simd128"
    ))]
    if size_of::<T>() == 2 && align_of::<T>() == 2 && super::fixed::vectors() {
        let n = (d.len() / 2).min(l.len()).min(h.len());
        // SAFETY: samples of 16 bits move as such whatever they mean; `d` holds two for
        // each pair taken; `vectors` has seen to it that the vector unit is there.
        return unsafe {
            let (l, h) = (
                std::slice::from_raw_parts(l.as_ptr().cast::<i16>(), n),
                std::slice::from_raw_parts(h.as_ptr().cast::<i16>(), n),
            );
            super::fixed::wide::interleave(d.as_mut_ptr().cast(), l, h)
        };
    }
    let _ = (d, l, h);
    0
}

/// Low and high samples by turns into `d`, a low one first and last if `d` is odd.
#[inline(always)]
fn turns<T: Copy>(d: &mut [T], l: &[T], h: &[T]) {
    let done = pairs16(d, l, h);
    for (pair, (&a, &b)) in d
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(l.iter().zip(h))
        .skip(done)
    {
        pair[0] = a;
        pair[1] = b;
    }
    if d.len() % 2 == 1 {
        d[d.len() - 1] = l[l.len() - 1];
    }
}

#[inline(always)]
pub(crate) fn interleave_row<T: Copy>(d: &mut [T], l: &[T], h: &[T], p: usize) {
    if p == 0 {
        return turns(d, l, h);
    }
    d[0] = h[0];
    turns(&mut d[1..], l, &h[1..]);
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Level {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) nl: usize,
    pub(crate) nlv: usize,
    pub(crate) px: usize,
    pub(crate) py: usize,
    /// The level splits across and down; a Part 2 level may split one way only.
    pub(crate) xs: bool,
    pub(crate) ys: bool,
}

/// Synthesises level `l` in `buf` and writes its rows into the low-low quadrant of `dst`,
/// the level above. `scaled` is as [`Bands::scaled`].
pub(crate) fn synth_level<T: Fast>(
    buf: &mut [T],
    l: Level,
    dst: &mut [T],
    next: Level,
    (cx, cy): (usize, usize),
    scaled: bool,
) {
    lift_level(buf, l, scaled);
    let buf = &*buf;
    dst.par_chunks_mut(next.w)
        .take(next.nlv)
        .enumerate()
        .with_min_len(super::task(next.w))
        .for_each_init(Vec::new, |tmp, (r, d)| {
            let d = &mut d[..next.nl];
            if next.nl == l.w {
                level_row(buf, l, cy + r, d);
            } else {
                tmp.resize(l.w, T::default());
                level_row(buf, l, cy + r, tmp);
                d.copy_from_slice(&tmp[cx..cx + next.nl]);
            }
            if scaled {
                T::gain(d);
            }
        });
}

/// Where row `r` of level `l` lies in a lifted buffer, which holds the low rows first.
pub(crate) fn level_at(l: Level, r: usize) -> usize {
    if !l.ys {
        r
    } else if (r + l.py).is_multiple_of(2) {
        (r - l.py) / 2
    } else {
        l.nlv + (r + l.py - 1) / 2
    }
}

pub(crate) fn level_row<T: Copy>(buf: &[T], l: Level, r: usize, out: &mut [T]) {
    let s = &buf[level_at(l, r) * l.w..][..l.w];
    if !l.xs {
        return out.copy_from_slice(s);
    }
    interleave_row(out, &s[..l.nl], &s[l.nl..], l.px);
}

/// Rows of a level small enough to be listed on the stack.
const SMALL: usize = 64;

pub(crate) fn lift_level<T: Fast>(buf: &mut [T], l: Level, scaled: bool) {
    let Level {
        w,
        h,
        nl,
        nlv,
        px,
        py,
        xs,
        ys,
    } = l;
    buf.par_chunks_mut(w)
        .with_min_len(super::task(w))
        .filter(|_| xs)
        .for_each(|row| {
            wide(
                #[inline(always)]
                || {
                    let (lo, hi) = row.split_at_mut(nl);
                    match scaled {
                        _ if w == 1 => T::lone(row, px == 1, scaled),
                        true => T::hlift(lo, hi, px),
                        false => T::hsynth(lo, hi, px),
                    }
                },
            )
        });
    if !ys {
        return;
    }
    if h == 1 {
        return T::lone(buf, py == 1, scaled);
    }
    let sw = w.div_ceil(rayon::current_num_threads()).clamp(64, 1024) / 8 * 8;
    let rows = Rows::new(buf, w);
    let tall = h.max(1) * sw;
    (0..w.div_ceil(sw))
        .into_par_iter()
        .with_min_len(super::task(tall))
        .for_each(|s| {
            let x0 = s * sw;
            let n = sw.min(w - x0);
            let lift = |all: &mut [&mut [T]]| {
                let (lo, hi) = all.split_at_mut(nlv);
                wide(
                    #[inline(always)]
                    || match scaled {
                        true => T::vlift_rows(lo, hi, py),
                        false => T::vsynth_rows(lo, hi, py),
                    },
                )
            };
            // The rows of a small level are listed on the stack.
            if h <= SMALL {
                let mut all: [&mut [T]; SMALL] = std::array::from_fn(|j| {
                    if j < h {
                        rows.segment(x0, j, n)
                    } else {
                        &mut []
                    }
                });
                return lift(&mut all[..h]);
            }
            let mut all: Vec<&mut [T]> = (0..h).map(|j| rows.segment(x0, j, n)).collect();
            lift(&mut all);
        });
}

#[derive(Debug, Clone, Copy, Default)]
struct Progress {
    loaded: usize,
    done: [usize; 4],
    out: usize,
}

// A level split across only has no high rows: every row it loads is ready as it is.
impl Level {
    fn lows(&self, t: usize) -> usize {
        if !self.ys {
            return t;
        }
        (t + 1 - self.py) / 2
    }

    fn total(&self) -> [usize; 2] {
        [self.nlv, self.h - self.nlv]
    }

    fn offset(&self, s: usize) -> usize {
        (s & 1) ^ self.py
    }

    fn locate(&self, t: usize) -> (usize, usize) {
        if !self.ys {
            (0, t)
        } else if (t + self.py).is_multiple_of(2) {
            (0, (t - self.py) / 2)
        } else {
            (1, (t + self.py) / 2)
        }
    }

    fn advance<T: Fast>(&self, p: &mut Progress) {
        if !self.ys {
            return;
        }
        let total = self.total();
        let lows = self.lows(p.loaded);
        let n = [lows, p.loaded - lows];
        for s in 0..T::STEPS {
            let b = s & 1;
            let own = if s >= 2 { p.done[s - 2] } else { n[b] };
            let other = if s >= 1 { p.done[s - 1] } else { n[1 - b] };
            let reach = if other >= total[1 - b] {
                total[b]
            } else {
                other.saturating_sub(self.offset(s))
            };
            p.done[s] = own.min(reach);
        }
    }

    fn ready<T: Fast>(&self, p: &Progress) -> usize {
        if !self.ys {
            return p.loaded.min(self.h);
        }
        let (e, o) = (p.done[T::STEPS - 2], p.done[T::STEPS - 1]);
        (2 * e + self.py).min(2 * o + 1 - self.py).min(self.h)
    }

    fn need<T: Fast>(&self, mut p: Progress, y: usize) -> usize {
        while self.ready::<T>(&p) < y && p.loaded < self.h {
            p.loaded += 1;
            self.advance::<T>(&mut p);
        }
        p.loaded
    }

    fn oldest<T: Fast>(&self, p: &Progress) -> [usize; 2] {
        if !self.ys {
            return [p.out, 0];
        }
        let total = self.total();
        let lows = self.lows(p.out);
        let mut m = [lows, p.out - lows];
        for (s, &d) in p.done[..T::STEPS].iter().enumerate() {
            let b = s & 1;
            if d < total[b] {
                m[b] = m[b].min(d);
                m[1 - b] = m[1 - b].min((d + self.offset(s)).saturating_sub(1));
            }
        }
        m
    }
}

/// Rows loaded at a time: few enough that the lines just lifted along are still close by
/// when they are lifted down.
const ROWS: usize = 4;

/// Steps a sweep takes at a time.
const SWEEP: usize = 16;

/// Columns a sweep takes through every step before the next ones.
const SPAN: usize = 64;

/// A lifting step for a sweep: the step, its row and the two rows next to it.
pub type Op<T> = (usize, *mut T, *const T, *const T);

/// Largest magnitude, sums of two neighbours included, that one level of reversible
/// synthesis reaches from a low-low band bounded by `ll` and its three high bands, and the
/// bound on what the level puts out.
pub(crate) fn level_reach(ll: u64, high: [u64; 3]) -> (u64, u64) {
    let mut top = 0;
    let mut lift = |lo: u64, hi: u64| {
        let l = lo + (2 * hi + 2) / 4;
        let h = hi + l;
        top = top.max(2 * hi + 2).max(2 * l).max(h);
        l.max(h)
    };
    let low = lift(ll, high[0]);
    let high = lift(high[1], high[2]);
    let out = lift(low, high);
    (top.max(out), out)
}

/// Band rows a [`Chain`] synthesises.
pub(crate) trait Bands<T>: Sync {
    /// Loads row `j` of the low (0) or high (1) band of level `k` into `row`, leaving the
    /// low-low quadrant of levels above the first untouched; returns whether what it loaded
    /// of the low half and of the high half is all zero.
    fn fill(&self, k: usize, b: usize, j: usize, row: &mut [T]) -> [bool; 2];

    /// The low and high halves of that row where they can be read in place instead.
    fn view(&self, _k: usize, _b: usize, _j: usize) -> [Option<&[T]>; 2] {
        [None, None]
    }

    /// Bounds on the magnitudes of the lowest band and of the three high bands of level `k`
    /// among the rows that can be loaded so far.
    fn peaks(&self, _k: usize) -> [u64; 4] {
        [0; 4]
    }

    /// Whether band rows come with the scaling of irreversible synthesis already in them:
    /// the lowest band by [`Fast::GAIN`] and the high-high bands by its inverse. Rows then
    /// take only the lifting steps, and what a level hands up is scaled by the gain.
    fn scaled(&self) -> bool {
        false
    }
}

impl<T, F: Fn(usize, usize, usize, &mut [T]) -> bool + Sync> Bands<T> for F {
    fn fill(&self, k: usize, b: usize, j: usize, row: &mut [T]) -> [bool; 2] {
        [self(k, b, j, row); 2]
    }
}

struct Lift<T> {
    l: Level,
    cap: [usize; 2],
    ring: [Vec<T>; 2],
    zero: [Vec<bool>; 2],
    at: Progress,
    /// Or of the magnitudes the level below has put into the low rows, for 16-bit samples.
    peak: u64,
}

impl<T: Fast> Lift<T> {
    fn new(l: Level, cap: [usize; 2]) -> Self {
        let cap = cap.map(|c| c.max(1));
        Lift {
            l,
            cap,
            ring: Default::default(),
            zero: cap.map(|c| vec![false; c]),
            at: Progress::default(),
            peak: 0,
        }
    }

    /// The rings, made when a level first runs: the thread that lifts it then clears and
    /// first touches them, not the thread that planned the chain.
    fn rows(&mut self) -> [Rows<T>; 2] {
        let (w, cap) = (self.l.w, self.cap);
        if self.ring[0].is_empty() {
            self.ring = cap.map(|c| vec![T::default(); c * w]);
        }
        let [a, b] = &mut self.ring;
        [Rows::new(a, w), Rows::new(b, w)]
    }

    fn load(&mut self, k: usize, to: usize, src: &impl Bands<T>) {
        let (l, cap) = (self.l, self.cap);
        let scaled = src.scaled();
        let rows = self.rows();
        for t in self.at.loaded..to {
            let (b, j) = l.locate(t);
            let slot = j % cap[b];
            let row = rows[b].segment(0, slot, l.w);
            let view = match src.view(k, b, j) {
                [lv, Some(hv)] if (lv.is_some() || k > 0 && b == 0) && 0 < l.nl && l.nl < l.w => {
                    Some((lv, hv))
                }
                _ => None,
            };
            // What a row takes before it is lifted down: the vertical factor where it does not
            // carry it already, or all there is to a level one row high.
            let down = |row: &mut [T]| match l.h {
                _ if !l.ys => {}
                1 => T::lone(row, l.py == 1, scaled),
                _ if !scaled => T::scale(b == 1, row),
                _ => {}
            };
            if let Some((lv, hv)) = view {
                wide(
                    #[inline(always)]
                    || {
                        let (lo, hi) = row.split_at_mut(l.nl);
                        if scaled {
                            if let Some(lv) = lv {
                                lo.copy_from_slice(lv);
                            }
                            hi.copy_from_slice(hv);
                            T::hlift(lo, hi, l.px);
                        } else {
                            T::hsynth_from(lv, hv, lo, hi, l.px);
                        }
                        down(row);
                    },
                );
                self.zero[b][slot] = false;
                continue;
            }
            let [low, high] = src.fill(k, b, j, row);
            let zero = low && high && (k == 0 || b == 1 || self.zero[0][slot]);
            if !zero {
                wide(
                    #[inline(always)]
                    || {
                        let (lo, hi) = row.split_at_mut(l.nl);
                        match (scaled || T::GAIN == 1.0, high) {
                            _ if !l.xs => {}
                            _ if l.w == 1 => T::lone(row, l.px == 1, scaled),
                            (true, true) => T::hlift_flat(lo, hi, l.px),
                            (true, false) => T::hlift(lo, hi, l.px),
                            _ => T::hsynth(lo, hi, l.px),
                        }
                        down(row);
                    },
                );
            }
            self.zero[b][slot] = zero;
        }
        let mut next = self.at;
        next.loaded = to;
        l.advance::<T>(&mut next);
        let (from, total) = (self.at, l.total());
        let mut ops: [Op<T>; SWEEP] =
            [(0, std::ptr::null_mut(), std::ptr::null(), std::ptr::null()); SWEEP];
        let mut n = 0;
        let run = |ops: &[Op<T>]| {
            wide(
                #[inline(always)]
                // SAFETY: every row is `l.w` samples of a ring, and a step's own row is in
                // the other ring than its neighbours.
                || unsafe { T::sweep(ops, l.w) },
            )
        };
        // A level one row high has nothing to lift down.
        for s in (0..T::STEPS).filter(|_| l.h > 1 && l.ys) {
            let (b, o, last) = (s & 1, l.offset(s), total[1 - (s & 1)] - 1);
            let c = cap[1 - b];
            for j in from.done[s]..next.done[s] {
                // Zero neighbours leave a row as it is, whatever it holds.
                let near = [
                    (j + o).saturating_sub(1).min(last) % c,
                    (j + o).min(last) % c,
                ];
                let z = near.iter().all(|&r| self.zero[1 - b][r]);
                self.zero[b][j % cap[b]] &= z;
                if z {
                    continue;
                }
                if n == SWEEP {
                    run(&ops);
                    n = 0;
                }
                let [p, q] = near.map(|r| rows[1 - b].line(0, r, l.w).as_ptr());
                let x = rows[b].segment(0, j % cap[b], l.w).as_mut_ptr();
                ops[n] = (s, x, p, q);
                n += 1;
            }
        }
        run(&ops[..n]);
        self.at = next;
    }

    fn zero(&self, r: usize) -> bool {
        let (b, j) = self.l.locate(r);
        self.zero[b][j % self.cap[b]]
    }

    /// Samples `cx..` of row `r` in their order across the row, as many as `out` holds.
    #[inline(always)]
    fn part(&self, r: usize, cx: usize, out: &mut [T]) {
        let (b, j) = self.l.locate(r);
        let s = &self.ring[b][(j % self.cap[b]) * self.l.w..][..self.l.w];
        let (lo, hi) = s.split_at(self.l.nl);
        let (p, n) = (self.l.px, out.len());
        if n == 0 {
            return;
        }
        if !self.l.xs {
            return out.copy_from_slice(&s[cx..cx + n]);
        }
        // Whether the first sample is a high one, and where the low and high ones start.
        let q = (cx + p) % 2;
        let (a, b) = ((cx + p) / 2 + q - p, (cx + p) / 2);
        let (lows, highs) = ((n + 1 - q) / 2, (n + q) / 2);
        interleave_row(out, &lo[a..a + lows], &hi[b..b + highs], q);
    }

    fn emit(&mut self, to: usize, next: &mut Lift<T>, (cx, cy): (usize, usize), scaled: bool) {
        let (n, cap) = (next.l, next.cap[0]);
        let rows = next.rows();
        let me = &*self;
        let ys = me.at.out.max(cy)..to.min(cy + n.nlv);
        let mut peak = 0;
        ys.clone().for_each(|y| {
            let d = &mut rows[0].segment(0, (y - cy) % cap, n.w)[..n.nl];
            if me.zero(y) {
                return d.fill(T::default());
            }
            wide(
                #[inline(always)]
                || {
                    me.part(y, cx, d);
                    if scaled {
                        T::gain(d);
                    }
                    peak |= T::bits(d);
                },
            );
        });
        next.peak |= peak;
        for y in ys {
            next.zero[0][(y - cy) % cap] = self.zero(y);
        }
        self.at.out = to;
    }
}

/// The rows each level of a chain loads and completes in each batch, and the rows each
/// level's rings hold for that.
struct Plan {
    batches: Vec<Vec<(usize, usize)>>,
    caps: Vec<[usize; 2]>,
}

impl Plan {
    fn new<T: Fast>(levels: &[Level], crops: &[(usize, usize)], ys: &[usize]) -> Self {
        let n = levels.len();
        let mut at = vec![Progress::default(); n];
        let mut caps = vec![[0usize; 2]; n];
        let mut batches = Vec::with_capacity(ys.len());
        for &y in ys {
            let mut batch = vec![(0, 0); n];
            let mut want = y;
            for k in (0..n).rev() {
                let l = levels[k];
                let t = l.need::<T>(at[k], want);
                batch[k] = (t, want);
                if k > 0 {
                    want = (crops[k].1 + l.lows(t)).min(levels[k - 1].h);
                }
            }
            for (k, &(t, want)) in batch.iter().enumerate() {
                let l = levels[k];
                let old = l.oldest::<T>(&at[k]);
                let lows = l.lows(t);
                caps[k][0] = caps[k][0].max(lows.saturating_sub(old[0]));
                caps[k][1] = caps[k][1].max((t - lows).saturating_sub(old[1]));
                at[k].loaded = t;
                l.advance::<T>(&mut at[k]);
                at[k].out = want.max(at[k].out);
            }
            batches.push(batch);
        }
        Plan { batches, caps }
    }
}

/// A plan and what it was made for: the height, low rows, parity and crop of each level,
/// the steps of the kernel, and the rows each batch completes.
struct Planned {
    rows: Vec<[usize; 4]>,
    ys: Vec<usize>,
    plan: Arc<Plan>,
}

/// The plans of the chains made so far. Columns do not come into a plan, so chains over
/// the same rows, as those of the panels of a tile are, share one.
#[derive(Default)]
pub(crate) struct Plans(Vec<Planned>);

impl Plans {
    fn plan<T: Fast>(
        &mut self,
        levels: &[Level],
        crops: &[(usize, usize)],
        ys: &[usize],
    ) -> Arc<Plan> {
        let rows = levels
            .iter()
            .zip(crops)
            .map(|(l, c)| [l.h, l.nlv, l.py, c.1]);
        let rows: Vec<[usize; 4]> = rows.chain([[T::STEPS; 4]]).collect();
        if let Some(p) = self.0.iter().find(|p| p.rows == rows && p.ys == ys) {
            return p.plan.clone();
        }
        let plan = Arc::new(Plan::new::<T>(levels, crops, ys));
        self.0.push(Planned {
            rows,
            ys: ys.to_vec(),
            plan: plan.clone(),
        });
        plan
    }
}

/// Multi-level synthesis lifted line by line: each level keeps only the rows its lifting
/// steps still reach, and rows are pulled in batches whose sizes are fixed up front.
pub(crate) struct Chain<T> {
    lifts: Vec<Lift<T>>,
    crops: Vec<(usize, usize)>,
    plan: Arc<Plan>,
    /// Set once 16-bit samples may no longer hold a level exactly; nothing runs after.
    wide: bool,
    reach: u64,
}

impl<T: Fast> Chain<T> {
    /// Plans `levels` so that batch `i` completes the first `ys[i]` rows of the last level;
    /// level `k` reads its low-low quadrant from the previous output at `crops[k]`. A chain
    /// over the same rows as one that `plans` has seen takes its plan.
    pub(crate) fn new(
        plans: &mut Plans,
        levels: &[Level],
        crops: &[(usize, usize)],
        ys: &[usize],
    ) -> Self {
        let plan = plans.plan::<T>(levels, crops, ys);
        Chain {
            lifts: levels
                .iter()
                .zip(&plan.caps)
                .map(|(&l, &c)| Lift::new(l, c))
                .collect(),
            crops: crops.to_vec(),
            plan,
            wide: false,
            reach: 0,
        }
    }

    /// Whether a batch stopped short because 16-bit samples might have overflowed in it.
    pub(crate) fn wide(&self) -> bool {
        self.wide
    }

    /// Bound on the magnitudes of the last level's rows, for 16-bit samples.
    pub(crate) fn reach(&self) -> u64 {
        self.reach
    }

    /// How many levels the chain lifts.
    pub(crate) fn levels(&self) -> usize {
        self.lifts.len()
    }

    /// Bytes the rings of the levels take once they have run.
    pub(crate) fn bytes(&self) -> u64 {
        let ring = |l: &Lift<T>| (l.cap[0] + l.cap[1]) as u64 * l.l.w as u64;
        self.lifts.iter().map(ring).sum::<u64>() * size_of::<T>() as u64
    }

    /// Rows of the low and high bands of level `k` that batch `i` has read.
    pub(crate) fn reads(&self, i: usize, k: usize) -> [usize; 2] {
        let t = self.plan.batches[i][k].0;
        let lows = self.lifts[k].l.lows(t);
        [lows, t - lows]
    }

    /// Runs batch `i`, loading band rows from `src`.
    pub(crate) fn run(&mut self, i: usize, src: &impl Bands<T>) {
        for k in 0..self.lifts.len() {
            self.run_level(i, k, src);
        }
    }

    /// Runs level `k` in batch `i`; levels run in order.
    fn run_level(&mut self, i: usize, k: usize, src: &impl Bands<T>) {
        if size_of::<T>() == 2 && !self.wide {
            // Each level starts from what the level below actually put out, so the bound
            // does not compound from level to level as one over all of them would.
            let [ll, high @ ..] = src.peaks(k);
            let low = if k == 0 { ll } else { self.lifts[k].peak };
            let (top, out) = T::reach(low, high);
            self.wide = top > i16::MAX as u64;
            self.reach = out;
        }
        if self.wide {
            return;
        }
        let (t, want) = self.plan.batches[i][k];
        let (lower, upper) = self.lifts.split_at_mut(k + 1);
        let lift = &mut lower[k];
        let mut at = lift.at.loaded;
        loop {
            at = (at + ROWS).min(t);
            lift.load(k, at, src);
            if at >= t {
                break;
            }
        }
        match upper.first_mut() {
            Some(next) => lift.emit(want, next, self.crops[k + 1], src.scaled()),
            None => lift.at.out = want,
        }
    }

    /// Whether row `r` of the last level is all zero; valid until the next batch runs.
    pub(crate) fn zero(&self, r: usize) -> bool {
        self.lifts.last().expect("levels").zero(r)
    }

    /// Row `r` of the last level with its low half first; valid until the next batch runs.
    pub(crate) fn line(&self, r: usize) -> (&[T], Level) {
        let lift = self.lifts.last().expect("levels");
        let (b, j) = lift.l.locate(r);
        (
            &lift.ring[b][(j % lift.cap[b]) * lift.l.w..][..lift.l.w],
            lift.l,
        )
    }
}

/// Sample type with vectorizable 5/3 or 9/7 synthesis.
pub trait Fast: Copy + Default + Send + Sync {
    /// Vertical lifting steps; even steps update low rows, odd steps high rows.
    const STEPS: usize;

    /// Horizontal lifting of low and high halves; `p` is the parity of the first sample.
    fn hsynth(lo: &mut [Self], hi: &mut [Self], p: usize);

    /// [`Fast::hsynth`] of the halves `ls` and `hs` into `lo` and `hi`; `lo` holds the low
    /// half already when `ls` is `None`.
    #[inline(always)]
    fn hsynth_from(ls: Option<&[Self]>, hs: &[Self], lo: &mut [Self], hi: &mut [Self], p: usize) {
        if let Some(ls) = ls {
            lo.copy_from_slice(ls);
        }
        hi.copy_from_slice(hs);
        Self::hsynth(lo, hi, p);
    }
    /// Vertical lifting of rows `w` wide; `p` is the parity of the first row.
    fn vsynth(lo: &mut [Self], hi: &mut [Self], w: usize, p: usize);
    /// Vertical lifting over row slices; `p` is the parity of the first row.
    fn vsynth_rows(lo: &mut [&mut [Self]], hi: &mut [&mut [Self]], p: usize);
    /// Vertical lifting step `s` of one row from its two neighbours in the other band.
    fn step(s: usize, x: &mut [Self], a: &[Self], b: &[Self]);
    /// Runs `ops`, in order, on one run of columns after another of rows `n` long, so that
    /// every step that is ready goes over a run while it is close.
    ///
    /// # Safety
    /// The rows of `ops` hold `n` samples, and no step's row is one of its neighbours.
    #[inline(always)]
    unsafe fn sweep(ops: &[Op<Self>], n: usize) {
        // SAFETY: the caller's.
        unsafe { spans(ops, n) }
    }
    /// Scales a horizontally synthesized low or `high` row before vertical lifting.
    fn scale(high: bool, x: &mut [Self]);
    /// Synthesis along lines of one sample, the `high` one where it is odd: the sample as it
    /// is, or half of it. `scaled` samples carry the factor lifting would have taken out
    /// along them, which comes out here instead.
    fn lone(x: &mut [Self], high: bool, scaled: bool);
    /// Or of the magnitudes of `x`, for integer samples.
    #[inline(always)]
    fn bits(_x: &[Self]) -> u64 {
        0
    }
    /// What [`Fast::hsynth`] and then [`Fast::scale`] multiply a low sample of a low row by.
    const GAIN: f64 = 1.0;
    /// [`Fast::hsynth`] without its scaling.
    #[inline(always)]
    fn hlift(lo: &mut [Self], hi: &mut [Self], p: usize) {
        Self::hsynth(lo, hi, p)
    }
    /// [`Fast::hlift`] of a row whose high half is all zero.
    #[inline(always)]
    fn hlift_flat(lo: &mut [Self], hi: &mut [Self], p: usize) {
        Self::hlift(lo, hi, p)
    }
    /// Scales a low row by [`Fast::GAIN`].
    #[inline(always)]
    fn gain(_x: &mut [Self]) {}
    /// [`Fast::vsynth_rows`] without its scaling.
    #[inline(always)]
    fn vlift_rows(lo: &mut [&mut [Self]], hi: &mut [&mut [Self]], p: usize) {
        Self::vsynth_rows(lo, hi, p)
    }
    /// `x` as a sample of this type holds it.
    fn held(x: f64) -> f64 {
        x
    }
    /// Bounds on what one level of synthesis forms from a lowest band within `ll` and three
    /// high bands within `high`, for samples that hold only so much: on every sample and
    /// neighbour sum, and on the samples the level puts out.
    #[inline(always)]
    fn reach(_ll: u64, _high: [u64; 3]) -> (u64, u64) {
        (0, 0)
    }
}

/// [`Fast::sweep`] through [`Fast::step`], a run of columns at a time.
///
/// # Safety
/// As [`Fast::sweep`].
#[inline(always)]
unsafe fn spans<T: Fast>(ops: &[Op<T>], n: usize) {
    for at in (0..n).step_by(SPAN) {
        let m = SPAN.min(n - at);
        for &(s, x, a, b) in ops {
            // SAFETY: the caller's, for a part of each row.
            let (x, a, b) = unsafe {
                (
                    std::slice::from_raw_parts_mut(x.add(at), m),
                    std::slice::from_raw_parts(a.add(at), m),
                    std::slice::from_raw_parts(b.add(at), m),
                )
            };
            T::step(s, x, a, b);
        }
    }
}

/// The 9/7 steps of 32-bit floats a unit at a time, as [`super::fixed`] takes its 16-bit
/// samples: every step that is ready goes over a few columns of a unit's rows while they are
/// in registers, so a sample is read and written once a sweep and not once a step.
trait Fused: Fast {
    /// [`Fast::sweep`] of `ops` where they make up units; whether they did.
    ///
    /// # Safety
    /// As [`Fast::sweep`].
    #[inline(always)]
    unsafe fn fused(_ops: &[Op<Self>], _n: usize) -> bool {
        false
    }
}

impl Fused for f64 {}

impl Fused for f32 {
    #[inline(always)]
    unsafe fn fused(ops: &[Op<f32>], n: usize) -> bool {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if super::simd::vectors()
            && let Some((units, m, first)) = super::fixed::units(ops)
        {
            let c = [DELTA, GAMMA, BETA, ALPHA].map(|c| -c as f32);
            // SAFETY: the units are the ops, in an order that reads and writes every
            // row as theirs does; `vectors` has seen to the vector unit.
            let done = unsafe { fused::units(&units[..m], first, n, c) };
            for i in done..n {
                for u in &units[..m] {
                    // SAFETY: the caller's.
                    unsafe {
                        let p = u.map(|p| p.cast::<f32>().wrapping_add(i));
                        *p[0] = (*p[1] + *p[2]).madd(c[first], *p[0]);
                        let (mut before, mut at) = (p[0], p[1]);
                        for s in first + 1..4 {
                            let next = p[s - first + 2];
                            *at = (*next + *before).madd(c[s], *at);
                            (before, at) = (at, next);
                        }
                    }
                }
            }
            return true;
        }
        let _ = (ops, n);
        false
    }
}

#[cfg(target_arch = "aarch64")]
mod fused {
    use super::super::fixed::Unit;
    use std::arch::aarch64::*;

    /// The steps from `first` on of each unit over rows of `n` floats, with multipliers `c`;
    /// returns the samples done, the whole vectors.
    ///
    /// # Safety
    /// As [`super::Fast::sweep`] for the ops the units are made of, whose rows are floats.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn units(units: &[Unit], first: usize, n: usize, c: [f32; 4]) -> usize {
        let done = n / 4 * 4;
        let c = c.map(|c| vdupq_n_f32(c));
        let step = |x: float32x4_t, a: float32x4_t, b: float32x4_t, s: usize| {
            vfmaq_f32(x, vaddq_f32(a, b), c[s])
        };
        for at in (0..done).step_by(128) {
            let end = done.min(at + 128);
            for u in units {
                let mut i = at;
                while i < end {
                    // SAFETY: the caller's: every row holds `n` samples.
                    unsafe {
                        let row = |k: usize| u[k].cast::<f32>().add(i);
                        let (a, b) = (vld1q_f32(row(1)), vld1q_f32(row(2)));
                        let x = step(vld1q_f32(row(0)), a, b, first);
                        vst1q_f32(row(0), x);
                        let p = vld1q_f32(row(3));
                        let a = step(a, p, x, first + 1);
                        vst1q_f32(row(1), a);
                        let q = vld1q_f32(row(4));
                        let p = step(p, q, a, first + 2);
                        vst1q_f32(row(3), p);
                        if first == 0 {
                            let r = vld1q_f32(row(5));
                            vst1q_f32(row(4), step(q, r, p, 3));
                        }
                    }
                    i += 4;
                }
            }
        }
        done
    }
}

#[cfg(target_arch = "x86_64")]
mod fused {
    use super::super::fixed::Unit;
    use std::arch::x86_64::*;

    /// The steps from `first` on of each unit over rows of `n` floats, with multipliers `c`;
    /// returns the samples done, the whole vectors.
    ///
    /// # Safety
    /// As [`super::Fast::sweep`] for the ops the units are made of, whose rows are floats;
    /// AVX2 and FMA are there.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn units(units: &[Unit], first: usize, n: usize, c: [f32; 4]) -> usize {
        let done = n / 8 * 8;
        let c = c.map(|c| _mm256_set1_ps(c));
        let step = |x: __m256, a: __m256, b: __m256, s: usize| {
            _mm256_fmadd_ps(_mm256_add_ps(a, b), c[s], x)
        };
        for at in (0..done).step_by(128) {
            let end = done.min(at + 128);
            for u in units {
                let mut i = at;
                while i < end {
                    // SAFETY: the caller's: every row holds `n` samples.
                    unsafe {
                        let row = |k: usize| u[k].cast::<f32>().add(i);
                        let (a, b) = (_mm256_loadu_ps(row(1)), _mm256_loadu_ps(row(2)));
                        let x = step(_mm256_loadu_ps(row(0)), a, b, first);
                        _mm256_storeu_ps(row(0), x);
                        let p = _mm256_loadu_ps(row(3));
                        let a = step(a, p, x, first + 1);
                        _mm256_storeu_ps(row(1), a);
                        let q = _mm256_loadu_ps(row(4));
                        let p = step(p, q, a, first + 2);
                        _mm256_storeu_ps(row(3), p);
                        if first == 0 {
                            let r = _mm256_loadu_ps(row(5));
                            _mm256_storeu_ps(row(4), step(q, r, p, 3));
                        }
                    }
                    i += 8;
                }
            }
        }
        done
    }
}

/// A multiply-add of one rounding for WebAssembly's vector unit, which has none: made of
/// doubles, as [`once`] makes it a sample at a time. It takes as long as that does, so the
/// lifting is left to the plain loops; the colour transform, which packs bytes after it, uses it.
#[cfg(target_feature = "simd128")]
pub(super) mod fused {
    use std::arch::wasm32::*;

    /// `x * m + a` of two doubles that came from floats, rounded so that narrowing the sum
    /// to floats rounds the exact one once.
    #[inline(always)]
    fn odd(x: v128, m: v128, a: v128) -> v128 {
        let zero = f64x2_splat(0.0);
        let p = f64x2_mul(x, m);
        let s = f64x2_add(p, a);
        let t = f64x2_sub(s, p);
        let lost = f64x2_add(f64x2_sub(p, f64x2_sub(s, t)), f64x2_sub(a, t));
        let even = i64x2_eq(v128_and(s, i64x2_splat(1)), i64x2_splat(0));
        let sticky = v128_and(f64x2_gt(f64x2_abs(lost), zero), even);
        // One up where what was lost points away from zero, one down where towards it.
        let away = v128_not(v128_xor(f64x2_gt(lost, zero), f64x2_gt(s, zero)));
        let by = i64x2_sub(v128_and(away, i64x2_splat(2)), i64x2_splat(1));
        i64x2_add(s, v128_and(sticky, by))
    }

    /// `x * m + a` of four floats with one rounding.
    #[inline(always)]
    pub(in super::super) fn madd(x: v128, m: v128, a: v128) -> v128 {
        let low = |v: v128| f64x2_promote_low_f32x4(v);
        let high = |v: v128| f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v, v));
        let l = f32x4_demote_f64x2_zero(odd(low(x), low(m), low(a)));
        let h = f32x4_demote_f64x2_zero(odd(high(x), high(m), high(a)));
        i32x4_shuffle::<0, 1, 4, 5>(l, h)
    }

    #[test]
    fn four_floats_round_as_one() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for round in 0..1_000_000 {
            let v: [[f32; 4]; 3] = std::array::from_fn(|_| {
                std::array::from_fn(|_| match round % 2 {
                    0 => f32::from_bits(next() as u32),
                    _ => (next() as i32 >> 8) as f32 * 0.001,
                })
            });
            let [x, m, a] = v.map(|v| f32x4(v[0], v[1], v[2], v[3]));
            let got = madd(x, m, a);
            for k in 0..4 {
                let want = super::once(v[0][k], v[1][k], v[2][k]);
                let got = [
                    f32x4_extract_lane::<0>(got),
                    f32x4_extract_lane::<1>(got),
                    f32x4_extract_lane::<2>(got),
                    f32x4_extract_lane::<3>(got),
                ][k];
                assert!(
                    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                    "{:e} * {:e} + {:e}: {got:e} for {want:e}",
                    v[0][k],
                    v[1][k],
                    v[2][k]
                );
            }
        }
    }
}

/// The reversible steps through the vector kernels of [`super::fixed`], which skip
/// stretches that lift to nothing, for the sample types and machines those take. Each
/// says whether it did the step.
trait Short: Sized {
    #[inline(always)]
    fn try_step(_s: usize, _x: &mut [Self], _a: &[Self], _b: &[Self]) -> bool {
        false
    }
    /// A step along a line, as [`super::fixed::along`] has it.
    #[inline(always)]
    fn try_along(_s: usize, _a: &mut [Self], _b: &[Self], _o: usize) -> bool {
        false
    }
    /// # Safety
    /// As [`Fast::sweep`].
    #[inline(always)]
    unsafe fn try_sweep(_ops: &[Op<Self>], _n: usize) -> bool {
        false
    }
}

impl Short for i32 {}

impl Short for i64 {}

impl Short for i16 {
    #[inline(always)]
    fn try_step(s: usize, x: &mut [i16], a: &[i16], b: &[i16]) -> bool {
        if super::fixed::vectors() {
            super::fixed::step::<i16>(s, x, a, b);
        }
        super::fixed::vectors()
    }
    #[inline(always)]
    fn try_along(s: usize, a: &mut [i16], b: &[i16], o: usize) -> bool {
        if super::fixed::vectors() {
            super::fixed::along::<i16>(s, a, b, o);
        }
        super::fixed::vectors()
    }
    #[inline(always)]
    unsafe fn try_sweep(ops: &[Op<i16>], n: usize) -> bool {
        if super::fixed::vectors() {
            // SAFETY: the caller's.
            unsafe { super::fixed::sweep::<i16, i16>(ops, n) };
        }
        super::fixed::vectors()
    }
}

/// Sample type with the forward transform as well.
pub trait Forward: Fast {
    /// Forward horizontal lifting of the even (`lo`) and odd (`hi`) samples of a line.
    fn hanalysis(lo: &mut [Self], hi: &mut [Self], p: usize);
    /// Forward vertical lifting step `s` of one row from its two neighbours in the other band.
    fn astep(s: usize, x: &mut [Self], a: &[Self], b: &[Self]);
    /// Scales a vertically analysed low or `high` row.
    fn ascale(high: bool, x: &mut [Self]);
}

macro_rules! reversible {
    ($($t:ty),*) => {$(
        impl Fast for $t {
    const STEPS: usize = 2;
    #[inline(always)]
    fn step(s: usize, x: &mut [$t], a: &[$t], b: &[$t]) {
        if <$t as Short>::try_step(s, x, a, b) {
            return;
        }
        let rows = x.iter_mut().zip(a).zip(b);
        if s == 0 {
            for ((x, &a), &b) in rows {
                *x = x.wrapping_sub(a.wrapping_add(b).wrapping_add(2) >> 2);
            }
        } else {
            for ((x, &a), &b) in rows {
                *x = x.wrapping_add(a.wrapping_add(b) >> 1);
            }
        }
    }
    #[inline(always)]
    unsafe fn sweep(ops: &[Op<$t>], n: usize) {
        // SAFETY: the caller's.
        unsafe {
            if !<$t as Short>::try_sweep(ops, n) {
                spans(ops, n)
            }
        }
    }
    #[inline(always)]
    fn scale(_: bool, _: &mut [$t]) {}
    fn lone(x: &mut [$t], high: bool, _: bool) {
        if high {
            x.iter_mut().for_each(|x| *x >>= 1);
        }
    }
    #[inline(always)]
    fn bits(x: &[$t]) -> u64 {
        x.iter().fold(0, |a, v| a | v.unsigned_abs()) as u64
    }
    #[inline(always)]
    fn reach(ll: u64, high: [u64; 3]) -> (u64, u64) {
        level_reach(ll, high)
    }
    #[inline(always)]
    fn vsynth_rows(lo: &mut [&mut [$t]], hi: &mut [&mut [$t]], p: usize) {
        let a = |x: $t, a: $t, b: $t| x.wrapping_sub(a.wrapping_add(b).wrapping_add(2) >> 2);
        let b = |x: $t, a: $t, b: $t| x.wrapping_add(a.wrapping_add(b) >> 1);
        for k in 0..=lo.len().max(hi.len()) as isize {
            vstep(lo, hi, k, p, &a);
            vstep(hi, lo, k - 1, 1 - p, &b);
        }
    }
    #[inline(always)]
    fn hsynth(lo: &mut [$t], hi: &mut [$t], p: usize) {
        if <$t as Short>::try_along(0, lo, hi, p) {
            <$t as Short>::try_along(1, hi, lo, 1 - p);
            return;
        }
        lift(lo, hi, p, |x, a, b| {
            x.wrapping_sub(a.wrapping_add(b).wrapping_add(2) >> 2)
        });
        lift(hi, lo, 1 - p, |x, a, b| {
            x.wrapping_add(a.wrapping_add(b) >> 1)
        });
    }
    #[inline(always)]
    fn hlift_flat(lo: &mut [$t], hi: &mut [$t], p: usize) {
        if <$t as Short>::try_along(1, hi, lo, 1 - p) {
            return;
        }
        lift(hi, lo, 1 - p, |x, a, b| {
            x.wrapping_add(a.wrapping_add(b) >> 1)
        });
    }
    #[inline(always)]
    fn hsynth_from(ls: Option<&[$t]>, hs: &[$t], lo: &mut [$t], hi: &mut [$t], p: usize) {
        let even = |x: $t, a: $t, b: $t| x.wrapping_sub(a.wrapping_add(b).wrapping_add(2) >> 2);
        match ls {
            Some(ls) => lift_from(lo, ls, hs, p, even),
            None => lift(lo, hs, p, even),
        }
        lift_from(hi, hs, lo, 1 - p, |x, a, b| {
            x.wrapping_add(a.wrapping_add(b) >> 1)
        });
    }
    fn vsynth(lo: &mut [$t], hi: &mut [$t], w: usize, p: usize) {
        vlift(lo, hi, w, p, |x, a, b| {
            x.wrapping_sub(a.wrapping_add(b).wrapping_add(2) >> 2)
        });
        vlift(hi, lo, w, 1 - p, |x, a, b| {
            x.wrapping_add(a.wrapping_add(b) >> 1)
        });
    }
}

        impl Forward for $t {
    fn hanalysis(lo: &mut [$t], hi: &mut [$t], p: usize) {
        lift(hi, lo, 1 - p, |x, a, b| {
            x.wrapping_sub(a.wrapping_add(b) >> 1)
        });
        lift(lo, hi, p, |x, a, b| {
            x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2)
        });
    }
    fn astep(s: usize, x: &mut [$t], a: &[$t], b: &[$t]) {
        let rows = x.iter_mut().zip(a).zip(b);
        if s == 0 {
            for ((x, &a), &b) in rows {
                *x = x.wrapping_sub(a.wrapping_add(b) >> 1);
            }
        } else {
            for ((x, &a), &b) in rows {
                *x = x.wrapping_add(a.wrapping_add(b).wrapping_add(2) >> 2);
            }
        }
    }
    fn ascale(_: bool, _: &mut [$t]) {}
        }
    )*};
}

reversible!(i32, i16, i64);

/// A sample of the irreversible 5/3 kernel (an ATK of two steps, a quarter and a half, with no
/// scaling): the reversible kernel's lifting in floating point, without its rounding.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(transparent)]
pub struct Irr53(pub f64);

/// [`Irr53`] in single precision, as the decoder works in unless asked to be precise.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(transparent)]
pub struct Irr53s(pub f32);

macro_rules! irr53 {
    ($($t:ident: $f:ty),*) => {$(
        impl $t {
            /// `v` read as samples of this kernel; the types share one layout.
            pub fn slice(v: &mut [$f]) -> &mut [$t] {
                // SAFETY: the type is a transparent float, so the slices have one layout.
                unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len()) }
            }

            /// `v` back as plain samples.
            pub fn plain(v: &mut [$t]) -> &mut [$f] {
                // SAFETY: as in `slice`.
                unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len()) }
            }

            /// The vector `v` taken over as samples of this kernel, without a copy.
            pub fn take(v: Vec<$f>) -> Vec<$t> {
                let mut v = std::mem::ManuallyDrop::new(v);
                // SAFETY: same layout and allocation; the original is not dropped.
                unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
            }

            /// The vector `v` handed back as plain samples, without a copy.
            pub fn give(v: Vec<$t>) -> Vec<$f> {
                let mut v = std::mem::ManuallyDrop::new(v);
                // SAFETY: as in `take`.
                unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
            }
        }

        impl Fast for $t {
            const STEPS: usize = 2;
            #[inline(always)]
            fn step(s: usize, x: &mut [$t], a: &[$t], b: &[$t]) {
                let even = |x: $t, a: $t, b: $t| $t(x.0 - 0.25 * (a.0 + b.0));
                let odd = |x: $t, a: $t, b: $t| $t(x.0 + 0.5 * (a.0 + b.0));
                for ((x, &a), &b) in x.iter_mut().zip(a).zip(b) {
                    *x = if s == 0 { even(*x, a, b) } else { odd(*x, a, b) };
                }
            }
            #[inline(always)]
            fn scale(_: bool, _: &mut [$t]) {}
            fn lone(x: &mut [$t], high: bool, _: bool) {
                if high {
                    x.iter_mut().for_each(|x| x.0 /= 2.0);
                }
            }
            #[inline(always)]
            fn vsynth_rows(lo: &mut [&mut [$t]], hi: &mut [&mut [$t]], p: usize) {
                let even = |x: $t, a: $t, b: $t| $t(x.0 - 0.25 * (a.0 + b.0));
                let odd = |x: $t, a: $t, b: $t| $t(x.0 + 0.5 * (a.0 + b.0));
                for k in 0..=lo.len().max(hi.len()) as isize {
                    vstep(lo, hi, k, p, &even);
                    vstep(hi, lo, k - 1, 1 - p, &odd);
                }
            }
            #[inline(always)]
            fn hsynth(lo: &mut [$t], hi: &mut [$t], p: usize) {
                lift(lo, hi, p, |x: $t, a: $t, b: $t| $t(x.0 - 0.25 * (a.0 + b.0)));
                lift(hi, lo, 1 - p, |x: $t, a: $t, b: $t| $t(x.0 + 0.5 * (a.0 + b.0)));
            }
            fn vsynth(lo: &mut [$t], hi: &mut [$t], w: usize, p: usize) {
                vlift(lo, hi, w, p, |x: $t, a: $t, b: $t| $t(x.0 - 0.25 * (a.0 + b.0)));
                vlift(hi, lo, w, 1 - p, |x: $t, a: $t, b: $t| $t(x.0 + 0.5 * (a.0 + b.0)));
            }
        }
    )*};
}

irr53!(Irr53: f64, Irr53s: f32);

macro_rules! irreversible {
    ($($t:ty),*) => {$(
        impl Fast for $t {
            const STEPS: usize = 4;
            #[inline(always)]
            fn step(s: usize, x: &mut [$t], a: &[$t], b: &[$t]) {
                let c = -[DELTA, GAMMA, BETA, ALPHA][s] as $t;
                for ((x, &a), &b) in x.iter_mut().zip(a).zip(b) {
                    *x = (a + b).madd(c, *x);
                }
            }
            #[inline(always)]
            unsafe fn sweep(ops: &[Op<$t>], n: usize) {
                // SAFETY: the caller's.
                unsafe {
                    if !<$t as Fused>::fused(ops, n) {
                        spans(ops, n)
                    }
                }
            }
            #[inline(always)]
            fn scale(high: bool, x: &mut [$t]) {
                let k = if high { 1.0 / K } else { K } as $t;
                x.iter_mut().for_each(|x| *x *= k);
            }
            fn lone(x: &mut [$t], high: bool, scaled: bool) {
                let k = match (high, scaled) {
                    (false, false) => return,
                    (true, false) => 0.5,
                    (false, true) => 1.0 / K,
                    (true, true) => K / 2.0,
                } as $t;
                x.iter_mut().for_each(|x| *x *= k);
            }
            #[inline(always)]
            fn vsynth_rows(lo: &mut [&mut [$t]], hi: &mut [&mut [$t]], p: usize) {
                let [d, g, be, al] = [DELTA, GAMMA, BETA, ALPHA].map(|c| -c as $t);
                let d = |x: $t, a: $t, b: $t| (a + b).madd(d, x);
                let g = |x: $t, a: $t, b: $t| (a + b).madd(g, x);
                let be = |x: $t, a: $t, b: $t| (a + b).madd(be, x);
                let al = |x: $t, a: $t, b: $t| (a + b).madd(al, x);
                for k in -2..=lo.len().max(hi.len()) as isize + 2 {
                    vscale(lo, k + 2, K as $t);
                    vscale(hi, k + 2, (1.0 / K) as $t);
                    vstep(lo, hi, k + 1, p, &d);
                    vstep(hi, lo, k, 1 - p, &g);
                    vstep(lo, hi, k - 1, p, &be);
                    vstep(hi, lo, k - 2, 1 - p, &al);
                }
            }
            #[inline(always)]
            fn hsynth(lo: &mut [$t], hi: &mut [$t], p: usize) {
                lo.iter_mut().for_each(|x| *x *= K as $t);
                hi.iter_mut().for_each(|x| *x *= (1.0 / K) as $t);
                Self::hlift(lo, hi, p);
            }
            const GAIN: f64 = K * K;
            #[inline(always)]
            fn hlift(lo: &mut [$t], hi: &mut [$t], p: usize) {
                let [d, g, be, al] = [DELTA, GAMMA, BETA, ALPHA].map(|c| -c as $t);
                lift(lo, hi, p, |x, a, b| (a + b).madd(d, x));
                lift(hi, lo, 1 - p, |x, a, b| (a + b).madd(g, x));
                lift(lo, hi, p, |x, a, b| (a + b).madd(be, x));
                lift(hi, lo, 1 - p, |x, a, b| (a + b).madd(al, x));
            }
            #[inline(always)]
            fn hlift_flat(lo: &mut [$t], hi: &mut [$t], p: usize) {
                let [g, be, al] = [GAMMA, BETA, ALPHA].map(|c| -c as $t);
                lift(hi, lo, 1 - p, |x, a, b| (a + b).madd(g, x));
                lift(lo, hi, p, |x, a, b| (a + b).madd(be, x));
                lift(hi, lo, 1 - p, |x, a, b| (a + b).madd(al, x));
            }
            #[inline(always)]
            fn gain(x: &mut [$t]) {
                x.iter_mut().for_each(|x| *x *= (K * K) as $t);
            }
            fn held(x: f64) -> f64 {
                x as $t as f64
            }
            #[inline(always)]
            fn vlift_rows(lo: &mut [&mut [$t]], hi: &mut [&mut [$t]], p: usize) {
                let [d, g, be, al] = [DELTA, GAMMA, BETA, ALPHA].map(|c| -c as $t);
                let d = |x: $t, a: $t, b: $t| (a + b).madd(d, x);
                let g = |x: $t, a: $t, b: $t| (a + b).madd(g, x);
                let be = |x: $t, a: $t, b: $t| (a + b).madd(be, x);
                let al = |x: $t, a: $t, b: $t| (a + b).madd(al, x);
                for k in -2..=lo.len().max(hi.len()) as isize + 2 {
                    vstep(lo, hi, k + 1, p, &d);
                    vstep(hi, lo, k, 1 - p, &g);
                    vstep(lo, hi, k - 1, p, &be);
                    vstep(hi, lo, k - 2, 1 - p, &al);
                }
            }
            fn vsynth(lo: &mut [$t], hi: &mut [$t], w: usize, p: usize) {
                let [d, g, be, al] = [DELTA, GAMMA, BETA, ALPHA].map(|c| -c as $t);
                lo.iter_mut().for_each(|x| *x *= K as $t);
                hi.iter_mut().for_each(|x| *x *= (1.0 / K) as $t);
                vlift(lo, hi, w, p, |x, a, b| (a + b).madd(d, x));
                vlift(hi, lo, w, 1 - p, |x, a, b| (a + b).madd(g, x));
                vlift(lo, hi, w, p, |x, a, b| (a + b).madd(be, x));
                vlift(hi, lo, w, 1 - p, |x, a, b| (a + b).madd(al, x));
            }
        }
        impl Forward for $t {
            fn hanalysis(lo: &mut [$t], hi: &mut [$t], p: usize) {
                let [al, be, g, d] = [ALPHA, BETA, GAMMA, DELTA].map(|c| c as $t);
                lift(hi, lo, 1 - p, |x, a, b| x + al * (a + b));
                lift(lo, hi, p, |x, a, b| x + be * (a + b));
                lift(hi, lo, 1 - p, |x, a, b| x + g * (a + b));
                lift(lo, hi, p, |x, a, b| x + d * (a + b));
                lo.iter_mut().for_each(|x| *x *= (1.0 / K) as $t);
                hi.iter_mut().for_each(|x| *x *= K as $t);
            }
            fn astep(s: usize, x: &mut [$t], a: &[$t], b: &[$t]) {
                let c = [ALPHA, BETA, GAMMA, DELTA][s] as $t;
                for ((x, &a), &b) in x.iter_mut().zip(a).zip(b) {
                    *x += c * (a + b);
                }
            }
            fn ascale(high: bool, x: &mut [$t]) {
                let k = if high { K } else { 1.0 / K } as $t;
                x.iter_mut().for_each(|x| *x *= k);
            }
        }
    )*};
}

irreversible!(f32, f64);

/// A single float of the 9/7 kernel on an Intel processor without the instruction that rounds
/// a multiply-add once. Its lifting is `f32`'s with every step by `once`, which gives the
/// same samples and is far quicker there than the library routine `f32` falls back on. It is
/// a type of its own so that what is built for processors with the instruction stays as it is.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(transparent)]
pub struct Soft(pub f32);

/// Whether [`Soft`] stands in for `f32`: the processor lacks the instruction.
#[cfg(target_arch = "x86_64")]
pub(crate) fn soft() -> bool {
    !is_x86_feature_detected!("fma")
}

#[cfg(target_arch = "x86_64")]
impl std::ops::MulAssign for Soft {
    #[inline(always)]
    fn mul_assign(&mut self, k: Soft) {
        self.0 *= k.0;
    }
}

#[cfg(target_arch = "x86_64")]
impl Soft {
    /// `x + c * (a + b)`, rounded once.
    #[inline(always)]
    fn lift(c: f32) -> impl Fn(Soft, Soft, Soft) -> Soft + Copy {
        move |x, a, b| Soft(once(a.0 + b.0, c, x.0))
    }

    /// `v` back as plain samples; the types share one layout.
    pub fn plain(v: &mut [Soft]) -> &mut [f32] {
        // SAFETY: the type is a transparent float, so the slices have one layout.
        unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len()) }
    }

    /// `v` read as plain samples.
    pub fn floats(v: &[Soft]) -> &[f32] {
        // SAFETY: as in `plain`.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) }
    }

    /// The vector `v` taken over as samples of this type, without a copy.
    pub fn take(v: Vec<f32>) -> Vec<Soft> {
        let mut v = std::mem::ManuallyDrop::new(v);
        // SAFETY: same layout and allocation; the original is not dropped.
        unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
    }

    /// The vector `v` handed back as plain samples, without a copy.
    pub fn give(v: Vec<Soft>) -> Vec<f32> {
        let mut v = std::mem::ManuallyDrop::new(v);
        // SAFETY: as in `take`.
        unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), v.len(), v.capacity()) }
    }
}

/// `f32`'s kernel, step for step.
#[cfg(target_arch = "x86_64")]
impl Fast for Soft {
    const STEPS: usize = 4;
    #[inline(always)]
    fn step(s: usize, x: &mut [Soft], a: &[Soft], b: &[Soft]) {
        let f = Soft::lift(-[DELTA, GAMMA, BETA, ALPHA][s] as f32);
        for ((x, &a), &b) in x.iter_mut().zip(a).zip(b) {
            *x = f(*x, a, b);
        }
    }
    #[inline(always)]
    fn scale(high: bool, x: &mut [Soft]) {
        let k = if high { 1.0 / K } else { K } as f32;
        x.iter_mut().for_each(|x| x.0 *= k);
    }
    fn lone(x: &mut [Soft], high: bool, scaled: bool) {
        let k = match (high, scaled) {
            (false, false) => return,
            (true, false) => 0.5,
            (false, true) => 1.0 / K,
            (true, true) => K / 2.0,
        } as f32;
        x.iter_mut().for_each(|x| x.0 *= k);
    }
    #[inline(always)]
    fn vsynth_rows(lo: &mut [&mut [Soft]], hi: &mut [&mut [Soft]], p: usize) {
        let [d, g, be, al] = [DELTA, GAMMA, BETA, ALPHA].map(|c| Soft::lift(-c as f32));
        for k in -2..=lo.len().max(hi.len()) as isize + 2 {
            vscale(lo, k + 2, Soft(K as f32));
            vscale(hi, k + 2, Soft((1.0 / K) as f32));
            vstep(lo, hi, k + 1, p, &d);
            vstep(hi, lo, k, 1 - p, &g);
            vstep(lo, hi, k - 1, p, &be);
            vstep(hi, lo, k - 2, 1 - p, &al);
        }
    }
    #[inline(always)]
    fn hsynth(lo: &mut [Soft], hi: &mut [Soft], p: usize) {
        lo.iter_mut().for_each(|x| x.0 *= K as f32);
        hi.iter_mut().for_each(|x| x.0 *= (1.0 / K) as f32);
        Self::hlift(lo, hi, p);
    }
    const GAIN: f64 = K * K;
    #[inline(always)]
    fn hlift(lo: &mut [Soft], hi: &mut [Soft], p: usize) {
        let [d, g, be, al] = [DELTA, GAMMA, BETA, ALPHA].map(|c| Soft::lift(-c as f32));
        lift(lo, hi, p, d);
        lift(hi, lo, 1 - p, g);
        lift(lo, hi, p, be);
        lift(hi, lo, 1 - p, al);
    }
    #[inline(always)]
    fn hlift_flat(lo: &mut [Soft], hi: &mut [Soft], p: usize) {
        let [g, be, al] = [GAMMA, BETA, ALPHA].map(|c| Soft::lift(-c as f32));
        lift(hi, lo, 1 - p, g);
        lift(lo, hi, p, be);
        lift(hi, lo, 1 - p, al);
    }
    #[inline(always)]
    fn gain(x: &mut [Soft]) {
        x.iter_mut().for_each(|x| x.0 *= (K * K) as f32);
    }
    fn held(x: f64) -> f64 {
        x as f32 as f64
    }
    #[inline(always)]
    fn vlift_rows(lo: &mut [&mut [Soft]], hi: &mut [&mut [Soft]], p: usize) {
        let [d, g, be, al] = [DELTA, GAMMA, BETA, ALPHA].map(|c| Soft::lift(-c as f32));
        for k in -2..=lo.len().max(hi.len()) as isize + 2 {
            vstep(lo, hi, k + 1, p, &d);
            vstep(hi, lo, k, 1 - p, &g);
            vstep(lo, hi, k - 1, p, &be);
            vstep(hi, lo, k - 2, 1 - p, &al);
        }
    }
    fn vsynth(lo: &mut [Soft], hi: &mut [Soft], w: usize, p: usize) {
        let [d, g, be, al] = [DELTA, GAMMA, BETA, ALPHA].map(|c| Soft::lift(-c as f32));
        lo.iter_mut().for_each(|x| x.0 *= K as f32);
        hi.iter_mut().for_each(|x| x.0 *= (1.0 / K) as f32);
        vlift(lo, hi, w, p, d);
        vlift(hi, lo, w, 1 - p, g);
        vlift(lo, hi, w, p, be);
        vlift(hi, lo, w, 1 - p, al);
    }
}

fn halves(a0: u32, a1: u32) -> [(u32, u32); 2] {
    [(a0.div_ceil(2), a1.div_ceil(2)), (a0 / 2, a1 / 2)]
}

fn hrows<T: Fast>(lo: &mut [T], hi: &mut [T], out: &mut [T], nl: usize, nh: usize, p: usize) {
    let w = nl + nh;
    out.par_chunks_mut(w)
        .zip(lo.par_chunks_mut(nl))
        .zip(hi.par_chunks_mut(nh))
        .with_min_len(super::task(w))
        .for_each(|((o, l), h)| {
            T::hsynth(l, h, p);
            for (d, s) in o[p..].iter_mut().step_by(2).zip(l.iter()) {
                *d = *s;
            }
            for (d, s) in o[1 - p..].iter_mut().step_by(2).zip(h.iter()) {
                *d = *s;
            }
        });
}

fn vjoin<T: Fast>(lo: &mut [T], hi: &mut [T], w: usize, p: usize) -> Vec<T> {
    let (nlo, nhi) = (lo.len() / w, hi.len() / w);
    let (lo, hi) = (&*lo, &*hi);
    let strips = Strips::new(
        w,
        nlo,
        nhi,
        |h, j| {
            let src = if h { hi } else { lo };
            &src[j * w..j * w + w]
        },
        |l, h, sw| T::vsynth(l, h, sw, p),
    );
    let mut out = vec![T::default(); lo.len() + hi.len()];
    out.par_chunks_mut(w)
        .enumerate()
        .with_min_len(super::task(w))
        .for_each(|(r, row)| {
            if (r + p).is_multiple_of(2) {
                strips.row(false, (r - p) / 2, row);
            } else {
                strips.row(true, (r + p - 1) / 2, row);
            }
        });
    out
}

/// Two-dimensional synthesis of one split; returns the parts back when the fast path does not apply.
pub fn synth_fast<T: Fast>(
    split: u8,
    rect: Rect,
    mut parts: Vec<(Vec<T>, Rect)>,
) -> Result<Vec<T>, Vec<(Vec<T>, Rect)>> {
    let (w, h) = (rect.width() as usize, rect.height() as usize);
    let xs = halves(rect.x0, rect.x1);
    let ys = halves(rect.y0, rect.y1);
    let full_x = (rect.x0, rect.x1);
    let full_y = (rect.y0, rect.y1);
    let want: Vec<((u32, u32), (u32, u32))> = match split {
        1 => vec![
            (xs[0], ys[0]),
            (xs[1], ys[0]),
            (xs[0], ys[1]),
            (xs[1], ys[1]),
        ],
        2 => vec![(xs[0], full_y), (xs[1], full_y)],
        3 => vec![(full_x, ys[0]), (full_x, ys[1])],
        _ => return Err(parts),
    };
    let ok = parts.len() == want.len()
        && parts.iter().zip(&want).all(|((d, r), &(x, y))| {
            (r.x0, r.x1) == x
                && (r.y0, r.y1) == y
                && x.1 > x.0
                && y.1 > y.0
                && d.len() == r.width() as usize * r.height() as usize
        });
    if !ok {
        return Err(parts);
    }
    let px = (rect.x0 % 2) as usize;
    let py = (rect.y0 % 2) as usize;
    let nl = (xs[0].1 - xs[0].0) as usize;
    let nh = (xs[1].1 - xs[1].0) as usize;
    match split {
        2 => {
            let mut out = vec![T::default(); w * h];
            let (a, b) = parts.split_at_mut(1);
            hrows(&mut a[0].0, &mut b[0].0, &mut out, nl, nh, px);
            Ok(out)
        }
        3 => {
            let (a, b) = parts.split_at_mut(1);
            Ok(vjoin(&mut a[0].0, &mut b[0].0, w, py))
        }
        _ => {
            let nlv = (ys[0].1 - ys[0].0) as usize;
            let nhv = (ys[1].1 - ys[1].0) as usize;
            let mut lo = vec![T::default(); nlv * w];
            let mut hi = vec![T::default(); nhv * w];
            let (a, rest) = parts.split_at_mut(1);
            let (b, rest) = rest.split_at_mut(1);
            let (c, d) = rest.split_at_mut(1);
            rayon::join(
                || hrows(&mut a[0].0, &mut b[0].0, &mut lo, nl, nh, px),
                || hrows(&mut c[0].0, &mut d[0].0, &mut hi, nl, nh, px),
            );
            Ok(vjoin(&mut lo, &mut hi, w, py))
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Units of float rows swept by the vector kernels match the steps taken one row and
    /// one sample at a time, to the bit.
    #[test]
    fn float_units_match_steps_in_turn() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        for first in [0, 1] {
            let (rows, n) = (12, 203);
            let mut v: Vec<Vec<f32>> = (0..rows)
                .map(|_| {
                    (0..n)
                        .map(|_| {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            (x >> 40) as f32 / 65536.0 - 128.0
                        })
                        .collect()
                })
                .collect();
            let mut ops: Vec<(usize, usize, usize, usize)> = Vec::new();
            for s in first..4 {
                for i in 0..2 {
                    let x = 6 + 2 * i - s;
                    ops.push((s, x, x - 1, x + 1));
                }
            }
            let c = [DELTA, GAMMA, BETA, ALPHA].map(|c| -c as f32);
            let mut want = v.clone();
            for &(s, x, a, b) in &ops {
                want[x] = (0..n)
                    .map(|i| (want[a][i] + want[b][i]).madd(c[s], want[x][i]))
                    .collect();
            }
            let p = |r: usize, v: &mut Vec<Vec<f32>>| v[r].as_mut_ptr();
            let raw: Vec<Op<f32>> = ops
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
            // SAFETY: every row holds `n` samples, and no step's row is one of its neighbours.
            if unsafe { <f32 as Fused>::fused(&raw, n) } {
                assert!(
                    v.iter()
                        .flatten()
                        .zip(want.iter().flatten())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "from step {first}"
                );
            }
        }
    }

    #[test]
    fn one_rounding_without_the_instruction() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let check = |x: f32, m: f32, a: f32| {
            let (want, got) = (x.mul_add(m, a), once(x, m, a));
            assert!(
                want.to_bits() == got.to_bits() || want.is_nan() && got.is_nan(),
                "{x:e} * {m:e} + {a:e}: {want:e} {got:e}"
            );
        };
        for i in 0..4_000_000u32 {
            let r = next();
            let wide = |b: u32| f32::from_bits(b);
            let near = |b: u32, e: u32| f32::from_bits(b & 0x807f_ffff | (118 + e % 16) << 23);
            let (x, m, a) = match i % 4 {
                0 => (wide(r as u32), wide((r >> 32) as u32), wide(next() as u32)),
                // The lifting's own: a step constant, and sums near in size to the sample.
                1 => (
                    near(r as u32, r as u32 >> 3),
                    [-0.443_506_85, -0.882_911_1, 0.052_980_117, 1.586_134_3][i as usize / 4 % 4],
                    near((r >> 32) as u32, (r >> 40) as u32),
                ),
                // Halfway cases: a product whose low bits meet the addend's last place.
                2 => (
                    near(r as u32, 0),
                    near((r >> 32) as u32, 0),
                    near(next() as u32, 24 + (r >> 60) as u32 % 4) * 1.0,
                ),
                _ => (
                    near(r as u32, 8),
                    1.0 + f32::EPSILON * (r >> 40 & 7) as f32,
                    -near(r as u32, 8),
                ),
            };
            check(x, m, a);
        }
        for &v in &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            1e-45,
            f32::INFINITY,
            f32::NAN,
        ] {
            for &w in &[
                0.0,
                -0.0,
                1.0,
                3.0,
                f32::MIN_POSITIVE,
                f32::MAX,
                1e-45,
                f32::NEG_INFINITY,
            ] {
                check(v, w, 0.0);
                check(v, w, -0.0);
                check(v, w, -v);
                check(w, v, w);
            }
        }
    }
    use crate::codestream::part2::{Atk, LiftingStep};

    fn atk(reversible: bool, ws: bool, steps: Vec<LiftingStep>) -> Atk {
        Atk {
            index: 2,
            reversible,
            whole_sample: ws,
            odd_first: false,
            symmetric_extension: ws,
            k: 1.0,
            steps,
        }
    }

    #[test]
    fn irreversible_kernels_take_their_scales_from_their_steps() {
        let kernel = |k: f64, taps: [f64; 4]| {
            let steps = taps.map(|c| LiftingStep {
                offset: None,
                epsilon: 0,
                beta: 0.0,
                coeffs: vec![c],
            });
            let Kernel::Lifting(l) = Kernel::from_atk(&Atk {
                k,
                ..atk(false, true, steps.to_vec())
            }) else {
                unreachable!()
            };
            (l.k, l.high)
        };
        // The 9/7 kernel: the scales are its K and 1/K, whatever the marker says.
        for stated in [K, 1.0] {
            let (low, high) = kernel(stated, [DELTA, GAMMA, BETA, ALPHA]);
            assert!(
                (low - K).abs() < 1e-9 && (high - 1.0 / K).abs() < 1e-9,
                "{low} {high}"
            );
        }
        // A kernel whose high-pass passes a constant: its odd samples are not scaled by 1/K.
        let (low, high) = kernel(1.52704, [0.4, 0.9, -0.06, -1.4]);
        assert!(
            (low - 1.52704).abs() < 1e-9 && (high - 0.5896).abs() < 1e-9,
            "{low} {high}"
        );
        assert!((high - 1.0 / low).abs() > 0.06);
    }

    #[test]
    fn lifting_kernel_matches_builtin_53() {
        let k = Kernel::from_atk(&atk(
            true,
            true,
            vec![
                LiftingStep {
                    offset: None,
                    epsilon: 2,
                    beta: 2.0,
                    coeffs: vec![1.0],
                },
                LiftingStep {
                    offset: None,
                    epsilon: 1,
                    beta: 1.0,
                    coeffs: vec![-1.0],
                },
            ],
        ));
        for i0 in 0..2u32 {
            let input: Vec<i32> = (0..13).map(|i| (i * 37 % 11) - 5).collect();
            let mut a = input.clone();
            let mut b = input.clone();
            synth_53(&mut a, i0);
            k.synth_int(&mut b, i0);
            assert_eq!(a, b);
        }
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }
    }

    fn whole<T: Fast>(
        mut bufs: Vec<Vec<T>>,
        levels: &[Level],
        crops: &[(usize, usize)],
        scaled: bool,
    ) -> Vec<T> {
        for k in 0..levels.len() - 1 {
            let (cur, rest) = bufs[k..].split_first_mut().expect("level");
            synth_level(
                cur,
                levels[k],
                &mut rest[0],
                levels[k + 1],
                crops[k + 1],
                scaled,
            );
        }
        let l = *levels.last().expect("level");
        let last = bufs.last_mut().expect("level");
        lift_level(last, l, scaled);
        let mut out = vec![T::default(); l.w * l.h];
        for (r, row) in out.chunks_mut(l.w).enumerate() {
            level_row(last, l, r, row);
        }
        out
    }

    struct Planes<'a, T> {
        bufs: &'a [Vec<T>],
        levels: &'a [Level],
        view: bool,
        scaled: bool,
    }

    impl<T: Fast + PartialEq> Planes<'_, T> {
        fn row(&self, k: usize, b: usize, j: usize) -> &[T] {
            let l = self.levels[k];
            &self.bufs[k][(b * l.nlv + j) * l.w..][..l.w]
        }
    }

    impl<T: Fast + PartialEq> Bands<T> for Planes<'_, T> {
        fn fill(&self, k: usize, b: usize, j: usize, row: &mut [T]) -> [bool; 2] {
            let src = self.row(k, b, j);
            let nl = self.levels[k].nl;
            let at = if k > 0 && b == 0 { nl } else { 0 };
            row[at..].copy_from_slice(&src[at..]);
            let zero = |s: &[T]| s.iter().all(|v| *v == T::default());
            [zero(&src[at..nl.max(at)]), zero(&src[nl..])]
        }

        fn view(&self, k: usize, b: usize, j: usize) -> [Option<&[T]>; 2] {
            if !self.view || j.is_multiple_of(2) {
                return [None, None];
            }
            let (lo, hi) = self.row(k, b, j).split_at(self.levels[k].nl);
            [(k == 0 || b == 1).then_some(lo), Some(hi)]
        }

        fn scaled(&self) -> bool {
            self.scaled
        }
    }

    fn lined<T: Fast + PartialEq + std::fmt::Debug>(
        bufs: &[Vec<T>],
        levels: &[Level],
        crops: &[(usize, usize)],
        ys: &[usize],
        view: bool,
        scaled: bool,
    ) -> Vec<T> {
        let mut chain = Chain::<T>::new(&mut Plans::default(), levels, crops, ys);
        let fill = Planes {
            bufs,
            levels,
            view,
            scaled,
        };
        let l = *levels.last().expect("level");
        let mut out = vec![T::default(); l.w * l.h];
        let mut done = 0;
        for (i, &y) in ys.iter().enumerate() {
            chain.run(i, &fill);
            for r in done..y {
                let (s, l) = chain.line(r);
                if chain.zero(r) {
                    assert!(s.iter().all(|v| *v == T::default()));
                }
                interleave_row(&mut out[r * l.w..][..l.w], &s[..l.nl], &s[l.nl..], l.px);
            }
            done = y;
        }
        out
    }

    fn chain(g: &mut Lcg) -> (Vec<Level>, Vec<(usize, usize)>, Vec<usize>) {
        let side = |g: &mut Lcg, within: usize| loop {
            let (n, p) = (1 + g.next(31), g.next(2));
            let low = (n + 1 - p) / 2;
            if low <= within {
                return (n, low, p, g.next(within - low + 1));
            }
        };
        let mut levels = Vec::new();
        let mut crops = Vec::new();
        let (mut w, mut h) = (usize::MAX / 2, usize::MAX / 2);
        for _ in 0..1 + g.next(4) {
            let (lw, nl, px, cx) = side(g, w.min(64));
            let (lh, nlv, py, cy) = side(g, h.min(64));
            levels.push(Level {
                w: lw,
                h: lh,
                nl,
                nlv,
                px,
                py,
                xs: true,
                ys: true,
            });
            crops.push((cx.min(w - nl), cy.min(h - nlv)));
            (w, h) = (lw, lh);
        }
        let mut ys = Vec::new();
        let mut y = 0;
        while y < h {
            y = (y + 1 + g.next(9)).min(h);
            ys.push(y);
        }
        (levels, crops, ys)
    }

    #[test]
    fn line_synthesis_matches_whole_planes() {
        let mut g = Lcg(7);
        for _ in 0..400 {
            let (levels, crops, ys) = chain(&mut g);
            let mut ints: Vec<Vec<i32>> = Vec::new();
            for l in &levels {
                let mut v = Vec::with_capacity(l.w * l.h);
                for _ in 0..l.h {
                    let on = [g.next(3) == 0, g.next(3) == 0];
                    for x in 0..l.w {
                        let on = on[(x >= l.nl) as usize];
                        v.push(if on { g.next(2001) as i32 - 1000 } else { 0 });
                    }
                }
                ints.push(v);
            }
            let floats: Vec<Vec<f64>> = ints
                .iter()
                .map(|v| v.iter().map(|&x| x as f64 * 0.37).collect())
                .collect();
            let singles: Vec<Vec<f32>> = floats
                .iter()
                .map(|v| v.iter().map(|&x| x as f32).collect())
                .collect();
            for (view, scaled) in [(false, false), (true, false), (false, true), (true, true)] {
                assert_eq!(
                    lined(&ints, &levels, &crops, &ys, view, scaled),
                    whole(ints.clone(), &levels, &crops, scaled)
                );
                assert_eq!(
                    lined(&floats, &levels, &crops, &ys, view, scaled),
                    whole(floats.clone(), &levels, &crops, scaled)
                );
                assert_eq!(
                    lined(&singles, &levels, &crops, &ys, view, scaled),
                    whole(singles.clone(), &levels, &crops, scaled)
                );
            }
        }
    }

    #[test]
    fn levels_reassemble_a_line() {
        let out = synth_levels(&[1i32, 2, 3, 4, 5], 0, 2, |_: &mut [i32], _| {});
        assert_eq!(out.len(), 5);
        assert_eq!(out[0], 1);
    }

    #[test]
    fn analysis_inverts_synthesis() {
        let mut g = Lcg(3);
        for n in 2..40 {
            for p in 0..2 {
                let line: Vec<i32> = (0..n).map(|_| g.next(512) as i32 - 256).collect();
                let mut lo: Vec<i32> = line[p..].iter().step_by(2).copied().collect();
                let mut hi: Vec<i32> = line[1 - p..].iter().step_by(2).copied().collect();
                i32::hanalysis(&mut lo, &mut hi, p);
                i32::hsynth(&mut lo, &mut hi, p);
                let mut out = vec![0; n];
                interleave_row(&mut out, &lo, &hi, p);
                assert_eq!(out, line, "n {n} p {p}");
            }
        }
        let (a, b) = ([7, -3, 100], [-9, 4, 55]);
        for s in 0..2 {
            let mut x = [5, -6, 1000];
            i32::astep(s, &mut x, &a, &b);
            i32::step(1 - s, &mut x, &a, &b);
            assert_eq!(x, [5, -6, 1000]);
        }
        let mut f = [1.5f32; 4];
        for s in 0..4 {
            f32::astep(s, &mut f, &[0.25; 4], &[2.0; 4]);
            f32::step(3 - s, &mut f, &[0.25; 4], &[2.0; 4]);
        }
        f32::ascale(true, &mut f);
        f32::scale(true, &mut f);
        assert!(f.iter().all(|v| (v - 1.5).abs() < 1e-5));
    }
}
