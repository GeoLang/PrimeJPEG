//! The kernels that turn a quad row's decoded codewords and its MagSgn bits into samples, one for
//! each vector unit and a plain one.

use super::{Cleanup, Pair, Stream, Word, bits_at, rows};

#[derive(Clone, Copy)]
enum Isa {
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(not(target_arch = "aarch64"))]
    Scalar,
}

#[cfg(target_arch = "aarch64")]
fn isa() -> Isa {
    Isa::Neon
}

#[cfg(not(target_arch = "aarch64"))]
fn isa() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        let cap = crate::decode::simd::cap();
        if cap >= 2
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512cd")
        {
            return Isa::Avx512;
        }
        if cap >= 1
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
        {
            return Isa::Avx2;
        }
    }
    Isa::Scalar
}

/// Decodes VLC and MagSgn for every quad row; false when a magnitude does not fit 31 bits with its sign.
pub(super) fn cleanup(c: Cleanup<u32>) -> bool {
    match isa() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every aarch64 target.
        Isa::Neon => unsafe { neon::cleanup(c) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `isa` names a unit only where the processor has it.
        Isa::Avx512 => unsafe { avx512::cleanup(c) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `isa` names a unit only where the processor has it.
        Isa::Avx2 => unsafe { avx2::cleanup(c) },
        #[cfg(not(target_arch = "aarch64"))]
        Isa::Scalar => scalar::cleanup(c),
    }
}

/// Runs `f` compiled for the widest vector unit and bit-manipulation set the CPU has.
#[inline(always)]
pub(super) fn tuned<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    if crate::decode::simd::cap() >= 1
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
    {
        if crate::decode::simd::cap() >= 2
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
        {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,bmi1,bmi2,lzcnt")]
            unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
                f()
            }
            // SAFETY: the features the function enables were detected just above.
            return unsafe { run(f) };
        }
        if is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
            unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
                f()
            }
            // SAFETY: the features the function enables were detected just above.
            return unsafe { run(f) };
        }
    }
    f()
}

pub(super) mod scalar {
    use super::{Pair, Stream, Word, bits_at};

    #[inline(always)]
    pub(super) fn quad<W: Word>(
        e: u32,
        u: u32,
        p0: u32,
        ms: &mut Stream,
        k: usize,
        out: &mut Pair<W>,
    ) {
        let sig = |i: u32| 0u64.wrapping_sub((e >> (4 + i) & 1) as u64);
        let m: [u32; 4] = std::array::from_fn(|i| (u - (e >> (12 + i) & 1)) & sig(i as u32) as u32);
        let (win, at) = ms.window();
        let off = [at, at + m[0], at + m[0] + m[1], at + m[0] + m[1] + m[2]];
        ms.advance(off[3] - at + m[3]);
        let v: [u64; 4] = std::array::from_fn(|i| {
            bits_at(win, off[i]) & !(!0u64 << m[i]) | ((e >> (8 + i) & 1) as u64) << m[i]
        });
        let val =
            |i: usize| W::put((((v[i] | 1) + 2) << p0 | (v[i] & 1) << W::SIGN) & sig(i as u32));
        let (top, bottom, below) = out;
        (top[2 * k], bottom[2 * k]) = (val(0), val(1));
        (top[2 * k + 1], bottom[2 * k + 1]) = (val(2), val(3));
        below[2 * k] = (64 - (v[1] | 1).leading_zeros()) & sig(1) as u32;
        below[2 * k + 1] = (64 - (v[3] | 1).leading_zeros()) & sig(3) as u32;
    }

    pub(in super::super) fn cleanup<W: Word>(c: super::Cleanup<W>) -> bool {
        let p0 = c.p0;
        super::rows(c, |mut r, ms| {
            r.pairs(ms, 0, |e, u, ms, mut out| {
                quad(e[0], u[0], p0, ms, 0, &mut out);
                quad(e[1], u[1], p0, ms, 1, &mut out);
            })
        })
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{Cleanup, Word, rows, scalar};

    /// Quads in the widest row a code-block has, with room for a vector's reach.
    const QUADS: usize = 512 + 8;

    #[target_feature(enable = "neon")]
    fn lanes(v: [u32; 4]) -> uint32x4_t {
        let lo = v[0] as u64 | (v[1] as u64) << 32;
        let hi = v[2] as u64 | (v[3] as u64) << 32;
        vcombine_u32(vcreate_u32(lo), vcreate_u32(hi))
    }

    /// MagSgn bits of a quad whose exponent bound is `u`.
    fn length(e: u32, u: u32) -> u32 {
        let rho = e >> 4 & 0xF;
        rho.count_ones() * u - (e >> 12 & rho).count_ones()
    }

    /// The exponent bounds of a row's quads, as [`super::Row::bounds`] gives them, and the
    /// MagSgn bits each quad takes, four quads at a time and without a branch on what a quad
    /// holds; false when a bound does not fit a word.
    ///
    /// With every length known before a sample is read, a quad's place in the stream no
    /// longer waits for the quad before it to be decoded.
    #[target_feature(enable = "neon")]
    fn bounds(
        e: &[u32],
        above: &[u32],
        p0: u32,
        bound: &mut [u32; QUADS],
        bits: &mut [u32; QUADS],
    ) -> bool {
        let limit = vdupq_n_u32(<u32 as Word>::LIMIT - p0);
        let (one, two, low) = (vdupq_n_u32(1), vdupq_n_u32(2), vdupq_n_u32(0xF));
        let mut bad = vdupq_n_u32(0);
        for (k, e) in e.as_chunks::<4>().0.iter().enumerate() {
            let at = &above[8 * k..8 * k + 12];
            // SAFETY: the loads read four words each of the twelve of `at` and of the four
            // of `e`; the stores write four of `bound` and of `bits`, which the chunk count
            // keeps inside.
            unsafe {
                // Lanes 0 and 2 hold the largest of the four exponents over a quad.
                let over = |i: usize| {
                    let p = at.as_ptr().add(i);
                    let ab = vmaxq_u32(vld1q_u32(p), vld1q_u32(p.add(1)));
                    vmaxq_u32(ab, vmaxq_u32(vld1q_u32(p.add(2)), vld1q_u32(p.add(3))))
                };
                let most = vuzp1q_u32(over(0), over(4));
                let ev = vld1q_u32(e.as_ptr());
                let rho = vandq_u32(vshrq_n_u32::<4>(ev), low);
                let lone = vceqzq_u32(vandq_u32(rho, vsubq_u32(rho, one)));
                let kappa = vbslq_u32(lone, one, vsubq_u32(vmaxq_u32(most, two), one));
                let u = vaddq_u32(vshrq_n_u32::<16>(ev), kappa);
                bad = vorrq_u32(bad, vbicq_u32(vcgtq_u32(u, limit), vceqzq_u32(rho)));
                let u = vminq_u32(u, vdupq_n_u32(32));
                vst1q_u32(bound[4 * k..].as_mut_ptr(), u);
                // Both counts are below sixteen, so a lane's low byte holds them.
                let ones = |v| vreinterpretq_u32_u8(vcntq_u8(vreinterpretq_u8_u32(v)));
                let less = ones(vandq_u32(vshrq_n_u32::<12>(ev), rho));
                vst1q_u32(
                    bits[4 * k..].as_mut_ptr(),
                    vsubq_u32(vmulq_u32(ones(rho), u), less),
                );
            }
        }
        vmaxvq_u32(bad) == 0
    }

    #[target_feature(enable = "neon")]
    pub(super) fn cleanup(c: Cleanup<u32>) -> bool {
        let p0 = c.p0;
        let sigb = lanes([1 << 4, 1 << 5, 1 << 6, 1 << 7]);
        let e1b = lanes([1 << 8, 1 << 9, 1 << 10, 1 << 11]);
        let ekb = lanes([1 << 12, 1 << 13, 1 << 14, 1 << 15]);
        let shift = vdupq_n_s32(p0 as i32);
        let z = vdupq_n_u32(0);
        let (mut bound, mut bits) = ([0u32; QUADS], [0u32; QUADS]);
        rows(c, |mut r, ms| {
            let whole = r.e.len() & !3;
            if whole + 4 > QUADS || p0 > <u32 as Word>::LIMIT {
                return r.pairs(ms, 0, |e, u, ms, mut out| {
                    scalar::quad(e[0], u[0], p0, ms, 0, &mut out);
                    scalar::quad(e[1], u[1], p0, ms, 1, &mut out);
                });
            }
            if !bounds(&r.e[..whole], r.above, p0, &mut bound, &mut bits) {
                return false;
            }
            if whole < r.e.len() {
                let Some(u) = r.bounds(whole) else {
                    return false;
                };
                for k in 0..2 {
                    bound[whole + k] = u[k];
                    bits[whole + k] = length(r.e[whole + k], u[k]);
                }
            }
            let e = r.e;
            for q in (0..e.len()).step_by(2) {
                if e[q] | e[q + 1] == 0 {
                    r.zero(q, 2);
                    continue;
                }
                let mut out = r.out(q);
                for k in 0..2 {
                    let total = bits[q + k];
                    let (win, at) = ms.window();
                    if at + total > 64 {
                        scalar::quad(e[q + k], bound[q + k], p0, ms, k, &mut out);
                        continue;
                    }
                    ms.advance(total);
                    // SAFETY: the loads read one word each of `e` and `bound`, which hold
                    // `q + k`, and eight bytes of the window's sixty-four.
                    let (ev, u, w) = unsafe {
                        (
                            vld1q_dup_u32(&e[q + k]),
                            vld1q_dup_u32(&bound[q + k]),
                            vld1q_dup_u64(win.as_ptr().cast()),
                        )
                    };
                    let sig = vtstq_u32(ev, sigb);
                    let m = vandq_u32(vaddq_u32(u, vtstq_u32(ev, ekb)), sig);
                    let s = vextq_u32::<3>(z, m);
                    let s = vaddq_u32(s, vextq_u32::<3>(z, s));
                    let off = vaddq_u32(s, vextq_u32::<2>(z, s));
                    let n = vsubq_s32(vdupq_n_s32(-(at as i32)), vreinterpretq_s32_u32(off));
                    let lo = vshlq_u64(w, vmovl_s32(vget_low_s32(n)));
                    let hi = vshlq_u64(w, vmovl_high_s32(n));
                    let bits = vuzp1q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi));
                    let m = vreinterpretq_s32_u32(m);
                    let mask = vmvnq_u32(vshlq_u32(vdupq_n_u32(!0), m));
                    let e1 = vshrq_n_u32::<31>(vtstq_u32(ev, e1b));
                    let v = vorrq_u32(vandq_u32(bits, mask), vshlq_u32(e1, m));
                    let n = vsubq_u32(vdupq_n_u32(32), vclzq_u32(vorrq_u32(v, vdupq_n_u32(1))));
                    let n = vandq_u32(n, sig);
                    let t = vshlq_u32(
                        vaddq_u32(vorrq_u32(v, vdupq_n_u32(1)), vdupq_n_u32(2)),
                        shift,
                    );
                    let val = vandq_u32(vorrq_u32(t, vshlq_n_u32::<31>(v)), sig);
                    let (top, bottom, below) = &mut out;
                    let (vl, vh) = (vget_low_u32(val), vget_high_u32(val));
                    // SAFETY: each store writes two words of a slice of four from `2 * k`, `k`
                    // below two.
                    unsafe {
                        let exps = vuzp2_u32(vget_low_u32(n), vget_high_u32(n));
                        vst1_u32(below[2 * k..].as_mut_ptr(), exps);
                        vst1_u32(top[2 * k..].as_mut_ptr(), vuzp1_u32(vl, vh));
                        vst1_u32(bottom[2 * k..].as_mut_ptr(), vuzp2_u32(vl, vh));
                    }
                }
            }
            true
        })
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::super::Row;
    use super::{Cleanup, Stream, rows, scalar};

    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn quads(r: &mut Row<u32>, q: usize, ms: &mut Stream) -> Option<bool> {
        // SAFETY: the load reads as many bytes as the slice it points into holds.
        let e2 = unsafe { _mm_loadl_epi64(r.e[q..q + 2].as_ptr().cast()) };
        // SAFETY: the load reads as many bytes as the slice it points into holds.
        let a = unsafe { _mm256_loadu_si256(r.above[2 * q..2 * q + 8].as_ptr().cast()) };
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let rv = _mm256_permutevar8x32_epi32(
            _mm256_castsi128_si256(e2),
            _mm256_set_epi32(1, 1, 1, 1, 0, 0, 0, 0),
        );
        let lane = |b: i32| {
            _mm256_set_epi32(
                1 << (b + 3),
                1 << (b + 2),
                1 << (b + 1),
                1 << b,
                1 << (b + 3),
                1 << (b + 2),
                1 << (b + 1),
                1 << b,
            )
        };
        let test = |b: i32| {
            let l = lane(b);
            _mm256_cmpeq_epi32(_mm256_and_si256(rv, l), l)
        };
        let (sig, ek, e1) = (test(4), test(12), test(8));
        let a = _mm256_max_epu32(
            a,
            _mm256_permutevar8x32_epi32(a, _mm256_set_epi32(7, 7, 6, 5, 4, 3, 2, 1)),
        );
        let a = _mm256_max_epu32(
            a,
            _mm256_permutevar8x32_epi32(a, _mm256_set_epi32(7, 7, 7, 7, 5, 4, 3, 2)),
        );
        let a = _mm256_permutevar8x32_epi32(
            _mm256_max_epu32(a, _mm256_set1_epi32(2)),
            _mm256_set_epi32(2, 2, 2, 2, 0, 0, 0, 0),
        );
        let rho = _mm256_and_si256(_mm256_srli_epi32::<4>(rv), _mm256_set1_epi32(0xF));
        let single = _mm256_cmpeq_epi32(_mm256_and_si256(rho, _mm256_sub_epi32(rho, one)), zero);
        let kappa = _mm256_blendv_epi8(_mm256_sub_epi32(a, one), one, single);
        let uv = _mm256_add_epi32(_mm256_srli_epi32::<16>(rv), kappa);
        let p0 = r.p0;
        let over = |x: __m256i, lim: i32| {
            let gt = _mm256_cmpgt_epi32(x, _mm256_set1_epi32(lim));
            _mm256_movemask_epi8(_mm256_and_si256(gt, sig)) != 0
        };
        let uc = _mm256_min_epu32(uv, _mm256_set1_epi32(64));
        if over(uc, 25.min(29 - p0 as i32)) {
            if over(_mm256_add_epi32(uc, _mm256_set1_epi32(p0 as i32)), 29) {
                return Some(false);
            }
            return None;
        }
        let m = _mm256_and_si256(_mm256_add_epi32(uv, ek), sig);
        let s = _mm256_add_epi32(m, _mm256_slli_si256::<4>(m));
        let s = _mm256_add_epi32(s, _mm256_slli_si256::<8>(s));
        let carry = _mm256_permutevar8x32_epi32(s, _mm256_set_epi32(3, 3, 3, 3, 8, 8, 8, 8));
        let carry = _mm256_and_si256(carry, _mm256_set_epi32(-1, -1, -1, -1, 0, 0, 0, 0));
        let s = _mm256_add_epi32(s, carry);
        let total = _mm256_extract_epi32::<7>(s) as u32;
        let (win, at) = ms.window();
        if at + total > 224 {
            return None;
        }
        ms.advance(total);
        let off = _mm256_add_epi32(_mm256_sub_epi32(s, m), _mm256_set1_epi32(at as i32));
        let spread = _mm256_set_epi32(
            0x0C0C_0C0C,
            0x0808_0808,
            0x0404_0404,
            0,
            0x0C0C_0C0C,
            0x0808_0808,
            0x0404_0404,
            0,
        );
        let idx = _mm256_shuffle_epi8(_mm256_srli_epi32::<3>(off), spread);
        let idx = _mm256_add_epi8(idx, _mm256_set1_epi32(0x0302_0100));
        // SAFETY: the load reads as many bytes as the slice it points into holds.
        let lo = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(win.as_ptr().cast())) };
        // SAFETY: the load reads as many bytes as the slice it points into holds.
        let hi = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(win[16..].as_ptr().cast())) };
        let high = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8(15));
        let from_lo = _mm256_shuffle_epi8(lo, _mm256_or_si256(idx, high));
        let from_hi = _mm256_shuffle_epi8(hi, _mm256_sub_epi8(idx, _mm256_set1_epi8(16)));
        let bits = _mm256_or_si256(from_lo, from_hi);
        let bits = _mm256_srlv_epi32(bits, _mm256_and_si256(off, _mm256_set1_epi32(7)));
        let ones = _mm256_set1_epi32(-1);
        let mask = _mm256_andnot_si256(_mm256_sllv_epi32(ones, m), ones);
        let v = _mm256_or_si256(
            _mm256_and_si256(bits, mask),
            _mm256_sllv_epi32(_mm256_and_si256(e1, one), m),
        );
        let t = _mm256_add_epi32(_mm256_or_si256(v, one), _mm256_set1_epi32(2));
        let t = _mm256_sllv_epi32(t, _mm256_set1_epi32(p0 as i32));
        let val = _mm256_and_si256(_mm256_or_si256(t, _mm256_slli_epi32::<31>(v)), sig);
        let order = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);
        let val = _mm256_permutevar8x32_epi32(val, order);
        let vb = _mm256_permutevar8x32_epi32(_mm256_or_si256(v, one), order);
        let sb = _mm256_permutevar8x32_epi32(sig, order);
        let x = 2 * q;
        // SAFETY: each store writes as many bytes as the slice it points into holds.
        unsafe {
            _mm_storeu_si128(
                r.top[x..x + 4].as_mut_ptr().cast(),
                _mm256_castsi256_si128(val),
            );
            _mm_storeu_si128(
                r.bottom[x..x + 4].as_mut_ptr().cast(),
                _mm256_extracti128_si256::<1>(val),
            );
        }
        let wide = _mm256_and_si256(
            _mm256_cmpgt_epi32(vb, _mm256_set1_epi32(0xFF_FFFF)),
            _mm256_set1_epi32(0xFF),
        );
        let f = _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_andnot_si256(wide, vb)));
        let n = _mm256_sub_epi32(_mm256_srli_epi32::<23>(f), _mm256_set1_epi32(126));
        let n = _mm256_extracti128_si256::<1>(_mm256_and_si256(n, sb));
        let below = &mut r.below[x + 1..x + 5];
        // SAFETY: `below` holds the four words stored.
        unsafe { _mm_storeu_si128(below.as_mut_ptr().cast(), n) };
        Some(true)
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn cleanup(c: Cleanup<u32>) -> bool {
        let p0 = c.p0;
        rows(c, |mut r, ms| {
            let mut q = 0;
            while q < r.e.len() {
                if r.e[q..q + 2] == [0; 2] {
                    r.zero(q, 2);
                } else {
                    match quads(&mut r, q, ms) {
                        Some(true) => {}
                        Some(false) => return false,
                        None => {
                            let Some(u) = r.bounds(q) else {
                                return false;
                            };
                            let (e, mut out) = ([r.e[q], r.e[q + 1]], r.out(q));
                            scalar::quad(e[0], u[0], p0, ms, 0, &mut out);
                            scalar::quad(e[1], u[1], p0, ms, 1, &mut out);
                        }
                    }
                }
                q += 2;
            }
            true
        })
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    use super::super::Row;
    use super::{Cleanup, Pair, Stream, rows};

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512cd,avx512vbmi")]
    fn pair(e: [u32; 2], u: [u32; 2], p0: u32, ms: &mut Stream, out: Pair<u32>) {
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi64(1);
        let ones = _mm512_set1_epi64(-1);
        let s = 0x0808_0808_0808_0808;
        let spread = _mm512_set_epi64(s, 0, s, 0, s, 0, s, 0);
        let order = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);
        let k = (e[0] >> 4 & 0xF | (e[1] >> 4 & 0xF) << 4) as __mmask8;
        let half = _mm512_set_epi64(32, 32, 32, 32, 0, 0, 0, 0);
        let ev = _mm512_srlv_epi64(
            _mm512_set1_epi64((e[0] as u64 | (e[1] as u64) << 32) as i64),
            half,
        );
        let uv = _mm512_srlv_epi64(
            _mm512_set1_epi64((u[0] as u64 | (u[1] as u64) << 32) as i64),
            half,
        );
        let uv = _mm512_and_si512(uv, _mm512_set1_epi64(0xFFFF_FFFF));
        let eks = _mm512_set_epi64(15, 14, 13, 12, 15, 14, 13, 12);
        let m = _mm512_maskz_sub_epi64(k, uv, _mm512_and_si512(_mm512_srlv_epi64(ev, eks), one));
        let total = _mm512_reduce_add_epi64(m) as u32;
        let (win, at) = ms.window();
        ms.advance(total);
        let s = _mm512_alignr_epi64::<7>(m, zero);
        let s = _mm512_add_epi64(s, _mm512_alignr_epi64::<7>(s, zero));
        let s = _mm512_add_epi64(s, _mm512_alignr_epi64::<6>(s, zero));
        let s = _mm512_add_epi64(s, _mm512_alignr_epi64::<4>(s, zero));
        let off = _mm512_add_epi64(s, _mm512_set1_epi64(at as i64));
        let idx = _mm512_shuffle_epi8(_mm512_srli_epi64::<3>(off), spread);
        // SAFETY: the load reads as many bytes as the slice it points into holds.
        let w = unsafe { _mm512_loadu_si512(win.as_ptr().cast()) };
        let idx = _mm512_add_epi8(idx, _mm512_set1_epi64(0x0706_0504_0302_0100));
        let bits = _mm512_permutexvar_epi8(idx, w);
        let bits = _mm512_srlv_epi64(bits, _mm512_and_si512(off, _mm512_set1_epi64(7)));
        let mask = _mm512_andnot_si512(_mm512_sllv_epi64(ones, m), ones);
        let e1s = _mm512_set_epi64(11, 10, 9, 8, 11, 10, 9, 8);
        let e1 = _mm512_and_si512(_mm512_srlv_epi64(ev, e1s), one);
        let v = _mm512_or_si512(_mm512_and_si512(bits, mask), _mm512_sllv_epi64(e1, m));
        let v = _mm512_cvtepi64_epi32(v);
        let o = _mm256_set1_epi32(1);
        let t = _mm256_add_epi32(_mm256_or_si256(v, o), _mm256_set1_epi32(2));
        let t = _mm256_sllv_epi32(t, _mm256_set1_epi32(p0 as i32));
        let val = _mm256_maskz_mov_epi32(k, _mm256_or_si256(t, _mm256_slli_epi32::<31>(v)));
        let val = _mm256_permutexvar_epi32(order, val);
        let n = _mm256_lzcnt_epi32(_mm256_or_si256(v, o));
        let n = _mm256_maskz_sub_epi32(k, _mm256_set1_epi32(32), n);
        let n = _mm256_permutexvar_epi32(order, n);
        let (top, bottom, below) = out;
        // SAFETY: each store writes as many bytes as the slice it points into holds.
        unsafe {
            _mm_storeu_si128(top.as_mut_ptr().cast(), _mm256_castsi256_si128(val));
            _mm_storeu_si128(
                bottom.as_mut_ptr().cast(),
                _mm256_extracti128_si256::<1>(val),
            );
            _mm_storeu_si128(below.as_mut_ptr().cast(), _mm256_extracti128_si256::<1>(n));
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512cd,avx512vbmi")]
    fn quads(r: &mut Row<u32>, q: usize, ms: &mut Stream) -> Option<bool> {
        // SAFETY: the load reads as many bytes as the slice it points into holds.
        let e4 = unsafe { _mm_loadu_si128(r.e[q..q + 4].as_ptr().cast()) };
        // SAFETY: the load reads as many bytes as the slice it points into holds.
        let a = unsafe { _mm512_loadu_si512(r.above[2 * q..2 * q + 16].as_ptr().cast()) };
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi32(1);
        let rsel = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
        let rv = _mm512_permutexvar_epi32(rsel, _mm512_castsi128_si512(e4));
        let lane = |b: i32| {
            _mm512_set_epi32(
                1 << (b + 3),
                1 << (b + 2),
                1 << (b + 1),
                1 << b,
                1 << (b + 3),
                1 << (b + 2),
                1 << (b + 1),
                1 << b,
                1 << (b + 3),
                1 << (b + 2),
                1 << (b + 1),
                1 << b,
                1 << (b + 3),
                1 << (b + 2),
                1 << (b + 1),
                1 << b,
            )
        };
        let k = _mm512_test_epi32_mask(rv, lane(4));
        let ek = _mm512_test_epi32_mask(rv, lane(12));
        let e1 = _mm512_test_epi32_mask(rv, lane(8));
        let a = _mm512_max_epu32(a, _mm512_alignr_epi32::<1>(zero, a));
        let a = _mm512_max_epu32(a, _mm512_alignr_epi32::<2>(zero, a));
        let qsel = _mm512_set_epi32(6, 6, 6, 6, 4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0);
        let a = _mm512_permutexvar_epi32(qsel, _mm512_max_epu32(a, _mm512_set1_epi32(2)));
        let rho = _mm512_and_si512(_mm512_srli_epi32::<4>(rv), _mm512_set1_epi32(0xF));
        let multi = _mm512_test_epi32_mask(rho, _mm512_sub_epi32(rho, one));
        let kappa = _mm512_mask_sub_epi32(one, multi, a, one);
        let uv = _mm512_add_epi32(_mm512_srli_epi32::<16>(rv), kappa);
        let p0 = r.p0;
        let lim = _mm512_set1_epi32(29);
        if _mm512_mask_cmpgt_epu32_mask(k, _mm512_add_epi32(uv, _mm512_set1_epi32(p0 as i32)), lim)
            != 0
        {
            return Some(false);
        }
        if _mm512_mask_cmpgt_epu32_mask(k, uv, _mm512_set1_epi32(25)) != 0 {
            return None;
        }
        let m = _mm512_maskz_sub_epi32(k, uv, _mm512_maskz_mov_epi32(ek, one));
        let s = _mm512_add_epi32(m, _mm512_alignr_epi32::<15>(m, zero));
        let s = _mm512_add_epi32(s, _mm512_alignr_epi32::<14>(s, zero));
        let s = _mm512_add_epi32(s, _mm512_alignr_epi32::<12>(s, zero));
        let s = _mm512_add_epi32(s, _mm512_alignr_epi32::<8>(s, zero));
        let total = _mm_extract_epi32::<3>(_mm512_extracti32x4_epi32::<3>(s)) as u32;
        let (win, at) = ms.window();
        if at + total > 480 {
            return None;
        }
        ms.advance(total);
        let off = _mm512_add_epi32(_mm512_sub_epi32(s, m), _mm512_set1_epi32(at as i32));
        let spread = _mm512_set_epi32(
            0x0C0C_0C0C,
            0x0808_0808,
            0x0404_0404,
            0,
            0x0C0C_0C0C,
            0x0808_0808,
            0x0404_0404,
            0,
            0x0C0C_0C0C,
            0x0808_0808,
            0x0404_0404,
            0,
            0x0C0C_0C0C,
            0x0808_0808,
            0x0404_0404,
            0,
        );
        let idx = _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(off), spread);
        let idx = _mm512_add_epi8(idx, _mm512_set1_epi32(0x0302_0100));
        // SAFETY: the load reads as many bytes as the slice it points into holds.
        let w = unsafe { _mm512_loadu_si512(win.as_ptr().cast()) };
        let bits = _mm512_permutexvar_epi8(idx, w);
        let bits = _mm512_srlv_epi32(bits, _mm512_and_si512(off, _mm512_set1_epi32(7)));
        let ones = _mm512_set1_epi32(-1);
        let mask = _mm512_andnot_si512(_mm512_sllv_epi32(ones, m), ones);
        let v = _mm512_or_si512(
            _mm512_and_si512(bits, mask),
            _mm512_sllv_epi32(_mm512_maskz_mov_epi32(e1, one), m),
        );
        let t = _mm512_add_epi32(_mm512_or_si512(v, one), _mm512_set1_epi32(2));
        let t = _mm512_sllv_epi32(t, _mm512_set1_epi32(p0 as i32));
        let val = _mm512_maskz_mov_epi32(k, _mm512_or_si512(t, _mm512_slli_epi32::<31>(v)));
        let order = _mm512_set_epi32(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0);
        let val = _mm512_permutexvar_epi32(order, val);
        let n = _mm512_lzcnt_epi32(_mm512_or_si512(v, one));
        let n = _mm512_maskz_sub_epi32(k, _mm512_set1_epi32(32), n);
        let n = _mm512_permutexvar_epi32(order, n);
        let (top, bottom) = (
            &mut r.top[2 * q..2 * q + 8],
            &mut r.bottom[2 * q..2 * q + 8],
        );
        let below = &mut r.below[2 * q + 1..2 * q + 9];
        // SAFETY: each store writes as many bytes as the slice it points into holds.
        unsafe {
            _mm256_storeu_si256(top.as_mut_ptr().cast(), _mm512_castsi512_si256(val));
            _mm256_storeu_si256(
                bottom.as_mut_ptr().cast(),
                _mm512_extracti64x4_epi64::<1>(val),
            );
            _mm256_storeu_si256(below.as_mut_ptr().cast(), _mm512_extracti64x4_epi64::<1>(n));
        }
        Some(true)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512cd,avx512vbmi")]
    pub(super) fn cleanup(c: Cleanup<u32>) -> bool {
        let p0 = c.p0;
        rows(c, |mut r, ms| {
            let n = r.e.len();
            let mut q = 0;
            while q + 4 <= n {
                if r.e[q..q + 4] == [0; 4] {
                    r.zero(q, 4);
                } else {
                    match quads(&mut r, q, ms) {
                        Some(true) => {}
                        Some(false) => return false,
                        None => break,
                    }
                }
                q += 4;
            }
            r.pairs(ms, q, |e, u, ms, out| pair(e, u, p0, ms, out))
        })
    }
}
