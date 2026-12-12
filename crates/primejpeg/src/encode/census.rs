//! A census of a classic code-block's coding passes, taken without coding it. Bit-planes are laid
//! out as a mask of 64 samples a row, so the samples each pass visits are found with word
//! operations. The distortion a pass takes off is exact; its bits are estimated from the entropy of
//! its decisions, and scaled to bytes by a fit on blocks that were coded.

use super::block::Src;
use std::cell::RefCell;

/// Census of one coding pass: class (0 significance, 1 refinement, 2 cleanup), estimated
/// bits and exact distortion reduction in squared quantiser steps.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pass {
    pub kind: u8,
    pub bits: f32,
    pub dist: f64,
}

/// A tile's magnitudes, 64 a row; per-row magnitude ORs; its bit-planes, a mask a row; and for each
/// plane the samples significant at it or above.
struct Scratch {
    mag: Vec<u32>,
    row_top: [u32; 64],
    planes: Vec<[u64; 64]>,
    sig: Vec<[u64; 64]>,
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            mag: Vec::new(),
            row_top: [0; 64],
            planes: Vec::new(),
            sig: Vec::new(),
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// Bits to tell which `k` of `n` candidates are hits, coded at their own frequency.
fn h2(k: f64, n: f64) -> f64 {
    if k <= 0.0 || k >= n {
        return 0.0;
    }
    let p = k / n;
    -n * (p * p.log2() + (1.0 - p) * (1.0 - p).log2())
}

fn entropy() -> &'static [[f32; 65]; 65] {
    static T: std::sync::OnceLock<Box<[[f32; 65]; 65]>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        Box::new(std::array::from_fn(|n| {
            std::array::from_fn(|k| h2(k as f64, n as f64) as f32)
        }))
    })
}

#[inline(always)]
/// An 8x8 matrix of bits, a row a byte, transposed.
pub(super) fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

#[inline(always)]
/// The count of set bits in each byte of `x`, in that byte.
fn bytecount(x: u64) -> u64 {
    let x = x - ((x >> 1) & 0x5555_5555_5555_5555);
    let x = (x & 0x3333_3333_3333_3333) + ((x >> 2) & 0x3333_3333_3333_3333);
    (x + (x >> 4)) & 0x0F0F_0F0F_0F0F_0F0F
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn quant_i16_avx512(values: &[i16], out: &mut [u32], shr4: bool) -> u32 {
    use std::arch::x86_64::*;
    let (chunks, tail) = values.as_chunks::<32>();
    let mut top = _mm512_setzero_si512();
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 32 i16s and `out[at..at + 32]` is in bounds.
        unsafe {
            let mut a = _mm512_abs_epi16(_mm512_loadu_si512(c.as_ptr().cast()));
            if shr4 {
                a = _mm512_srli_epi16::<4>(a);
            }
            let lo = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(a));
            let hi = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(a));
            _mm512_storeu_si512(out.as_mut_ptr().add(at).cast(), lo);
            _mm512_storeu_si512(out.as_mut_ptr().add(at + 16).cast(), hi);
            top = _mm512_or_si512(top, _mm512_or_si512(lo, hi));
        }
        at += 32;
    }
    let mut buf = [0u32; 16];
    // SAFETY: `buf` holds 16 words.
    unsafe { _mm512_storeu_si512(buf.as_mut_ptr().cast(), top) };
    let mut res = buf.into_iter().fold(0u32, |a, b| a | b);
    for (o, &v) in out[at..].iter_mut().zip(tail) {
        let m = if shr4 {
            u32::from(v.unsigned_abs() >> 4)
        } else {
            u32::from(v.unsigned_abs())
        };
        *o = m;
        res |= m;
    }
    res
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quant_i16_avx2(values: &[i16], out: &mut [u32], shr4: bool) -> u32 {
    use std::arch::x86_64::*;
    let (chunks, tail) = values.as_chunks::<16>();
    let mut top = _mm256_setzero_si256();
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 16 i16s and `out[at..at + 16]` is in bounds.
        unsafe {
            let mut a = _mm256_abs_epi16(_mm256_loadu_si256(c.as_ptr().cast()));
            if shr4 {
                a = _mm256_srli_epi16::<4>(a);
            }
            let lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(a));
            let hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(a));
            _mm256_storeu_si256(out.as_mut_ptr().add(at).cast(), lo);
            _mm256_storeu_si256(out.as_mut_ptr().add(at + 8).cast(), hi);
            top = _mm256_or_si256(top, _mm256_or_si256(lo, hi));
        }
        at += 16;
    }
    let mut buf = [0u32; 8];
    // SAFETY: `buf` holds 8 words.
    unsafe { _mm256_storeu_si256(buf.as_mut_ptr().cast(), top) };
    let mut res = buf.into_iter().fold(0u32, |a, b| a | b);
    for (o, &v) in out[at..].iter_mut().zip(tail) {
        let m = if shr4 {
            u32::from(v.unsigned_abs() >> 4)
        } else {
            u32::from(v.unsigned_abs())
        };
        *o = m;
        res |= m;
    }
    res
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quant_i16_neon(values: &[i16], out: &mut [u32], shr4: bool) -> u32 {
    use std::arch::aarch64::*;
    let (chunks, tail) = values.as_chunks::<8>();
    let mut top = vdupq_n_u32(0);
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 8 i16s and `out[at..at + 8]` is in bounds.
        unsafe {
            let v = vld1q_s16(c.as_ptr());
            let mut a = vreinterpretq_u16_s16(vabsq_s16(v));
            if shr4 {
                a = vshrq_n_u16::<4>(a);
            }
            let lo = vmovl_u16(vget_low_u16(a));
            let hi = vmovl_u16(vget_high_u16(a));
            vst1q_u32(out.as_mut_ptr().add(at), lo);
            vst1q_u32(out.as_mut_ptr().add(at + 4), hi);
            top = vorrq_u32(top, vorrq_u32(lo, hi));
        }
        at += 8;
    }
    let mut res = vmaxvq_u32(top);
    let _ = &mut res;
    res = out[..at].iter().fold(0u32, |a, &m| a | m);
    for (o, &v) in out[at..].iter_mut().zip(tail) {
        let m = if shr4 {
            u32::from(v.unsigned_abs() >> 4)
        } else {
            u32::from(v.unsigned_abs())
        };
        *o = m;
        res |= m;
    }
    res
}

fn quant_i16(values: &[i16], out: &mut [u32], shr4: bool) -> u32 {
    #[cfg(target_arch = "x86_64")]
    match crate::decode::simd::isa() {
        crate::decode::simd::Isa::Avx512 if std::is_x86_feature_detected!("avx512bw") => {
            // SAFETY: AVX-512BW was detected.
            return unsafe { quant_i16_avx512(values, out, shr4) };
        }
        crate::decode::simd::Isa::Avx512 | crate::decode::simd::Isa::Avx2 => {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { quant_i16_avx2(values, out, shr4) };
        }
        crate::decode::simd::Isa::Base => {}
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target.
    return unsafe { quant_i16_neon(values, out, shr4) };
    #[allow(unreachable_code)]
    {
        let mut top = 0;
        for (o, &v) in out.iter_mut().zip(values) {
            let m = if shr4 {
                u32::from(v.unsigned_abs() >> 4)
            } else {
                u32::from(v.unsigned_abs())
            };
            *o = m;
            top |= m;
        }
        top
    }
}

/// The magnitudes of a tile in quantiser steps, 64 a row; returns their OR and writes each row's OR.
fn quantise(w: usize, h: usize, src: Src, mag: &mut [u32], row_top: &mut [u32; 64]) -> u32 {
    let mut top = 0;
    for y in 0..h {
        let out = &mut mag[y * 64..][..w];
        let rtop = match src {
            Src::Int { values, stride } | Src::Exact { values, stride, .. } => {
                for (o, &v) in out.iter_mut().zip(&values[y * stride..][..w]) {
                    *o = v.unsigned_abs();
                }
                out.iter().fold(0, |a, &m| a | m)
            }
            Src::Short { values, stride } => quant_i16(&values[y * stride..][..w], out, false),
            Src::Float {
                values,
                stride,
                inv,
            } => {
                scaled(&values[y * stride..][..w], inv as f32, out);
                out.iter().fold(0, |a, &m| a | m)
            }
            Src::Quant { values, stride } => quant_i16(&values[y * stride..][..w], out, true),
            // Beyond 32 bits the census only estimates: magnitudes are held at the most it takes.
            Src::Long { values, stride } => {
                for (o, &v) in out.iter_mut().zip(&values[y * stride..][..w]) {
                    *o = v.unsigned_abs().min(u32::MAX as u64) as u32;
                }
                out.iter().fold(0, |a, &m| a | m)
            }
        };
        if w < 64 {
            mag[y * 64 + w..y * 64 + 64].fill(0);
        }
        row_top[y] = rtop;
        top |= rtop;
    }
    top
}

fn scaled(values: &[f32], inv: f32, out: &mut [u32]) {
    #[cfg(target_arch = "x86_64")]
    match crate::decode::simd::isa() {
        crate::decode::simd::Isa::Avx512 if is_x86_feature_detected!("avx512f") => {
            // SAFETY: AVX-512F was detected just above.
            return unsafe { avx512::scaled(values, inv, out) };
        }
        crate::decode::simd::Isa::Avx2 => {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { avx2::scaled(values, inv, out) };
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of every aarch64 target.
        unsafe { neon::scaled(values, inv, out) };
        return;
    }
    #[allow(unreachable_code)]
    for (o, &v) in out.iter_mut().zip(values) {
        *o = (v.abs() * inv) as u32;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scaled(values: &[f32], inv: f32, out: &mut [u32]) {
        let k = vdupq_n_f32(inv);
        let n = values.len() / 4 * 4;
        for i in (0..n).step_by(4) {
            // SAFETY: i + 4 <= n <= values.len() and out.len() >= values.len().
            unsafe {
                let a = vmulq_f32(vabsq_f32(vld1q_f32(values.as_ptr().add(i))), k);
                vst1q_u32(out.as_mut_ptr().add(i), vcvtq_u32_f32(a));
            }
        }
        for (o, &v) in out[n..].iter_mut().zip(&values[n..]) {
            *o = (v.abs() * inv) as u32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scaled(values: &[f32], inv: f32, out: &mut [u32]) {
        let k = _mm256_set1_ps(inv);
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
        let cap = _mm256_set1_ps(2147483648.0);
        let n = values.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            // SAFETY: i + 8 <= n <= values.len() and out.len() >= values.len().
            unsafe {
                let v = _mm256_loadu_ps(values.as_ptr().add(i));
                let a = _mm256_mul_ps(_mm256_and_ps(v, abs), k);
                if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(a, cap)) == 0xFF {
                    _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), _mm256_cvttps_epi32(a));
                } else {
                    for j in 0..8 {
                        out[i + j] = (values[i + j].abs() * inv) as u32;
                    }
                }
            }
        }
        for (o, &v) in out[n..].iter_mut().zip(&values[n..]) {
            *o = (v.abs() * inv) as u32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    /// [`super::scaled`] sixteen samples at a time, saturating like `as`.
    #[target_feature(enable = "avx512f")]
    pub(super) fn scaled(values: &[f32], inv: f32, out: &mut [u32]) {
        let k = _mm512_set1_ps(inv);
        let n = values.len() / 16 * 16;
        for i in (0..n).step_by(16) {
            let a = _mm512_mul_ps(
                // SAFETY: i + 16 <= n <= values.len().
                _mm512_abs_ps(unsafe { _mm512_loadu_ps(values.as_ptr().add(i)) }),
                k,
            );
            let m = _mm512_maskz_cvttps_epu32(_mm512_cmp_ps_mask::<_CMP_ORD_Q>(a, a), a);
            // SAFETY: out is as long as values and i + 16 <= n.
            unsafe { _mm512_storeu_si512(out.as_mut_ptr().add(i).cast(), m) };
        }
        for (o, &v) in out[n..].iter_mut().zip(&values[n..]) {
            *o = (v.abs() * inv) as u32;
        }
    }
}

/// The eight bit-planes of byte `j` of 64 magnitudes: bit `x` of plane `q` is bit `8 j + q` of
/// `row[x]`.
#[cfg(target_arch = "aarch64")]
pub(super) fn planes8(row: &[u32; 64], j: usize) -> [u64; 8] {
    use std::arch::aarch64::*;
    /// Where plane `q` finds its byte of samples `8 g..`: byte `q` of the `g`th transposed word.
    static GATHER: [[u8; 16]; 4] = {
        let mut t = [[0; 16]; 4];
        let mut k = 0;
        while k < 4 {
            let mut i = 0;
            while i < 16 {
                t[k][i] = (8 * (i % 8) + 2 * k + i / 8) as u8;
                i += 1;
            }
            k += 1;
        }
        t
    };
    #[inline(always)]
    fn transpose(x: uint64x2_t) -> uint64x2_t {
        // SAFETY: NEON is part of every aarch64 target.
        unsafe {
            let t = vandq_u64(
                veorq_u64(x, vshrq_n_u64::<7>(x)),
                vdupq_n_u64(0x00AA_00AA_00AA_00AA),
            );
            let x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<7>(t)));
            let t = vandq_u64(
                veorq_u64(x, vshrq_n_u64::<14>(x)),
                vdupq_n_u64(0x0000_CCCC_0000_CCCC),
            );
            let x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<14>(t)));
            let t = vandq_u64(
                veorq_u64(x, vshrq_n_u64::<28>(x)),
                vdupq_n_u64(0x0000_0000_F0F0_F0F0),
            );
            veorq_u64(x, veorq_u64(t, vshlq_n_u64::<28>(t)))
        }
    }
    let mut out = [0u64; 8];
    // SAFETY: `row` is 256 bytes, read 64 at a time; GATHER holds 64 bytes and `out` 64.
    unsafe {
        let p = row.as_ptr().cast::<u8>();
        let byte = |g: usize| {
            let l = vld4q_u8(p.add(64 * g));
            let v = match j {
                0 => l.0,
                1 => l.1,
                2 => l.2,
                _ => l.3,
            };
            vreinterpretq_u8_u64(transpose(vreinterpretq_u64_u8(v)))
        };
        let tab = uint8x16x4_t(byte(0), byte(1), byte(2), byte(3));
        for (k, at) in GATHER.iter().enumerate() {
            let v = vqtbl4q_u8(tab, vld1q_u8(at.as_ptr()));
            vst1q_u8(out.as_mut_ptr().add(2 * k).cast(), v);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn planes8_avx2(row: &[u32; 64], j: usize) -> [u64; 8] {
    use std::arch::x86_64::*;
    let p = row.as_ptr().cast::<__m256i>();
    let mask = _mm256_set1_epi32(0xFF);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let shift = (8 * j) as i32;
    let pack32 = |base: usize| -> __m256i {
        let s = _mm_cvtsi32_si128(shift);
        // SAFETY: `row` holds 64 u32s = 8 __m256i vectors.
        unsafe {
            let v0 = _mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256(p.add(base)), s), mask);
            let v1 = _mm256_and_si256(
                _mm256_srl_epi32(_mm256_loadu_si256(p.add(base + 1)), s),
                mask,
            );
            let v2 = _mm256_and_si256(
                _mm256_srl_epi32(_mm256_loadu_si256(p.add(base + 2)), s),
                mask,
            );
            let v3 = _mm256_and_si256(
                _mm256_srl_epi32(_mm256_loadu_si256(p.add(base + 3)), s),
                mask,
            );
            let p01 = _mm256_packus_epi32(v0, v1);
            let p23 = _mm256_packus_epi32(v2, v3);
            _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), order)
        }
    };
    let mut lo = pack32(0);
    let mut hi = pack32(4);
    let mut out = [0u64; 8];
    for q in (0..8).rev() {
        let a = _mm256_movemask_epi8(lo) as u32 as u64;
        let b = _mm256_movemask_epi8(hi) as u32 as u64;
        out[q] = a | (b << 32);
        lo = _mm256_add_epi8(lo, lo);
        hi = _mm256_add_epi8(hi, hi);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx2")]
unsafe fn planes8_avx512(row: &[u32; 64], group: usize) -> [u64; 8] {
    use std::arch::x86_64::*;
    let p = row.as_ptr();
    let c = _mm512_set1_epi32(8 * group as i32);
    // SAFETY: `row` holds 64 words and 16 * i + 16 <= 64.
    let b: [__m128i; 4] = std::array::from_fn(|i| unsafe {
        _mm512_cvtepi32_epi8(_mm512_srlv_epi32(
            _mm512_loadu_si512(p.add(16 * i).cast()),
            c,
        ))
    });
    let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b[0]), b[1]);
    let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b[2]), b[3]);
    let bytes = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
    std::array::from_fn(|q| _mm512_test_epi8_mask(bytes, _mm512_set1_epi8((1u8 << q) as i8)))
}

/// An 8x8 matrix of bytes, a row a word, transposed.
pub(super) fn transpose_bytes(r: &mut [u64; 8]) {
    for i in 0..4 {
        let t = ((r[i] >> 32) ^ r[i + 4]) & 0xFFFF_FFFF;
        r[i] ^= t << 32;
        r[i + 4] ^= t;
    }
    for i in [0, 1, 4, 5] {
        let t = ((r[i] >> 16) ^ r[i + 2]) & 0x0000_FFFF_0000_FFFF;
        r[i] ^= t << 16;
        r[i + 2] ^= t;
    }
    for i in [0, 2, 4, 6] {
        let t = ((r[i] >> 8) ^ r[i + 1]) & 0x00FF_00FF_00FF_00FF;
        r[i] ^= t << 8;
        r[i + 1] ^= t;
    }
}

/// The `k` bit-planes of `h` rows of magnitudes: bit x of `planes[q][y]` is bit q of the sample at
/// (x, y). Eight samples' bytes are turned into eight planes' bytes at a time.
fn build(h: usize, k: usize, mag: &[u32], row_top: &[u32; 64], planes: &mut [[u64; 64]]) {
    #[cfg(target_arch = "x86_64")]
    let isa = crate::decode::simd::isa();
    #[cfg(target_arch = "x86_64")]
    let avx512 = isa == crate::decode::simd::Isa::Avx512
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "x86_64")]
    let avx2 = isa != crate::decode::simd::Isa::Base;
    for y in 0..h {
        let rtop = row_top[y];
        if rtop == 0 {
            for p in &mut planes[..k] {
                p[y] = 0;
            }
            continue;
        }
        let rk = (32 - rtop.leading_zeros() as usize).min(k);
        let row = &mag[y * 64..][..64];
        #[cfg(target_arch = "aarch64")]
        {
            let row: &[u32; 64] = row.try_into().expect("64 samples");
            for j in 0..rk.div_ceil(8) {
                let r = planes8(row, j);
                for (q, &word) in r.iter().enumerate().take(rk - 8 * j) {
                    planes[8 * j + q][y] = word;
                }
            }
            for p in &mut planes[rk..k] {
                p[y] = 0;
            }
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if avx512 {
            let row: &[u32; 64] = row.try_into().expect("64 samples");
            for j in 0..rk.div_ceil(8) {
                // SAFETY: AVX-512BW + AVX2 were detected above.
                let r = unsafe { planes8_avx512(row, j) };
                for (q, &word) in r.iter().enumerate().take(rk - 8 * j) {
                    planes[8 * j + q][y] = word;
                }
            }
            for p in &mut planes[rk..k] {
                p[y] = 0;
            }
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            let row: &[u32; 64] = row.try_into().expect("64 samples");
            for j in 0..rk.div_ceil(8) {
                // SAFETY: AVX2 was detected by `simd::isa()`.
                let r = unsafe { planes8_avx2(row, j) };
                for (q, &word) in r.iter().enumerate().take(rk - 8 * j) {
                    planes[8 * j + q][y] = word;
                }
            }
            for p in &mut planes[rk..k] {
                p[y] = 0;
            }
            continue;
        }
        #[allow(unreachable_code)]
        {
            for j in 0..rk.div_ceil(8) {
                let mut narrow = [0u8; 64];
                for (n, &m) in narrow.iter_mut().zip(row) {
                    *n = (m >> (8 * j)) as u8;
                }
                let mut r: [u64; 8] = std::array::from_fn(|g| {
                    transpose8(u64::from_le_bytes(
                        narrow[8 * g..][..8].try_into().expect("8 bytes"),
                    ))
                });
                transpose_bytes(&mut r);
                for (q, &word) in r.iter().enumerate().take(rk - 8 * j) {
                    planes[8 * j + q][y] = word;
                }
            }
            for p in &mut planes[rk..k] {
                p[y] = 0;
            }
        }
    }
}

/// Pass census of a block, in coding order. Blocks over 64 samples wide or high are counted
/// in tiles of 64x64 that share the block's bit-planes.
pub(crate) fn block(w: usize, h: usize, src: Src) -> Vec<Pass> {
    SCRATCH.with(|s| {
        let s = &mut *s.borrow_mut();
        let tiles = (0..h).step_by(64).flat_map(|y| {
            (0..w)
                .step_by(64)
                .map(move |x| (x, y, (w - x).min(64), (h - y).min(64)))
        });
        let one = w <= 64 && h <= 64;
        let top = tiles.clone().fold(0, |a, (x, y, tw, th)| {
            a | s.load(tw, th, shifted(src, x, y))
        });
        if top == 0 {
            return Vec::new();
        }
        let k = 32 - top.leading_zeros() as usize;
        let mut out: Vec<Pass> = Vec::new();
        for (x, y, tw, th) in tiles {
            if !one {
                s.load(tw, th, shifted(src, x, y));
            }
            let p = s.count(tw, th, k);
            if out.is_empty() {
                out = p;
                continue;
            }
            for (o, q) in out.iter_mut().zip(p) {
                o.bits += q.bits;
                o.dist += q.dist;
            }
        }
        out
    })
}

/// `src` from the sample at (`x`, `y`) on.
fn shifted(src: Src, x: usize, y: usize) -> Src {
    match src {
        Src::Int { values, stride } => Src::Int {
            values: &values[y * stride + x..],
            stride,
        },
        Src::Short { values, stride } => Src::Short {
            values: &values[y * stride + x..],
            stride,
        },
        Src::Float {
            values,
            stride,
            inv,
        } => Src::Float {
            values: &values[y * stride + x..],
            stride,
            inv,
        },
        Src::Quant { values, stride } => Src::Quant {
            values: &values[y * stride + x..],
            stride,
        },
        Src::Long { values, stride } => Src::Long {
            values: &values[y * stride + x..],
            stride,
        },
        Src::Exact {
            values,
            exact,
            stride,
        } => Src::Exact {
            values: &values[y * stride + x..],
            exact: &exact[y * stride + x..],
            stride,
        },
    }
}

impl Scratch {
    /// Quantises a tile of at most 64x64 samples; returns the OR of its magnitudes.
    fn load(&mut self, w: usize, h: usize, src: Src) -> u32 {
        if self.mag.len() < 64 * h {
            self.mag.resize(64 * h, 0);
        }
        quantise(w, h, src, &mut self.mag, &mut self.row_top)
    }

    /// Census of the loaded tile with `k` bit-planes.
    fn count(&mut self, w: usize, h: usize, k: usize) -> Vec<Pass> {
        self.planes.resize(k + 2, [0; 64]);
        self.sig.resize(k + 2, [0; 64]);
        build(h, k, &self.mag, &self.row_top, &mut self.planes);
        self.sig[k][..h].fill(0);
        self.sig[k + 1][..h].fill(0);
        for q in (0..k).rev() {
            for y in 0..h {
                self.sig[q][y] = self.sig[q + 1][y] | self.planes[q][y];
            }
        }
        passes(w, h, k, &self.mag, &self.planes, &self.sig)
    }
}

/// A tile's magnitudes `mag`, its size, and a mask `wm` of the columns it has.
struct Ctx<'a> {
    w: usize,
    h: usize,
    wm: u64,
    mag: &'a [u32],
}

impl Ctx<'_> {
    fn count(&self, set: &[u64]) -> f64 {
        set[..self.h].iter().map(|x| x.count_ones()).sum::<u32>() as f64
    }

    /// The squared error taken off when the samples of `set` turn significant at plane `p`: each is
    /// then read as one and a half times the plane's weight.
    fn fresh(&self, set: &[u64], p: usize) -> f64 {
        if p == 0 {
            return self.count(set);
        }
        let mut n = 0u64;
        let mut sum = 0u64;
        for (y, &m) in set[..self.h].iter().enumerate() {
            let mut m = m;
            while m != 0 {
                let x = m.trailing_zeros() as usize;
                m &= m - 1;
                sum += u64::from(self.mag[y * 64 + x]);
                n += 1;
            }
        }
        if n == 0 {
            return 0.0;
        }
        let n = n as f64;
        let r = 1.5 * (1u64 << p) as f64;
        2.0 * r * (sum as f64) - r * r * n
    }

    /// Bits to tell which of the candidates `cand` are `hit`, estimated cell by cell of 8x8
    /// samples.
    fn cells(&self, cand: &[u64], hit: &[u64]) -> f64 {
        let tab = entropy();
        let cw = self.w.div_ceil(8);
        let mut bits = 0.0f32;
        for y0 in (0..self.h).step_by(8) {
            let y1 = (y0 + 8).min(self.h);
            let any_hit = hit[y0..y1].iter().fold(0u64, |a, &x| a | x);
            if any_hit == 0 {
                continue;
            }
            let n = cand[y0..y1].iter().fold(0, |a, &x| a + bytecount(x));
            let k = hit[y0..y1].iter().fold(0, |a, &x| a + bytecount(x));
            for c in 0..cw {
                bits += tab[(n >> (8 * c)) as usize & 0xFF][(k >> (8 * c)) as usize & 0xFF];
            }
        }
        bits as f64
    }
}

/// The passes of a tile with `k` bit-planes, in coding order.
fn passes(
    w: usize,
    h: usize,
    k: usize,
    mag: &[u32],
    b: &[[u64; 64]],
    sig: &[[u64; 64]],
) -> Vec<Pass> {
    let cx = Ctx {
        w,
        h,
        wm: if w == 64 { !0 } else { (1 << w) - 1 },
        mag,
    };
    let mut out = Vec::with_capacity(3 * k - 2);
    let mut csp = [0u64; 64];
    let mut hit = [0u64; 64];
    for p in (0..k).rev() {
        let before = &sig[p + 1];
        let first = p + 1 == k;
        if first {
            csp[..h].fill(0);
        } else {
            let mut sig_n = 0u32;
            for y in 0..h {
                let up = if y > 0 { before[y - 1] } else { 0 };
                let down = if y + 1 < h { before[y + 1] } else { 0 };
                let r = before[y] | up | down;
                // The significance pass visits the insignificant neighbours of significant samples.
                let c = (r | r << 1 | r >> 1) & !before[y] & cx.wm;
                let hmask = c & b[p][y];
                csp[y] = c;
                hit[y] = hmask;
                sig_n += hmask.count_ones();
            }
            out.push(if sig_n == 0 {
                Pass {
                    kind: 0,
                    bits: 0.0,
                    dist: 0.0,
                }
            } else {
                Pass {
                    kind: 0,
                    bits: (cx.cells(&csp, &hit) + sig_n as f64) as f32,
                    dist: cx.fresh(&hit, p),
                }
            });
            let after = &sig[p + 2];
            let (mut later_n, mut later_k) = (0u32, 0u32);
            let (mut first_n, mut first_k) = (0u32, 0u32);
            let (mut n_one, mut n_zero) = (0u32, 0u32);
            for y in 0..h {
                let bef = before[y];
                if bef == 0 {
                    continue;
                }
                let aft = after[y];
                let bp = b[p][y];
                let first_ref = bef & !aft;
                later_n += aft.count_ones();
                later_k += (aft & bp).count_ones();
                first_n += first_ref.count_ones();
                first_k += (first_ref & bp).count_ones();
                let one_y = bef & bp;
                n_one += one_y.count_ones();
                n_zero += (bef & !bp).count_ones();
            }
            let total_ref = n_one + n_zero;
            let (bits, dist) = if total_ref == 0 {
                (0.0f32, 0.0f64)
            } else {
                let bits = (h2(first_k as f64, first_n as f64) + h2(later_k as f64, later_n as f64))
                    as f32;
                let dist = if p == 0 {
                    n_zero as f64
                } else {
                    let (low_one, low_zero) = if (total_ref as usize) * 2 > p * h && p <= 4 {
                        let (mut lo, mut lz) = (0.0f64, 0.0f64);
                        for q in 0..p {
                            let (mut co, mut cz) = (0u32, 0u32);
                            for y in 0..h {
                                let bef = before[y];
                                if bef == 0 {
                                    continue;
                                }
                                let bq = b[q][y];
                                let bp = b[p][y];
                                co += (bq & bef & bp).count_ones();
                                cz += (bq & bef & !bp).count_ones();
                            }
                            let scale = (1u64 << q) as f64;
                            lo += co as f64 * scale;
                            lz += cz as f64 * scale;
                        }
                        (lo, lz)
                    } else {
                        let mask = (1u32 << p) - 1;
                        let (mut so, mut sz) = (0u64, 0u64);
                        for y in 0..h {
                            let mut m = before[y];
                            if m == 0 {
                                continue;
                            }
                            let bp = b[p][y];
                            while m != 0 {
                                let x = m.trailing_zeros() as usize;
                                let bit = 1u64 << x;
                                m &= m - 1;
                                let v = u64::from(mag[y * 64 + x] & mask);
                                if bp & bit != 0 {
                                    so += v;
                                } else {
                                    sz += v;
                                }
                            }
                        }
                        (so as f64, sz as f64)
                    };
                    let q = (1u64 << p) as f64;
                    let q4 = (1u64 << (2 * p - 2)) as f64;
                    q * low_one - q4 * (n_one as f64) + 3.0 * q4 * (n_zero as f64) - q * low_zero
                };
                (bits, dist)
            };
            out.push(Pass {
                kind: 1,
                bits,
                dist,
            });
        }
        let mut cln_n = 0u32;
        for y in 0..h {
            let c = !before[y] & !csp[y] & cx.wm;
            let hmask = c & b[p][y];
            csp[y] = c;
            hit[y] = hmask;
            cln_n += hmask.count_ones();
        }
        out.push(if cln_n == 0 {
            Pass {
                kind: 2,
                bits: 0.0,
                dist: 0.0,
            }
        } else {
            Pass {
                kind: 2,
                bits: (cx.cells(&csp, &hit) + cln_n as f64) as f32,
                dist: cx.fresh(&hit, p),
            }
        });
    }
    out
}

/// Rate scale per pass depth and class, fitted on blocks coded in full.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Scale([[f64; 3]; 8]);

/// A pass's bit-plane below the block's first, capped at seven.
fn depth(pass: usize) -> usize {
    pass.div_ceil(3).min(7)
}

impl Scale {
    /// Typical scale, before any block is coded.
    pub const PRIOR: Scale = Scale([[0.11, 0.13, 0.07]; 8]);

    /// Predicted cumulative `(bytes, distortion)` after each pass.
    pub fn points(&self, c: &[Pass]) -> Vec<(f64, f64)> {
        let (mut r, mut d) = (0.0, 0.0);
        c.iter()
            .enumerate()
            .map(|(i, p)| {
                r += p.bits as f64 * self.0[depth(i)][p.kind as usize] + 0.02;
                d += p.dist;
                (r, d)
            })
            .collect()
    }
}

/// Sums for a fit of bytes per census bit, taken a block at a time.
#[derive(Default)]
pub(crate) struct Fit {
    num: [[f64; 3]; 8],
    den: [[f64; 3]; 8],
}

impl Fit {
    /// Takes in a block's census and the cumulative bytes of the passes it was coded to.
    pub fn add(&mut self, c: &[Pass], rates: &[u32]) {
        let mut prev = 0;
        for (i, (p, &r)) in c.iter().zip(rates).enumerate() {
            self.num[depth(i)][p.kind as usize] += r.saturating_sub(prev) as f64;
            self.den[depth(i)][p.kind as usize] += p.bits as f64;
            prev = r;
        }
    }

    /// Adds the sums of `other`.
    pub fn merge(&mut self, other: &Fit) {
        for (a, b) in self
            .num
            .iter_mut()
            .flatten()
            .zip(other.num.iter().flatten())
        {
            *a += b;
        }
        for (a, b) in self
            .den
            .iter_mut()
            .flatten()
            .zip(other.den.iter().flatten())
        {
            *a += b;
        }
    }

    /// The scale fitted so far, `prior`'s where nothing was seen.
    pub fn scale(&self, prior: &Scale) -> Scale {
        Scale(std::array::from_fn(|d| {
            std::array::from_fn(|j| match self.den[d][j] {
                n if n > 0.0 => self.num[d][j] / n,
                _ => prior.0[d][j],
            })
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codestream::BlockStyle;
    use crate::decode::geom::Orientation;
    use crate::encode::t1;

    fn noise(w: usize, h: usize, seed: u32) -> Vec<i32> {
        let mut s = seed;
        (0..w * h)
            .map(|i| {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                let v = ((s >> 12) % 4000) as i32 - 2000;
                v >> (i % 9)
            })
            .collect()
    }

    #[test]
    fn transpose_moves_bit_j_of_byte_i_to_bit_i_of_byte_j() {
        let mut s = 1u64;
        for _ in 0..64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let t = transpose8(s);
            for i in 0..8 {
                for j in 0..8 {
                    assert_eq!((s >> (8 * i + j)) & 1, (t >> (8 * j + i)) & 1);
                }
            }
        }
    }

    #[test]
    fn passes_and_distortion_match_the_coder() {
        for (w, h) in [
            (64, 64),
            (17, 13),
            (64, 5),
            (3, 64),
            (128, 32),
            (1024, 4),
            (16, 256),
        ] {
            let v = noise(w, h, (w * h) as u32);
            let src = Src::Int {
                values: &v,
                stride: w,
            };
            let c = block(w, h, src);
            let cb = t1::encode_block(
                w,
                h,
                src,
                Orientation::Hl,
                BlockStyle(0),
                10,
                Some(0.0),
                u32::MAX,
            );
            assert_eq!(c.len(), cb.passes.len(), "{w}x{h}");
            let total: f64 = c.iter().map(|p| p.dist).sum();
            let coded = cb.passes.last().expect("passes").dist;
            assert!((total - coded).abs() <= 1e-9 * coded, "{w}x{h}");
        }
    }

    #[test]
    fn empty_blocks_have_no_passes() {
        let v = vec![0; 64];
        assert!(
            block(
                8,
                8,
                Src::Int {
                    values: &v,
                    stride: 8
                }
            )
            .is_empty()
        );
    }
}
