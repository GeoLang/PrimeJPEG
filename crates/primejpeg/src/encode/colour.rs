//! Interleaved source rows to level-shifted, colour-transformed component rows in one pass.

use super::ICT;

/// The component transform applied to each pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Colour {
    /// Each sample on its own, as an integer or, where `float` says so, as `f32` bits.
    Plain([bool; 3]),
    /// The reversible transform, integers.
    Rct,
    /// The irreversible transform, `f32` bits.
    Ict,
}

/// Splits `src`, pixels of `n` samples of `b` bytes stored unsigned and big-endian, into one
/// row run per component in `out`, level shifted by `shift` and transformed as `colour` says.
pub(super) fn split(
    src: &[u8],
    (n, b): (usize, usize),
    shift: [i32; 3],
    colour: Colour,
    out: &mut [Vec<i32>],
) {
    let px = src.len() / (n * b);
    for o in out.iter_mut().take(n).filter(|o| o.len() != px) {
        o.clear();
        o.resize(px, 0);
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let done = match b == 1 && crate::decode::simd::vectors() {
        // SAFETY: `vectors` has seen to it that the unit `pack` is built for is there.
        true => unsafe { pack::split8(src, n, shift, colour, out) },
        false => 0,
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0;
    crate::decode::simd::wide(
        #[inline(always)]
        || plain(&src[done * n * b..], (n, b), shift, colour, out, done),
    );
}

/// [`split`] one pixel at a time from pixel `at` on.
#[inline(always)]
fn plain(
    src: &[u8],
    (n, b): (usize, usize),
    shift: [i32; 3],
    colour: Colour,
    out: &mut [Vec<i32>],
    at: usize,
) {
    let get = |q: &[u8], k: usize| match b {
        2 => i32::from(u16::from_be_bytes([q[2 * k], q[2 * k + 1]])),
        _ => i32::from(q[k]),
    };
    for (i, q) in src.chunks_exact(n * b).enumerate() {
        let s: [i32; 3] = std::array::from_fn(|k| if k < n { get(q, k) - shift[k] } else { 0 });
        let v = transform(s, colour);
        for (o, v) in out.iter_mut().zip(v).take(n) {
            o[at + i] = v;
        }
    }
}

/// One pixel's component values, as integers or `f32` bits.
#[inline(always)]
fn transform([r, g, b]: [i32; 3], colour: Colour) -> [i32; 3] {
    let f = |v: f32| v.to_bits() as i32;
    match colour {
        Colour::Plain(float) => std::array::from_fn(|k| {
            if float[k] {
                f([r, g, b][k] as f32)
            } else {
                [r, g, b][k]
            }
        }),
        Colour::Rct => [(r + 2 * g + b) >> 2, b - g, r - g],
        Colour::Ict => ICT.map(|k| f(k[0] * r as f32 + k[1] * g as f32 + k[2] * b as f32)),
    }
}

#[cfg(target_arch = "x86_64")]
mod pack {
    use super::{Colour, ICT};
    use std::arch::x86_64::*;

    /// Byte `k` of each of 8 pixels of 3 bytes from the low and high halves of 24 bytes.
    const PICK: [[[i8; 16]; 2]; 3] = {
        let mut m = [[[-1i8; 16]; 2]; 3];
        let mut k = 0;
        while k < 3 {
            let mut j = 0;
            while j < 8 {
                let at = k + 3 * j;
                if at < 16 {
                    m[k][0][j] = at as i8;
                } else {
                    m[k][1][j] = (at - 8) as i8;
                }
                j += 1;
            }
            k += 1;
        }
        m
    };

    /// [`super::split`] for 8-bit samples over whole runs of 8 pixels; returns the pixels done.
    #[target_feature(enable = "avx2")]
    pub(super) fn split8(
        src: &[u8],
        n: usize,
        shift: [i32; 3],
        colour: Colour,
        out: &mut [Vec<i32>],
    ) -> usize {
        let px = src.len() / n;
        let runs = px / 8;
        let s = shift.map(|s| _mm256_set1_epi32(s));
        let store = |o: &mut [i32], i: usize, v: __m256i| {
            // SAFETY: `o` holds `px` values and `i + 8 <= px`.
            unsafe { _mm256_storeu_si256(o[i..i + 8].as_mut_ptr().cast(), v) }
        };
        if n == 1 {
            let float = matches!(colour, Colour::Plain([true, ..]));
            for r in 0..runs {
                // SAFETY: `src` holds at least `8 * runs` bytes.
                let v = unsafe { _mm_loadl_epi64(src[8 * r..].as_ptr().cast()) };
                let v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(v), s[0]);
                let v = if float {
                    _mm256_castps_si256(_mm256_cvtepi32_ps(v))
                } else {
                    v
                };
                store(&mut out[0], 8 * r, v);
            }
            return 8 * runs;
        }
        if n != 3 {
            return 0;
        }
        let pick = PICK.map(|h| {
            // SAFETY: each half is 16 bytes.
            h.map(|m| unsafe { _mm_loadu_si128(m.as_ptr().cast()) })
        });
        let k = ICT.map(|row| row.map(|c| _mm256_set1_ps(c)));
        let [o0, o1, o2] = out else {
            return 0;
        };
        for r in 0..runs {
            let q = &src[24 * r..24 * r + 24];
            // SAFETY: `q` holds 24 bytes, read as bytes 0..16 and 8..24.
            let (lo, hi) = unsafe {
                (
                    _mm_loadu_si128(q.as_ptr().cast()),
                    _mm_loadu_si128(q[8..].as_ptr().cast()),
                )
            };
            let [r0, g0, b0] = std::array::from_fn(|c| {
                let v = _mm_or_si128(
                    _mm_shuffle_epi8(lo, pick[c][0]),
                    _mm_shuffle_epi8(hi, pick[c][1]),
                );
                _mm256_sub_epi32(_mm256_cvtepu8_epi32(v), s[c])
            });
            let v = match colour {
                Colour::Rct => [
                    _mm256_srai_epi32::<2>(_mm256_add_epi32(
                        _mm256_add_epi32(r0, _mm256_slli_epi32::<1>(g0)),
                        b0,
                    )),
                    _mm256_sub_epi32(b0, g0),
                    _mm256_sub_epi32(r0, g0),
                ],
                Colour::Ict => {
                    let (r, g, b) = (
                        _mm256_cvtepi32_ps(r0),
                        _mm256_cvtepi32_ps(g0),
                        _mm256_cvtepi32_ps(b0),
                    );
                    k.map(|k| {
                        let v = _mm256_add_ps(_mm256_mul_ps(k[0], r), _mm256_mul_ps(k[1], g));
                        _mm256_castps_si256(_mm256_add_ps(v, _mm256_mul_ps(k[2], b)))
                    })
                }
                Colour::Plain(float) => {
                    let f = |v: __m256i, float: bool| match float {
                        true => _mm256_castps_si256(_mm256_cvtepi32_ps(v)),
                        false => v,
                    };
                    [f(r0, float[0]), f(g0, float[1]), f(b0, float[2])]
                }
            };
            store(o0, 8 * r, v[0]);
            store(o1, 8 * r, v[1]);
            store(o2, 8 * r, v[2]);
        }
        8 * runs
    }
}

/// The loops of the x86 module for Arm's vector unit, whose loads take pixels of three bytes
/// apart by themselves.
#[cfg(target_arch = "aarch64")]
mod pack {
    use super::{Colour, ICT};
    use std::arch::aarch64::*;

    /// The 16 bytes `v` as four runs of four 32-bit values, each less `shift`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn fours(v: uint8x16_t, shift: i32) -> [int32x4_t; 4] {
        let (lo, hi) = (vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v));
        let wide = [
            vmovl_u16(vget_low_u16(lo)),
            vmovl_high_u16(lo),
            vmovl_u16(vget_low_u16(hi)),
            vmovl_high_u16(hi),
        ];
        wide.map(|v| vsubq_s32(vreinterpretq_s32_u32(v), vdupq_n_s32(shift)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn float(v: int32x4_t) -> int32x4_t {
        vreinterpretq_s32_f32(vcvtq_f32_s32(v))
    }

    /// [`super::split`] for 8-bit samples over whole runs of 16 pixels; returns the pixels
    /// done.
    #[target_feature(enable = "neon")]
    pub(super) fn split8(
        src: &[u8],
        n: usize,
        shift: [i32; 3],
        colour: Colour,
        out: &mut [Vec<i32>],
    ) -> usize {
        let runs = src.len() / n / 16;
        let store = |o: &mut [i32], i: usize, v: [int32x4_t; 4]| {
            for (o, v) in o[i..i + 16].as_chunks_mut::<4>().0.iter_mut().zip(v) {
                // SAFETY: a chunk holds 4 values.
                unsafe { vst1q_s32(o.as_mut_ptr(), v) }
            }
        };
        if n == 1 {
            let floats = matches!(colour, Colour::Plain([true, ..]));
            for (r, q) in src.as_chunks::<16>().0.iter().take(runs).enumerate() {
                // SAFETY: `q` holds 16 bytes.
                let v = fours(unsafe { vld1q_u8(q.as_ptr()) }, shift[0]);
                let v = if floats { v.map(|v| float(v)) } else { v };
                store(&mut out[0], 16 * r, v);
            }
            return 16 * runs;
        }
        let [o0, o1, o2] = out else {
            return 0;
        };
        if n != 3 {
            return 0;
        }
        let k = ICT.map(|row| row.map(|c| vdupq_n_f32(c)));
        for (r, q) in src.as_chunks::<48>().0.iter().take(runs).enumerate() {
            // SAFETY: `q` holds 16 pixels of three bytes.
            let v = unsafe { vld3q_u8(q.as_ptr()) };
            let (r0, g0, b0) = (
                fours(v.0, shift[0]),
                fours(v.1, shift[1]),
                fours(v.2, shift[2]),
            );
            let v: [[int32x4_t; 4]; 3] = match colour {
                Colour::Rct => [
                    std::array::from_fn(|j| {
                        let sum = vaddq_s32(vaddq_s32(r0[j], vshlq_n_s32::<1>(g0[j])), b0[j]);
                        vshrq_n_s32::<2>(sum)
                    }),
                    std::array::from_fn(|j| vsubq_s32(b0[j], g0[j])),
                    std::array::from_fn(|j| vsubq_s32(r0[j], g0[j])),
                ],
                Colour::Ict => k.map(|k| {
                    std::array::from_fn(|j| {
                        let (r, g, b) = (
                            vcvtq_f32_s32(r0[j]),
                            vcvtq_f32_s32(g0[j]),
                            vcvtq_f32_s32(b0[j]),
                        );
                        let y = vaddq_f32(vmulq_f32(k[0], r), vmulq_f32(k[1], g));
                        vreinterpretq_s32_f32(vaddq_f32(y, vmulq_f32(k[2], b)))
                    })
                }),
                Colour::Plain(floats) => {
                    let f = |v: [int32x4_t; 4], floats: bool| match floats {
                        true => v.map(|v| float(v)),
                        false => v,
                    };
                    [f(r0, floats[0]), f(g0, floats[1]), f(b0, floats[2])]
                }
            };
            store(o0, 16 * r, v[0]);
            store(o1, 16 * r, v[1]);
            store(o2, 16 * r, v[2]);
        }
        16 * runs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_rows_match_one_pixel_at_a_time() {
        let mut seed = 3u32;
        let src: Vec<u8> = (0..3 * 1003)
            .map(|_| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                (seed >> 16) as u8
            })
            .collect();
        let kinds = [
            Colour::Rct,
            Colour::Ict,
            Colour::Plain([false; 3]),
            Colour::Plain([true; 3]),
            Colour::Plain([false, true, false]),
        ];
        for (n, b) in [(3, 1), (1, 1), (3, 2), (1, 2)] {
            for colour in kinds {
                if n == 1 && !matches!(colour, Colour::Plain(_)) {
                    continue;
                }
                let len = src.len() / (n * b) * (n * b);
                let mut got = vec![Vec::new(); 3];
                split(&src[..len], (n, b), [128, 100, 7], colour, &mut got);
                let mut want = vec![vec![0; len / (n * b)]; n];
                plain(&src[..len], (n, b), [128, 100, 7], colour, &mut want, 0);
                assert_eq!(&got[..n], &want[..], "{n} {b} {colour:?}");
            }
        }
    }
}
