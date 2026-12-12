//! The row helpers and the sample kernel of the parent module for Arm, which has no bit
//! deposit: the sample kernel's masks are fields of low bits that the stream fills in turn,
//! so its deposits are shifts, and the refinement passes deposit a nibble at a time, as
//! `deal` has it.

use std::arch::aarch64::*;

use super::{CTX, Lane, REC, ROW, Row, Scratch, load64};

pub(in crate::decode::ht) fn available() -> bool {
    true
}

/// `super::super::signed` over whole vectors; returns the samples done.
pub(in crate::decode::ht) fn signed(
    src: &[u16],
    dst: &mut [i16],
    down: u32,
    up: u32,
    tops: &mut [u16; 16],
) -> usize {
    let (src, _) = src.as_chunks::<8>();
    let (dst, _) = dst.as_chunks_mut::<8>();
    // SAFETY: Arm processors have the vector unit; every load and store is of eight words
    // of the chunks or of `tops`.
    unsafe {
        let (mag, shift) = (vdupq_n_u16(0x7FFF), vdupq_n_s16(up as i16 - down as i16));
        let mut top = vld1q_u16(tops.as_ptr());
        for (d, s) in dst.iter_mut().zip(src) {
            let v = vld1q_u16(s.as_ptr());
            let (m, sign) = (
                vandq_u16(v, mag),
                vreinterpretq_u16_s16(vshrq_n_s16::<15>(vreinterpretq_s16_u16(v))),
            );
            top = vmaxq_u16(top, m);
            let m = vshlq_u16(m, shift);
            vst1q_s16(
                d.as_mut_ptr(),
                vreinterpretq_s16_u16(vsubq_u16(veorq_u16(m, sign), sign)),
            );
        }
        vst1q_u16(tops.as_mut_ptr(), top);
    }
    8 * dst.len().min(src.len())
}

/// Adds `add[k]` to each of the 16 samples of row `r` whose bit is set in `m[k]`.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn bump<const N: usize>(v: &mut [u16; 16], r: usize, m: [u64; N], add: [u16; N]) {
    let (mut lo, mut hi) = (vdupq_n_u16(0), vdupq_n_u16(0));
    for (m, add) in m.into_iter().zip(add) {
        // A byte per two columns, the first in bit 0 and the second in bit 4.
        let b = vcreate_u8(m >> r & ROW);
        let cols = vzip_u8(vand_u8(b, vdup_n_u8(1)), vshr_n_u8::<4>(b));
        lo = vmlaq_n_u16(lo, vmovl_u8(cols.0), add);
        hi = vmlaq_n_u16(hi, vmovl_u8(cols.1), add);
    }
    // SAFETY: `v` is 16 words.
    unsafe {
        let p = v.as_mut_ptr();
        vst1q_u16(p, vaddq_u16(vld1q_u16(p), lo));
        vst1q_u16(p.add(8), vaddq_u16(vld1q_u16(p.add(8)), hi));
    }
}

/// Contexts of the next row from this row's entries.
#[target_feature(enable = "neon")]
pub(super) fn contexts(row: &mut Row, q8: usize) {
    let base = std::ptr::from_mut(row).cast::<u8>();
    for q in (0..q8).step_by(4) {
        // SAFETY: `lead` is before `rec` and eight spare entries after its quads, in one
        // `repr(C)` struct, so the three loads stay inside it; `ctx` has `q8` and more.
        unsafe {
            let rec = base.add(REC).cast::<u32>().add(q);
            let mid = vld1q_u32(rec);
            let west = vorrq_u32(vshrq_n_u32::<2>(vld1q_u32(rec.sub(1))), mid);
            let east = vorrq_u32(vshlq_n_u32::<2>(vld1q_u32(rec.add(1))), mid);
            let ctx = vorrq_u32(
                vandq_u32(vshrq_n_u32::<14>(west), vdupq_n_u32(0x80)),
                vandq_u32(vshrq_n_u32::<15>(east), vdupq_n_u32(0x100)),
            );
            vst1q_u32(base.add(CTX).cast::<u32>().add(q), ctx);
        }
    }
}

/// Clears the row's entries and prefixes and notes which quads have no context from above.
#[target_feature(enable = "neon")]
pub(super) fn row_begin(row: &mut Row, l: &Lane) {
    let q8 = l.shape.q8;
    row.rec[..q8].fill(0);
    row.up[..q8 / 2].fill(0);
    // SAFETY: the load reads the four words of the array.
    let place = unsafe { vld1q_u32([1, 2, 4, 8].as_ptr()) };
    for k in 0..l.shape.qs.div_ceil(64) {
        let mut none = 0u64;
        for (q, c) in row.ctx[64 * k..q8.min(64 * k + 64)]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            // SAFETY: as above.
            let zero = vceqzq_u32(unsafe { vld1q_u32(c.as_ptr()) });
            none |= (vaddvq_u32(vandq_u32(zero, place)) as u64) << (4 * q);
        }
        row.bare[k] = super::bare(l, k, none);
    }
}

/// MagSgn of one quad row from the walk's row: two rows of 16-bit words, the sign in bit
/// 15 and below it twice the magnitude with the half step above plane `p0`.
///
/// Every sample's bit count is known before any is read, so each quad of a group of eight
/// takes its fields from its own window of the stream, without waiting on the quad before.
///
/// # Safety
/// `ms` must be the lane's unstuffed MagSgn stream, readable `8 * q8 + 8` bytes past its
/// end; `top` and `bottom` must have `2 * q8` words.
#[target_feature(enable = "neon")]
pub(super) unsafe fn samples(
    row: &Row,
    l: &mut Lane,
    ms: *const u8,
    _: &mut Scratch,
    edges: &mut [Vec<u32>; 2],
    top: &mut [u16],
    bottom: &mut [u16],
) {
    let (q8, p0) = (l.shape.q8, l.p0);
    let [a, b] = edges;
    let (above, below) = if l.flip == 0 { (&*a, b) } else { (&*b, a) };
    l.flip ^= 1;
    let (z, one, low, byte) = (
        vdupq_n_u32(0),
        vdupq_n_u32(1),
        vdupq_n_u32(15),
        vdupq_n_u32(0xFF),
    );
    let ones = |v: uint32x4_t| vreinterpretq_u32_u8(vcntq_u8(vreinterpretq_u8_u32(v)));
    let mut most = z;
    let mut at = l.ms_at;
    // SAFETY: every group read or written is of quads below `q8`, at most `QM`: the row's
    // arrays and the two bottom rows have that many and their spare entries, and the
    // caller vouches for the stream and the output rows.
    unsafe {
        let (rec, up) = (row.rec.as_ptr(), row.up.as_ptr().cast::<u32>());
        let (raw, near) = (row.raw.as_ptr().cast::<u32>(), above.as_ptr().cast::<u8>());
        for q in (0..q8).step_by(8) {
            let e = [vld1q_u32(rec.add(q)), vld1q_u32(rec.add(q + 4))];
            if vmaxvq_u32(vandq_u32(vorrq_u32(e[0], e[1]), vdupq_n_u32(0x00F0_0000))) == 0 {
                top[2 * q..2 * q + 16].fill(0);
                bottom[2 * q..2 * q + 16].fill(0);
                below[1 + q..1 + q + 8].fill(0);
                continue;
            }
            // Per quad: rho, e1 and ek over its bound in the low nibble, and its bit count.
            let (mut quads, mut bits) = ([0u32; 8], [0u32; 8]);
            let mut widest = z;
            for (h, e) in e.into_iter().enumerate() {
                let k = q + 4 * h;
                // Residuals: both quads of a pair read the pair's window, each by its own
                // half of the prefix entry.
                let entry = vld1q_u32(up.add(k));
                let window = vld1q_u32(raw.add(k));
                let window = vtrn1q_u32(window, window);
                let to_suffix =
                    vminq_u32(vandq_u32(vshrq_n_u32::<8>(entry), byte), vdupq_n_u32(32));
                let suffix = vandq_u32(vshrq_n_u32::<16>(entry), byte);
                let to_suffix = vnegq_s32(vreinterpretq_s32_u32(to_suffix));
                let u = vaddq_u32(
                    vshrq_n_u32::<24>(entry),
                    vandq_u32(vshlq_u32(window, to_suffix), suffix),
                );
                // Exponent bound: the longest of the four samples above the quad.
                let west = vreinterpretq_u32_u8(vld1q_u8(near.add(4 * (1 + k) - 2)));
                let east = vreinterpretq_u32_u8(vld1q_u8(near.add(4 * (1 + k) + 2)));
                let over = vorrq_u32(west, east);
                let over = vandq_u32(
                    vorrq_u32(over, vshrq_n_u32::<16>(over)),
                    vdupq_n_u32(0xFFFF),
                );
                let length = vsubq_s32(vdupq_n_s32(30), vreinterpretq_s32_u32(vclzq_u32(over)));
                let kappa = vreinterpretq_u32_s32(vmaxq_s32(length, vdupq_n_s32(0)));
                let kappa = vandq_u32(kappa, vtstq_u32(e, vdupq_n_u32(0x8000)));
                let planes = vaddq_u32(u, kappa);
                widest = vmaxq_u32(widest, planes);
                let bound = vminq_u32(vaddq_u32(planes, one), low);
                let qv = vorrq_u32(vandq_u32(vshrq_n_u32::<16>(e), vdupq_n_u32(0xFFF0)), bound);
                vst1q_u32(quads[4 * h..].as_mut_ptr(), qv);
                let rho = vandq_u32(vshrq_n_u32::<20>(e), low);
                let less = ones(vandq_u32(vshrq_n_u32::<28>(e), rho));
                vst1q_u32(
                    bits[4 * h..].as_mut_ptr(),
                    vsubq_u32(vmulq_u32(ones(rho), bound), less),
                );
            }
            most = vmaxq_u32(most, widest);
            let wide = vmaxvq_u32(widest);
            if wide <= 7 {
                // Fields of at most eight bits: four quads a step, a sample to a byte.
                for p in [0, 4] {
                    let quad = vld1q_u32(quads[p..].as_ptr());
                    let (word, v1) = quads_bytes(quad, ms, at, p0);
                    at += bits[p..p + 4].iter().sum::<u32>() as usize;
                    let k = q + p;
                    vst1q_u16(top.as_mut_ptr().add(2 * k), vuzp1q_u16(word[0], word[1]));
                    vst1q_u16(bottom.as_mut_ptr().add(2 * k), vuzp2q_u16(word[0], word[1]));
                    vst1q_u16(
                        below.as_mut_ptr().add(1 + k).cast(),
                        vuzp2q_u16(v1[0], v1[1]),
                    );
                }
                continue;
            }
            // Fields of at most nine bits lie within two bytes from their first.
            let narrow = wide <= 8;
            for p in (0..8).step_by(2) {
                let pair = [quads[p], quads[p + 1]];
                let (word, v1) = if narrow {
                    pair_narrow(pair, ms, at, p0)
                } else {
                    pair_wide(pair, ms, at, p0)
                };
                at += (bits[p] + bits[p + 1]) as usize;
                let k = q + p;
                // Samples 0 and 2 are a quad's top row, 1 and 3 its bottom row.
                vst1_u16(
                    top.as_mut_ptr().add(2 * k),
                    vget_low_u16(vuzp1q_u16(word, word)),
                );
                vst1_u16(
                    bottom.as_mut_ptr().add(2 * k),
                    vget_low_u16(vuzp2q_u16(word, word)),
                );
                vst1_u16(
                    below.as_mut_ptr().add(1 + k).cast(),
                    vget_low_u16(vuzp2q_u16(v1, v1)),
                );
            }
        }
    }
    l.fits &= vmaxvq_u32(most) <= 13 - p0;
    l.ms_at = at.min(l.ms_end);
}

/// The sample words and `v | 1` where significant of a quad pair whose fields are at most
/// nine bits, from bit `at` of `ms`: a sample to a 16-bit lane, its two bytes picked from
/// the window by table.
///
/// # Safety
/// `ms` must be readable 16 bytes from `at / 8`.
#[inline(always)]
unsafe fn pair_narrow(
    pair: [u32; 2],
    ms: *const u8,
    at: usize,
    p0: u32,
) -> (uint16x8_t, uint16x8_t) {
    // SAFETY: the loads read the arrays and, by the caller, 16 bytes of the stream.
    unsafe {
        let lanes = |v: [u16; 8]| vld1q_u16(v.as_ptr());
        let (z, one) = (vdupq_n_u16(0), vdupq_n_u16(1));
        let ev = vcombine_u16(vdup_n_u16(pair[0] as u16), vdup_n_u16(pair[1] as u16));
        let sig = vtstq_u16(ev, lanes([16, 32, 64, 128, 16, 32, 64, 128]));
        let ek = vtstq_u16(
            ev,
            lanes([
                1 << 12,
                1 << 13,
                1 << 14,
                1 << 15,
                1 << 12,
                1 << 13,
                1 << 14,
                1 << 15,
            ]),
        );
        let m = vandq_u16(vaddq_u16(vandq_u16(ev, vdupq_n_u16(15)), ek), sig);
        let mut end = vaddq_u16(m, vextq_u16::<7>(z, m));
        end = vaddq_u16(end, vextq_u16::<6>(z, end));
        end = vaddq_u16(end, vextq_u16::<4>(z, end));
        let off = vaddq_u16(vdupq_n_u16((at & 7) as u16), vsubq_u16(end, m));
        let index = vmlaq_n_u16(vdupq_n_u16(0x0100), vshrq_n_u16::<3>(off), 0x0101);
        let window = vld1q_u8(ms.add(at >> 3));
        let two = vreinterpretq_u16_u8(vqtbl1q_u8(window, vreinterpretq_u8_u16(index)));
        let m = vreinterpretq_s16_u16(m);
        let to = vnegq_s16(vreinterpretq_s16_u16(vandq_u16(off, vdupq_n_u16(7))));
        let field = vbicq_u16(vshlq_u16(two, to), vshlq_u16(vdupq_n_u16(!0), m));
        let e1 = vandq_u16(
            vtstq_u16(
                ev,
                lanes([
                    1 << 8,
                    1 << 9,
                    1 << 10,
                    1 << 11,
                    1 << 8,
                    1 << 9,
                    1 << 10,
                    1 << 11,
                ]),
            ),
            one,
        );
        let v = vorrq_u16(field, vshlq_u16(e1, m));
        let s = vandq_u16(sig, one);
        let v1 = vorrq_u16(v, s);
        let value = vaddq_u16(v1, vaddq_u16(s, s));
        let word = vorrq_u16(
            vshlq_u16(value, vdupq_n_s16(p0 as i16)),
            vshlq_n_u16::<15>(v),
        );
        (word, v1)
    }
}

/// The sample words and `v | 1` where significant of four quads whose fields are at most
/// eight bits, from bit `at` of `ms`, by two vectors of eight samples each: as
/// [`pair_narrow`] has them, but with offsets, gathers and fields in byte lanes, sixteen
/// samples at a time.
///
/// # Safety
/// `ms` must be readable 32 bytes from `at / 8`.
#[inline(always)]
unsafe fn quads_bytes(
    quad: uint32x4_t,
    ms: *const u8,
    at: usize,
    p0: u32,
) -> ([uint16x8_t; 2], [uint16x8_t; 2]) {
    // SAFETY: the loads read the arrays and, by the caller, 32 bytes of the stream.
    unsafe {
        let lanes = |v: [u8; 16]| vld1q_u8(v.as_ptr());
        let z = vdupq_n_u8(0);
        let bytes = vreinterpretq_u8_u32(quad);
        // Each quad's first and second byte in its four sample lanes.
        let spread = lanes([0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12]);
        let b0 = vqtbl1q_u8(bytes, spread);
        let b1 = vqtbl1q_u8(bytes, vaddq_u8(spread, vdupq_n_u8(1)));
        let high = lanes([
            16, 32, 64, 128, 16, 32, 64, 128, 16, 32, 64, 128, 16, 32, 64, 128,
        ]);
        let sig = vtstq_u8(b0, high);
        let ek = vtstq_u8(b1, high);
        let e1 = vandq_u8(
            vtstq_u8(b1, lanes([1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8])),
            vdupq_n_u8(1),
        );
        let m = vandq_u8(vaddq_u8(vandq_u8(b0, vdupq_n_u8(15)), ek), sig);
        let mut end = vaddq_u8(m, vextq_u8::<15>(z, m));
        end = vaddq_u8(end, vextq_u8::<14>(z, end));
        end = vaddq_u8(end, vextq_u8::<12>(z, end));
        end = vaddq_u8(end, vextq_u8::<8>(z, end));
        let off = vaddq_u8(vdupq_n_u8((at & 7) as u8), vsubq_u8(end, m));
        let index = vshrq_n_u8::<3>(off);
        let window = vld1q_u8_x2(ms.add(at >> 3));
        let first = vqtbl2q_u8(window, index);
        let next = vqtbl2q_u8(window, vaddq_u8(index, vdupq_n_u8(1)));
        let shift = vreinterpretq_s8_u8(vandq_u8(off, vdupq_n_u8(7)));
        let field = vorrq_u8(
            vshlq_u8(first, vnegq_s8(shift)),
            vshlq_u8(next, vsubq_s8(vdupq_n_s8(8), shift)),
        );
        let field = vbicq_u8(field, vshlq_u8(vdupq_n_u8(!0), vreinterpretq_s8_u8(m)));
        let one = vdupq_n_u16(1);
        let (mut word, mut v1) = ([vdupq_n_u16(0); 2], [vdupq_n_u16(0); 2]);
        for h in 0..2 {
            let wide = |v: uint8x16_t| match h {
                0 => vmovl_u8(vget_low_u8(v)),
                _ => vmovl_high_u8(v),
            };
            let m = vreinterpretq_s16_u16(wide(m));
            let v = vorrq_u16(wide(field), vshlq_u16(wide(e1), m));
            let s = vandq_u16(wide(sig), one);
            v1[h] = vorrq_u16(v, s);
            let value = vaddq_u16(v1[h], vaddq_u16(s, s));
            word[h] = vorrq_u16(
                vshlq_u16(value, vdupq_n_s16(p0 as i16)),
                vshlq_n_u16::<15>(v),
            );
        }
        (word, v1)
    }
}

/// [`pair_narrow`] for fields of up to 15 bits: a sample to a 32-bit lane, each quad's
/// fields shifted out of a 64-bit window.
///
/// # Safety
/// `ms` must be readable 16 bytes from `at / 8`.
#[inline(always)]
unsafe fn pair_wide(
    pair: [u32; 2],
    ms: *const u8,
    mut at: usize,
    p0: u32,
) -> (uint16x8_t, uint16x8_t) {
    // SAFETY: the loads read the arrays and, by the caller, eight bytes of the stream from
    // each quad's first.
    unsafe {
        let lanes = |v: [u32; 4]| vld1q_u32(v.as_ptr());
        let (z, one) = (vdupq_n_u32(0), vdupq_n_u32(1));
        let (mut word, mut v1) = ([z; 2], [z; 2]);
        for (i, ev) in pair.map(|q| vdupq_n_u32(q)).into_iter().enumerate() {
            let sig = vtstq_u32(ev, lanes([16, 32, 64, 128]));
            let ek = vtstq_u32(ev, lanes([1 << 12, 1 << 13, 1 << 14, 1 << 15]));
            let m = vandq_u32(vaddq_u32(vandq_u32(ev, vdupq_n_u32(15)), ek), sig);
            let s = vextq_u32::<3>(z, m);
            let s = vaddq_u32(s, vextq_u32::<3>(z, s));
            let off = vaddq_u32(s, vextq_u32::<2>(z, s));
            let w = vdupq_n_u64(load64(ms.add(at >> 3)));
            let n = vsubq_s32(vdupq_n_s32(-((at & 7) as i32)), vreinterpretq_s32_u32(off));
            at += vaddvq_u32(m) as usize;
            let lo = vshlq_u64(w, vmovl_s32(vget_low_s32(n)));
            let hi = vshlq_u64(w, vmovl_high_s32(n));
            let field = vuzp1q_u32(vreinterpretq_u32_u64(lo), vreinterpretq_u32_u64(hi));
            let m = vreinterpretq_s32_u32(m);
            let field = vbicq_u32(field, vshlq_u32(vdupq_n_u32(!0), m));
            let e1 = vandq_u32(
                vtstq_u32(ev, lanes([1 << 8, 1 << 9, 1 << 10, 1 << 11])),
                one,
            );
            let v = vorrq_u32(field, vshlq_u32(e1, m));
            let s = vandq_u32(sig, one);
            v1[i] = vorrq_u32(v, s);
            let value = vaddq_u32(v1[i], vaddq_u32(s, s));
            word[i] = vorrq_u32(
                vshlq_u32(value, vdupq_n_s32(p0 as i32)),
                vshlq_n_u32::<15>(v),
            );
        }
        (
            vcombine_u16(vmovn_u32(word[0]), vmovn_u32(word[1])),
            vcombine_u16(vmovn_u32(v1[0]), vmovn_u32(v1[1])),
        )
    }
}
