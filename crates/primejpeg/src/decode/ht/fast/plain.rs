//! The row helpers and the sample kernel of the parent module for WebAssembly and for Intel
//! processors without AVX2, whose vector units shift every lane alike: a quad's fields are
//! shifted in turn out of one 64-bit window of the stream.

use super::{Lane, ROW, Row, Scratch, load64};

#[cfg(target_arch = "wasm32")]
pub(in crate::decode::ht) fn available() -> bool {
    true
}

/// Adds `add[k]` to each of the 16 samples of row `r` whose bit is set in `m[k]`.
#[inline]
pub(super) fn bump<const N: usize>(v: &mut [u16; 16], r: usize, m: [u64; N], add: [u16; N]) {
    for (m, add) in m.into_iter().zip(add) {
        let m = m >> r & ROW;
        for (c, v) in v.iter_mut().enumerate() {
            *v = v.wrapping_add((m >> (4 * c) & 1) as u16 * add);
        }
    }
}

/// Contexts of the next row from this row's entries.
pub(super) fn contexts(row: &mut Row, q8: usize) {
    let (rec, ctx) = (&row.rec[..q8 + 1], &mut row.ctx[..q8]);
    let context = |west: u32, mid: u32, east: u32| {
        ((west >> 2 | mid) >> 14 & 0x80) | ((east << 2 | mid) >> 15 & 0x100)
    };
    // Left of the row's first quad there is no entry.
    ctx[0] = context(0, rec[0], rec[1]);
    for (c, w) in ctx[1..].iter_mut().zip(rec.windows(3)) {
        *c = context(w[0], w[1], w[2]);
    }
}

/// Clears the row's entries and prefixes and notes which quads have no context from above.
pub(super) fn row_begin(row: &mut Row, l: &Lane) {
    let q8 = l.shape.q8;
    row.rec[..q8].fill(0);
    row.up[..q8 / 2].fill(0);
    for k in 0..l.shape.qs.div_ceil(64) {
        let ctx = &row.ctx[64 * k..q8.min(64 * k + 64)];
        let none = (ctx.iter().enumerate()).fold(0, |m, (q, &c)| m | ((c == 0) as u64) << q);
        row.bare[k] = super::bare(l, k, none);
    }
}

/// MagSgn of one quad row from the walk's row: two rows of 16-bit words, the sign in bit
/// 15 and below it twice the magnitude with the half step above plane `p0`.
///
/// Every quad's bit count is known from its entry and the row above, so a quad takes its
/// fields from its own window of the stream.
///
/// # Safety
/// `ms` must be the lane's unstuffed MagSgn stream, readable `8 * q8 + 8` bytes past its
/// end; `top` and `bottom` must have `2 * q8` words.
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
    let (above, below) = (&above[..q8 + 2], &mut below[1..q8 + 1]);
    let (top, bottom) = (&mut top[..2 * q8], &mut bottom[..2 * q8]);
    let (mut most, mut at) = (0, l.ms_at);
    for q in 0..q8 {
        let e = row.rec[q];
        let rho = e >> 20 & 15;
        if rho == 0 {
            (top[2 * q], top[2 * q + 1]) = (0, 0);
            (bottom[2 * q], bottom[2 * q + 1]) = (0, 0);
            below[q] = 0;
            continue;
        }
        // The residual: both quads of a pair read the pair's window, each by its own half
        // of the prefix entry.
        let entry = (row.up[q / 2] >> (32 * (q & 1))) as u32;
        let window = row.raw[q / 2] as u32;
        let suffix = window.checked_shr(entry >> 8 & 0xFF).unwrap_or(0) & (entry >> 16 & 0xFF);
        let u = (entry >> 24) + suffix;
        // The exponent bound: the longest of the four samples above the quad.
        let over = (above[q] >> 16 | above[q + 1] | above[q + 1] >> 16 | above[q + 2]) & 0xFFFF;
        let kappa = match e & 0x8000 {
            0 => 0,
            _ => 30u32.saturating_sub(over.leading_zeros()),
        };
        let planes = u + kappa;
        most = most.max(planes);
        let bound = (planes + 1).min(15);
        let (e1, ek) = (e >> 24 & 15, e >> 28);
        // SAFETY: by the caller, the stream is readable eight bytes from the quad's first.
        let mut w = unsafe { load64(ms.add(at >> 3)) } >> (at & 7);
        let (mut word, mut ones) = ([0u16; 4], [0u32; 4]);
        for i in 0..4 {
            let s = rho >> i & 1;
            let m = (bound - (ek >> i & 1)) * s;
            let v = w as u32 & ((1 << m) - 1) | (e1 >> i & 1) << m;
            w >>= m;
            at += m as usize;
            ones[i] = (v | s) & 0xFFFF;
            word[i] = (((v | s) + 2 * s) << p0 | v << 15) as u16;
        }
        // Samples 0 and 2 are a quad's top row, 1 and 3 its bottom row.
        (top[2 * q], top[2 * q + 1]) = (word[0], word[2]);
        (bottom[2 * q], bottom[2 * q + 1]) = (word[1], word[3]);
        below[q] = ones[1] | ones[3] << 16;
    }
    l.fits &= most <= 13 - p0;
    l.ms_at = at.min(l.ms_end);
}
