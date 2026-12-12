//! Classic code-block coding (T.800 Annex D): the three passes over each bit-plane through the scan
//! the decoder shares, every termination and bypass mode, and the distortion each pass takes off
//! for rate control.

use super::block::Src;
#[cfg(not(target_arch = "aarch64"))]
use super::census::{transpose_bytes, transpose8};
use super::mq::{MqEncoder, Position, REPEAT, RawEncoder, Reg};
use crate::codestream::BlockStyle;
use crate::decode::geom::Orientation;
use crate::decode::mq::{CX_RUN, CX_UNIFORM, Ctx, fresh_contexts};
use crate::decode::t1::{Coder, Flags};
use crate::decode::t2::segment_index_from;

#[derive(Debug, Clone, Copy)]
pub(crate) struct PassPoint {
    pub rate: u32,
    pub dist: f64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CodedBlock {
    pub planes: u32,
    pub data: Vec<u8>,
    pub passes: Vec<PassPoint>,
}

impl CodedBlock {
    /// The block's bytes, wherever they are kept.
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn truncated(&self) -> bool {
        self.planes > 0 && self.passes.len() < 3 * self.planes as usize - 2
    }
}

/// A code-block to code. Under bypass, passes from `first` on are raw. With `stop`, passes
/// carry distortions and coding ends once the last three passes together fall below that
/// slope and the expected gain of the next bit-plane does too. At most `limit` passes are coded.
#[derive(Clone, Copy)]
pub(crate) struct Input<'a> {
    pub width: usize,
    pub height: usize,
    pub src: Src<'a>,
    pub orientation: Orientation,
    pub style: BlockStyle,
    pub first: u32,
    pub stop: Option<f64>,
    pub limit: u32,
}

trait Sink {
    fn put(&mut self, k: u8, d: u32);
    fn sign(&mut self, lut: u8, neg: u32);
}

impl Sink for Vec<u8> {
    #[inline(always)]
    fn put(&mut self, k: u8, d: u32) {
        self.push(k & 31 | (d as u8) << 7);
    }

    #[inline(always)]
    fn sign(&mut self, lut: u8, neg: u32) {
        self.push(lut & 31 | ((neg ^ (lut >> 7) as u32) as u8) << 7);
    }
}

impl Sink for RawEncoder {
    #[inline(always)]
    fn put(&mut self, _: u8, d: u32) {
        RawEncoder::put(self, d);
    }

    #[inline(always)]
    fn sign(&mut self, _: u8, neg: u32) {
        RawEncoder::put(self, neg);
    }
}

struct Enc<'a, S, M = u32> {
    sink: &'a mut S,
    mag: &'a [M],
    neg: &'a [u8],
    frac: &'a [u8],
    rated: bool,
    reversible: bool,
    dist: f64,
    recon: bool,
}

const GROWTH: f64 = 8.0;
const LANES: usize = 4;
const FRAC: u32 = 4;
const UNIT: i32 = 14;

/// Expected gains of a significance and a refinement decision by four bits under the plane, for
/// samples given as the points a decoder reconstructed: their bits under its last plane are no
/// information.
const fn gains() -> [[i32; 2 << FRAC]; 2] {
    let mut t = [[0; 2 << FRAC]; 2];
    let unit = (1 << UNIT) as f64;
    let mut i = 0;
    while i < 2 << FRAC {
        let y = (i as f64 + 0.5) / (1 << FRAC) as f64;
        let r = if y >= 1.0 { y - 1.5 } else { y - 0.5 };
        t[0][i] = ((y * y - (y - 1.5) * (y - 1.5)) * unit) as i32;
        t[1][i] = (((y - 1.0) * (y - 1.0) - r * r) * unit) as i32;
        i += 1;
    }
    t
}

static GAIN: [[i32; 2 << FRAC]; 2] = gains();

/// [`GAIN`] of bit `p` of a magnitude `e` with eight fraction bits, in squared steps.
fn table(t: usize, e: u64, p: u32) -> f64 {
    GAIN[t][(e >> (p + 8 - FRAC)) as usize & ((2 << FRAC) - 1)] as f64
        * 2f64.powi(2 * p as i32 - UNIT)
}

const fn bit(m: usize, k: usize) -> u32 {
    (m >> k) as u32 & 1
}

const fn zc(o: usize, h: u32, v: u32, d: u32) -> u8 {
    let (h, v) = if o == 1 { (v, h) } else { (h, v) };
    if o == 3 {
        let hv = if h + v > 2 { 2 } else { (h + v) as u8 };
        return match d {
            0 => hv,
            1 => 3 + hv,
            2 if hv == 0 => 6,
            2 => 7,
            _ => 8,
        };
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

const fn zc_tables() -> [[u8; 256]; 4] {
    let mut t = [[0; 256]; 4];
    let mut o = 0;
    while o < 4 {
        let mut i = 0;
        while i < 256 {
            let d = bit(i, 0) + bit(i, 2) + bit(i, 5) + bit(i, 7);
            t[o][i] = zc(o, bit(i, 3) + bit(i, 4), bit(i, 1) + bit(i, 6), d);
            i += 1;
        }
        o += 1;
    }
    t
}

const fn polarity(i: usize, k: usize) -> i32 {
    if bit(i, k) == 0 {
        0
    } else if bit(i, k + 1) == 0 {
        1
    } else {
        -1
    }
}

const fn sc_table() -> [u8; 256] {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let h = polarity(i, 0) + polarity(i, 2);
        let v = polarity(i, 4) + polarity(i, 6);
        t[i] = match (h.signum(), v.signum()) {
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
        i += 1;
    }
    t
}

/// Zero coding contexts by orientation, indexed by the significance of the neighbours NW, N,
/// NE, W, E, SW, S, SE in bits 0 to 7.
static ZC8: [[u8; 256]; 4] = zc_tables();
/// Sign coding context and flip in bit 7, indexed by significance and sign of W, E, N, S in
/// bit pairs.
static SC8: [u8; 256] = sc_table();

#[cfg(target_arch = "x86_64")]
const fn zc45() -> [[u8; 64]; 4] {
    let mut t = [[0; 64]; 4];
    let mut o = 0;
    while o < 4 {
        let mut i = 0;
        while i < 45 {
            t[o][i] = zc(o, i as u32 / 15, i as u32 / 5 % 3, i as u32 % 5);
            i += 1;
        }
        o += 1;
    }
    t
}

/// [`zc`] by the counts in bits: diagonals in bits 0 to 2, vertical in 3 and 4, horizontal in
/// 5 and 6.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_feature = "simd128"
))]
const fn zc128() -> [[u8; 128]; 4] {
    let mut t = [[0; 128]; 4];
    let mut o = 0;
    while o < 4 {
        let mut i = 0;
        while i < 128 {
            let (h, v, d) = (i >> 5, i >> 3 & 3, i & 7);
            if h <= 2 && v <= 2 && d <= 4 {
                t[o][i] = zc(o, h as u32, v as u32, d as u32);
            }
            i += 1;
        }
        o += 1;
    }
    t
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_feature = "simd128"
))]
static ZC128: [[u8; 128]; 4] = zc128();

/// [`SC25`] by `8 a + b`, with `a` and `b` the horizontal and vertical polarities plus two.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_feature = "simd128"
))]
static SC64: [u8; 64] = {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        let (a, b) = (i >> 3, i & 7);
        if a <= 4 && b <= 4 {
            t[i] = SC25[5 * a + b];
        }
        i += 1;
    }
    t
};

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_feature = "simd128"
))]
const fn sc25() -> [u8; 64] {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 256 {
        let h = polarity(i, 0) + polarity(i, 2);
        let v = polarity(i, 4) + polarity(i, 6);
        t[(12 + 5 * h + v) as usize] = SC8[i];
        i += 1;
    }
    t
}

/// [`ZC8`] indexed by 15 h + 5 v + d.
#[cfg(target_arch = "x86_64")]
static ZC45: [[u8; 64]; 4] = zc45();
/// [`SC8`] indexed by 12 + 5 h + v, with h and v the summed polarities.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_feature = "simd128"
))]
static SC25: [u8; 64] = sc25();

/// Most decision bytes a stripe of 64 columns can give, and eight for a vector store past them.
const STRIPE: usize = 648;

fn spread(m: u64) -> u64 {
    m | m << 1 | m >> 1
}

/// Bit-plane rows of a block at most 64 samples wide; bit `x` of a word is column `x`.
#[derive(Default)]
struct Rows {
    w: usize,
    h: usize,
    wm: u64,
    causal: bool,
    o: usize,
    top: usize,
    bit: Vec<u64>,
    sig: Vec<u64>,
    neg: Vec<u64>,
    new: Vec<u64>,
    #[cfg(target_arch = "x86_64")]
    vbmi: bool,
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
    pi: Vec<u64>,
    /// Where the repeat tokens of the decision list begin, in order.
    toks: Vec<u32>,
}

/// Writes `n` run-mode decisions of zero, at most 64, at `k` of the decision list `out` as a
/// repeat token, or adds them to the token the list ends with there; returns the new end.
fn zeros(out: &mut [u8], mut k: usize, toks: &mut Vec<u32>, mut n: usize) -> usize {
    if let Some(&t) = toks.last().filter(|&&t| t as usize + 2 == k) {
        let count = &mut out[t as usize + 1];
        let more = n.min(255 - *count as usize);
        *count += more as u8;
        n -= more;
    }
    if n > 1 {
        toks.push(k as u32);
        out[k..k + 2].copy_from_slice(&[REPEAT | CX_RUN as u8, n as u8]);
        return k + 2;
    }
    if n == 1 {
        out[k] = CX_RUN as u8;
        k += 1;
    }
    k
}

/// Makes room in the decision list for a stripe from `k`, zeroed some stripes ahead so that
/// most stripes find it there.
#[inline(always)]
fn room(dec: &mut Vec<u8>, k: usize) {
    #[cold]
    #[inline(never)]
    fn grow(dec: &mut Vec<u8>, k: usize) {
        dec.resize(k + 8 * STRIPE, 0);
    }
    if dec.len() < k + STRIPE {
        grow(dec, k);
    }
}

/// Leaves the last decision of a pass a byte of its own, for the mark that ends the pass:
/// a token the list ends with gives it up.
fn stand_alone(dec: &mut Vec<u8>, toks: &mut Vec<u32>) {
    let Some(&t) = toks.last().filter(|&&t| t as usize + 2 == dec.len()) else {
        return;
    };
    let t = t as usize;
    let one = dec[t] & !REPEAT;
    match dec[t + 1] {
        2 => {
            dec[t..].fill(one);
            toks.pop();
        }
        _ => {
            dec[t + 1] -= 1;
            dec.push(one);
        }
    }
}

/// Context bytes of one stripe, by row and column.
/// Context bytes of one stripe, column by column: index `4 x + r`.
struct Bytes {
    z: [u8; 256],
    g: [u8; 256],
}

impl Bytes {
    const NEW: Bytes = Bytes {
        z: [0; 256],
        g: [0; 256],
    };
}

/// Neighbour masks of row `r` of a stripe: significance of NW, N, NE, W, E, SW, S, SE, and
/// significance and sign of W, E, N, S in pairs.
fn around(r: usize, early: &[u64; 6], late: &[u64; 6], neg: &[u64; 6]) -> ([u64; 8], [u64; 8]) {
    let (ae, me, ml, bl) = (early[r], early[r + 1], late[r + 1], late[r + 2]);
    let nb = [
        ae << 1,
        ae,
        late[r] >> 1,
        me << 1,
        ml >> 1,
        early[r + 2] << 1,
        bl,
        bl >> 1,
    ];
    let ns = neg[r + 1];
    let sv = [
        me << 1,
        ns << 1,
        ml >> 1,
        ns >> 1,
        ae,
        neg[r],
        bl,
        neg[r + 2],
    ];
    (nb, sv)
}

/// Spreads bit `i` of a byte to bit `4 i`.
static SPREAD: [u32; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut k = 0;
        while k < 8 {
            t[i] |= ((i as u32 >> k) & 1) << (4 * k);
            k += 1;
        }
        i += 1;
    }
    t
};

/// Spreads bit `i` of a byte to byte `i`.
static BYTES: [u64; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut k = 0;
        while k < 8 {
            t[i] |= ((i as u64 >> k) & 1) << (8 * k);
            k += 1;
        }
        i += 1;
    }
    t
};

/// Table index bytes of columns `8 c..8 c + 8`: bit `j` of byte `x` is bit `8 c + x` of `m[j]`.
fn octet(m: &[u64; 8], c: usize) -> u64 {
    let mut v = 0;
    for (j, &w) in m.iter().enumerate() {
        v |= BYTES[(w >> (8 * c)) as usize & 255] << j;
    }
    v
}

/// Bits `16 k..16 k + 16` of the rows of `m`, column by column: bit `4 x + r`.
fn weave(m: &[u64; 4], k: usize) -> u64 {
    let mut v = 0;
    for (r, &w) in m.iter().enumerate() {
        let c = (w >> (16 * k)) as usize;
        v |= ((SPREAD[c & 255] as u64) | (SPREAD[(c >> 8) & 255] as u64) << 32) << r;
    }
    v
}

impl Rows {
    #[allow(clippy::too_many_arguments)]
    fn reset(
        &mut self,
        w: usize,
        h: usize,
        o: Orientation,
        causal: bool,
        mag: &[u32],
        neg: &[u8],
        top: u32,
        lo: u32,
    ) {
        let (top, lo) = (top as usize, lo as usize);
        self.w = w;
        self.h = h;
        self.wm = if w == 64 { !0 } else { (1 << w) - 1 };
        self.causal = causal;
        self.o = o as usize;
        self.top = top;
        self.bit.resize(top * h, 0);
        self.sig.resize((top + 2) * h, 0);
        self.sig[top * h..(top + 2) * h].fill(0);
        self.neg.clear();
        self.neg.resize(h, 0);
        self.new.clear();
        self.new.resize(h, 0);
        self.pi.clear();
        self.pi.resize(h, 0);
        for y in 0..h {
            #[cfg(target_arch = "x86_64")]
            if self.vbmi {
                let row = mag[y * 64..][..64].try_into().expect("64 samples");
                let n = neg[y * 64..][..64].try_into().expect("64 samples");
                // SAFETY: `vbmi` is set only when AVX-512 BW, VBMI, VBMI2 and BMI2 were detected.
                unsafe { avx512::planes(row, n, lo, top, &mut self.bit[y..], h, &mut self.neg[y]) };
                continue;
            }
            let row = &mag[y * 64..][..64];
            for j in lo / 8..top.div_ceil(8) {
                #[cfg(target_arch = "aarch64")]
                let t = super::census::planes8(row.try_into().expect("64 samples"), j);
                #[cfg(target_arch = "x86_64")]
                let t = if self.avx2 {
                    // SAFETY: `self.avx2` was detected.
                    unsafe { super::census::planes8_avx2(row.try_into().expect("64 samples"), j) }
                } else {
                    let narrow: [u8; 64] = std::array::from_fn(|x| (row[x] >> (8 * j)) as u8);
                    let mut t: [u64; 8] = std::array::from_fn(|g| {
                        transpose8(u64::from_le_bytes(
                            narrow[8 * g..][..8].try_into().expect("8 bytes"),
                        ))
                    });
                    transpose_bytes(&mut t);
                    t
                };
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                let t = {
                    let narrow: [u8; 64] = std::array::from_fn(|x| (row[x] >> (8 * j)) as u8);
                    let mut t: [u64; 8] = std::array::from_fn(|g| {
                        transpose8(u64::from_le_bytes(
                            narrow[8 * g..][..8].try_into().expect("8 bytes"),
                        ))
                    });
                    transpose_bytes(&mut t);
                    t
                };
                for p in (8 * j).max(lo)..(8 * j + 8).min(top) {
                    self.bit[p * h + y] = t[p - 8 * j];
                }
            }
            // Sign bytes are 0 or 1, and 0 past the row's samples: eight at a time, the
            // multiply gathers byte k's bit into bit 56 + k.
            let mut n = 0;
            for (k, b) in neg[y * 64..][..64].as_chunks::<8>().0.iter().enumerate() {
                n |= (u64::from_le_bytes(*b).wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * k);
            }
            self.neg[y] = n;
        }
        for p in (lo..top).rev() {
            for y in 0..h {
                self.sig[p * h + y] = self.sig[(p + 1) * h + y] | self.bit[p * h + y];
            }
        }
    }

    /// Picks the vector unit the kernels run on.
    fn detect(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            let cap = crate::decode::simd::cap();
            self.vbmi = cap >= 2
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vbmi")
                && is_x86_feature_detected!("avx512vbmi2")
                && is_x86_feature_detected!("bmi2");
            self.avx2 = cap >= 1 && is_x86_feature_detected!("avx2");
        }
    }

    fn vector(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return self.vbmi;
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    fn row(&self, v: &[u64], y: usize) -> u64 {
        v.get(y).copied().unwrap_or(0)
    }

    /// The row below a stripe of `n` rows starting at `y0`, as the stripe sees it.
    fn below(&self, v: &[u64], y0: usize, n: usize) -> u64 {
        if n == 4 && !self.causal {
            self.row(v, y0 + 4)
        } else {
            0
        }
    }

    /// Context bytes of the coded samples of a stripe of `n` rows. Index 0 and `n + 1` of
    /// `early`, `late` and `neg` are the rows above and below; `early` is the significance of
    /// samples visited before, `late` of samples visited after.
    #[allow(clippy::too_many_arguments)]
    fn contexts(
        &self,
        b: &mut Bytes,
        n: usize,
        early: &[u64; 6],
        late: &[u64; 6],
        neg: &[u64; 6],
        code: &[u64; 4],
        d: &[u64; 4],
        sgn: &[u64; 4],
        raw: bool,
    ) {
        #[cfg(target_arch = "x86_64")]
        if self.vbmi {
            let o = self.o;
            // SAFETY: `vbmi` is set only when AVX-512 BW, VBMI, VBMI2 and BMI2 were detected.
            unsafe { avx512::contexts(b, o, n, early, late, neg, code, d, sgn, raw) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            let o = self.o;
            // SAFETY: `avx2` is set only when AVX2 was detected.
            unsafe { avx2::contexts(b, o, n, early, late, neg, code, d, sgn, raw) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is part of every aarch64 target.
            unsafe { neon::contexts(b, self.o, n, early, late, neg, code, d, sgn, raw) };
            return;
        }
        #[cfg(any(target_feature = "simd128", target_arch = "x86_64"))]
        if cfg!(target_feature = "simd128") || crate::decode::simd::narrow() {
            // SAFETY: `narrow` is true only where the processor has SSE4.1 and SSSE3.
            unsafe { narrow::contexts(b, self.o, n, early, late, neg, code, d, sgn, raw) };
            return;
        }
        #[allow(unreachable_code)]
        let tab = &ZC8[self.o];
        for r in 0..n {
            let (nb, sv) = around(r, early, late, neg);
            let ns = neg[r + 1];
            let mut m = code[r];
            while m != 0 {
                let c = m.trailing_zeros() as usize / 8;
                let (mut q, i) = ((m >> (8 * c)) & 255, octet(&nb, c));
                m &= !(255 << (8 * c));
                while q != 0 {
                    let x = 8 * c + q.trailing_zeros() as usize;
                    q &= q - 1;
                    let v = tab[(i >> (8 * (x % 8))) as usize & 255];
                    b.z[4 * x + r] = v | (((d[r] >> x) & 1) as u8) << 7;
                }
            }
            let mut m = sgn[r];
            while m != 0 {
                let c = m.trailing_zeros() as usize / 8;
                let (mut q, i) = ((m >> (8 * c)) & 255, octet(&sv, c));
                m &= !(255 << (8 * c));
                while q != 0 {
                    let x = 8 * c + q.trailing_zeros() as usize;
                    q &= q - 1;
                    let s = ((ns >> x) & 1) as u8;
                    b.g[4 * x + r] = if raw {
                        s << 7
                    } else {
                        SC8[(i >> (8 * (x % 8))) as usize & 255] ^ s << 7
                    };
                }
            }
        }
    }

    fn significance(&mut self, p: u32, raw: bool, dec: &mut Vec<u8>) {
        let (h, wm, p) = (self.h, self.wm, p as usize);
        let mut b = Bytes::NEW;
        let mut k = dec.len();
        for y0 in (0..h).step_by(4) {
            let n = (h - y0).min(4);
            let s1 = &self.sig[(p + 1) * h..][..h];
            let s0 = &self.sig[p * h..][..h];
            let up = if y0 > 0 {
                s1[y0 - 1] | self.new[y0 - 1]
            } else {
                0
            };
            let down = self.below(s1, y0, n);
            let mut s = [0; 6];
            let mut fresh = [0; 4];
            s[0] = up;
            s[n + 1] = down;
            for r in 0..n {
                s[r + 1] = s1[y0 + r];
                fresh[r] = s0[y0 + r] & !s1[y0 + r];
            }
            let mut seed = [0; 4];
            let mut any = 0;
            for r in 0..n {
                seed[r] = spread(s[r] | s[r + 1] | s[r + 2]) & !s[r + 1] & wm;
                any |= seed[r];
            }
            let (mut c, mut e) = ([0u64; 4], [0u64; 4]);
            if any != 0 {
                loop {
                    let mut moved = false;
                    for r in 0..n {
                        let mut g = seed[r];
                        if r > 0 {
                            g |= e[r - 1] | e[r - 1] << 1;
                        }
                        if r + 1 < n {
                            g |= e[r + 1] << 1;
                        }
                        let f = fresh[r];
                        let cr = (g | (f.wrapping_add(g & f) ^ f)) & !s[r + 1] & wm;
                        if cr != c[r] {
                            c[r] = cr;
                            e[r] = cr & f;
                            moved = true;
                        }
                    }
                    if !moved {
                        break;
                    }
                }
            }
            self.pi[y0..y0 + n].copy_from_slice(&c[..n]);
            self.new[y0..y0 + n].copy_from_slice(&e[..n]);
            if any == 0 {
                continue;
            }
            let mut early = s;
            for r in 0..n {
                early[r + 1] |= e[r];
            }
            let neg = self.negs(y0, n);
            self.contexts(&mut b, n, &early, &s, &neg, &c, &fresh, &e, raw);
            room(dec, k);
            k = emit(dec, k, self.w, &c, &e, 0, &b, self.vector(), None);
        }
        dec.truncate(k);
    }

    fn negs(&self, y0: usize, n: usize) -> [u64; 6] {
        let mut v = [0; 6];
        v[0] = if y0 > 0 { self.neg[y0 - 1] } else { 0 };
        v[n + 1] = self.below(&self.neg, y0, n);
        v[1..=n].copy_from_slice(&self.neg[y0..y0 + n]);
        v
    }

    fn refinement(&mut self, p: u32, dec: &mut Vec<u8>) {
        let (h, p) = (self.h, p as usize);
        let mut b = Bytes::NEW;
        let s2 = &self.sig[(p + 2) * h..][..h];
        let s1 = &self.sig[(p + 1) * h..][..h];
        let bits = &self.bit[p * h..][..h];
        let after = |y: usize| s1[y] | self.new[y];
        let mut k = dec.len();
        for y0 in (0..h).step_by(4) {
            let n = (h - y0).min(4);
            let mut code = [0; 4];
            let mut any = 0;
            for r in 0..n {
                code[r] = s1[y0 + r];
                any |= code[r];
            }
            if any == 0 {
                continue;
            }
            let mut s = [0; 6];
            s[0] = if y0 > 0 { after(y0 - 1) } else { 0 };
            if n == 4 && !self.causal && y0 + 4 < h {
                s[5] = after(y0 + 4);
            }
            for r in 0..n {
                s[r + 1] = after(y0 + r);
            }
            for r in 0..n {
                let m = s[r + 1];
                let nb = spread(s[r]) | m << 1 | m >> 1 | spread(s[r + 2]);
                let (two, d) = (s2[y0 + r], bits[y0 + r]);
                let mut c = code[r];
                while c != 0 {
                    let x = c.trailing_zeros();
                    c &= c - 1;
                    let k = if (two >> x) & 1 != 0 {
                        2
                    } else {
                        (nb >> x) & 1
                    };
                    b.z[4 * x as usize + r] = (14 + k as u8) | (((d >> x) & 1) as u8) << 7;
                }
            }
            room(dec, k);
            k = emit(dec, k, self.w, &code, &[0; 4], 0, &b, self.vector(), None);
        }
        dec.truncate(k);
    }

    fn cleanup(&mut self, p: u32, dec: &mut Vec<u8>) {
        let (h, wm, p) = (self.h, self.wm, p as usize);
        let mut b = Bytes::NEW;
        let mut k = dec.len();
        for y0 in (0..h).step_by(4) {
            let n = (h - y0).min(4);
            let s1 = &self.sig[(p + 1) * h..][..h];
            let s0 = &self.sig[p * h..][..h];
            let after = |y: usize| s1[y] | self.new[y];
            let mut early = [0; 6];
            let mut late = [0; 6];
            early[0] = if y0 > 0 { s0[y0 - 1] } else { 0 };
            late[0] = early[0];
            if n == 4 && !self.causal && y0 + 4 < h {
                late[5] = after(y0 + 4);
                early[5] = late[5];
            }
            let (mut code, mut fresh, mut e) = ([0; 4], [0; 4], [0; 4]);
            let mut pi = 0;
            for r in 0..n {
                let y = y0 + r;
                early[r + 1] = s0[y];
                late[r + 1] = after(y);
                code[r] = !late[r + 1] & !self.pi[y] & wm;
                fresh[r] = s0[y] & !s1[y];
                e[r] = code[r] & fresh[r];
                pi |= self.pi[y];
            }
            let run = if n == 4 {
                let (a, z) = (early[0] | early[5], late[1] | late[2] | late[3] | late[4]);
                let left = a | early[1] | early[2] | early[3] | early[4];
                !(left << 1 | a | z | pi | (a | z) >> 1) & wm
            } else {
                0
            };
            // A stripe with nothing significant in or around it and nothing turning so is a
            // run of four zeros in every column: one decision each, and no contexts to form.
            if run == wm && e == [0; 4] {
                room(dec, k);
                k = zeros(dec, k, &mut self.toks, self.w);
                continue;
            }
            room(dec, k);
            let neg = self.negs(y0, n);
            self.contexts(&mut b, n, &early, &late, &neg, &code, &fresh, &e, false);
            let (w, vector) = (self.w, self.vector());
            k = emit(dec, k, w, &code, &e, run, &b, vector, Some(&mut self.toks));
        }
        dec.truncate(k);
    }

    /// Distortion reduction of the pass just coded, from integer squared-error sums: of the
    /// magnitudes when `reversible`, of the magnitudes and their eight fraction bits otherwise,
    /// so that the passes of a block add up to its whole reduction at any depth; by [`GAIN`]
    /// for samples that are reconstruction points (`recon`).
    fn dist(
        &self,
        kind: u32,
        p: u32,
        mag: &[u32],
        frac: &[u8],
        (reversible, recon): (bool, bool),
    ) -> f64 {
        let (h, pu) = (self.h, p as usize);
        let s1 = &self.sig[(pu + 1) * h..][..h];
        let s0 = &self.sig[pu * h..][..h];
        let set = |y: usize| match kind {
            0 => self.new[y],
            1 => s1[y],
            _ => s0[y] & !s1[y] & !self.new[y],
        };
        let p0 = p;
        let (n_frac, p) = if reversible { (0, p) } else { (8, p + 8) };
        let (mut n, mut sum) = ([0u64; 2], [0u64; 2]);
        let mut guess = 0.0;
        let low = (1u64 << p) - 1;
        for y in 0..h {
            let mut m = set(y);
            while m != 0 {
                let x = m.trailing_zeros() as usize;
                m &= m - 1;
                let i = y * 64 + x;
                let o = (mag[i] as u64) << n_frac | if reversible { 0 } else { frac[i] as u64 };
                if recon {
                    guess += table((kind == 1) as usize, o, p0);
                    continue;
                }
                let b = if kind == 1 { (o >> p & 1) as usize } else { 0 };
                n[b] += 1;
                sum[b] += if kind == 1 { o & low } else { o };
            }
        }
        if recon {
            return guess;
        }
        let half = (1i128 << p) >> 1;
        let (n, sum) = (n.map(|v| v as i128), sum.map(|v| v as i128));
        let d = if kind == 1 {
            let full = 1i128 << p;
            n[1] * -half * half
                + 2 * half * sum[1]
                + n[0] * (full * full - half * half)
                + sum[0] * (2 * half - 2 * full)
        } else {
            let r = (1i128 << p) + half;
            2 * r * sum[0] - n[0] * r * r
        };
        d as f64 / (1u64 << (2 * n_frac)) as f64
    }
}

/// Writes the decision bytes of a stripe of `w` columns in scan order from `k` and returns the
/// end. `code` marks the samples with a zero coding or refinement decision, `sgn` those followed
/// by a sign, `run` the columns coded in run mode. With `toks`, sixteen columns that are all
/// runs of four zeros go in as a repeat token.
#[allow(clippy::too_many_arguments)]
fn emit(
    out: &mut [u8],
    mut k: usize,
    w: usize,
    code: &[u64; 4],
    sgn: &[u64; 4],
    run: u64,
    b: &Bytes,
    vector: bool,
    mut toks: Option<&mut Vec<u32>>,
) -> usize {
    let lone = code.map(|c| c & !run);
    let (all, alone, signs) = (
        code[0] | code[1] | code[2] | code[3],
        lone[0] | lone[1] | lone[2] | lone[3],
        sgn[0] | sgn[1] | sgn[2] | sgn[3],
    );
    for q in 0..w.div_ceil(16) {
        let part = |m: u64| m >> (16 * q) & 0xFFFF;
        // Run columns are coded columns, so sixteen columns with nothing coded give nothing.
        if part(all) == 0 {
            continue;
        }
        if let Some(toks) = toks.as_deref_mut() {
            let cols = (w - 16 * q).min(16);
            if part(alone) == 0 && part(signs) == 0 && part(run).count_ones() as usize == cols {
                k = zeros(out, k, toks, cols);
                continue;
            }
        }
        let s = weave(sgn, q);
        let at = weave(&[run, 0, 0, 0], q);
        let lone = weave(&lone, q);
        let (z, g) = (&b.z[64 * q..][..64], &b.g[64 * q..][..64]);
        #[cfg(target_arch = "x86_64")]
        if vector {
            // SAFETY: `vector` is `vbmi`, set only when AVX-512 BW, VBMI, VBMI2 and BMI2 were detected.
            if let Some(n) = unsafe { avx512::group(&mut out[k..k + 128], z, g, lone, s, at) } {
                k += n;
                continue;
            }
        }
        let _ = vector;
        #[cfg(target_arch = "aarch64")]
        if (lone | at).count_ones() >= 4 {
            // SAFETY: NEON is part of every aarch64 target.
            k += unsafe { neon::group(&mut out[k..k + 168], z, g, lone, s, at) };
            continue;
        }
        #[cfg(any(target_feature = "simd128", target_arch = "x86_64"))]
        if (lone | at).count_ones() >= 4
            && (cfg!(target_feature = "simd128") || crate::decode::simd::narrow())
        {
            // SAFETY: `narrow` is true only where the processor has SSE4.1 and SSSE3.
            k += unsafe { narrow::group(&mut out[k..k + 168], z, g, lone, s, at) };
            continue;
        }
        k = group(out, k, z, g, lone, s, at);
    }
    k
}

/// Decision bytes of 16 columns, positions `4 x + r`: `lone` marks zero coding or refinement
/// decisions, `s` signs, `at` row 0 of run mode columns.
fn group(out: &mut [u8], mut k: usize, z: &[u8], g: &[u8], lone: u64, s: u64, at: u64) -> usize {
    let mut m = lone | at;
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        if (at >> i) & 1 != 0 {
            let hit = (s >> i) & 15;
            out[k] = CX_RUN as u8 | ((hit != 0) as u8) << 7;
            if hit == 0 {
                k += 1;
                continue;
            }
            let r = hit.trailing_zeros() as usize;
            out[k + 1] = CX_UNIFORM as u8 | ((r >> 1) as u8) << 7;
            out[k + 2] = CX_UNIFORM as u8 | ((r & 1) as u8) << 7;
            out[k + 3] = g[i + r];
            k += 4;
            m |= (14 << r & 15) << i;
            continue;
        }
        out[k] = z[i];
        out[k + 1] = g[i];
        k += 1 + ((s >> i) & 1) as usize;
    }
    k
}

impl<S, M: Copy + Into<u64>> Enc<'_, S, M> {
    #[inline(always)]
    fn err(&self, i: usize, low: u32) -> f64 {
        let m: u64 = self.mag[i].into();
        let r = ((m >> low) << low) + (1 << low >> 1);
        let d = m as f64 - r as f64;
        d * d
    }

    /// Squared-error reduction, in squared steps, of telling bit `plane` of sample `i` that is
    /// `fresh` there or refined, from its magnitude and eight fraction bits.
    #[inline(always)]
    fn gain(&self, fresh: bool, i: usize, plane: u32) -> f64 {
        if self.recon {
            return table(
                !fresh as usize,
                self.mag[i].into() << 8 | self.frac[i] as u64,
                plane,
            );
        }
        let x = (self.mag[i].into() as i128) << 8 | self.frac[i] as i128;
        let (p, full) = (plane + 8, 1i128 << (plane + 8));
        let half = full >> 1;
        let d = match (fresh, x >> p & 1 == 1) {
            (true, _) => (full + half) * (2 * x - full - half),
            (false, true) => half * (2 * (x & (full - 1)) - half),
            (false, false) => (full - half) * (full + half - 2 * (x & (full - 1))),
        };
        d as f64 / 65536.0
    }
}

impl<S: Sink, M: Copy + Into<u64>> Coder for Enc<'_, S, M> {
    #[inline(always)]
    fn bit(&mut self, cx: u8, i: usize, plane: u32) -> u32 {
        let d = (self.mag[i].into() >> plane) as u32 & 1;
        self.sink.put(cx, d);
        d
    }

    #[inline(always)]
    fn sign(&mut self, lut: u8, i: usize) -> u32 {
        let neg = self.neg[i] as u32;
        self.sink.sign(lut, neg);
        neg
    }

    #[inline(always)]
    fn run(&mut self, i: usize, plane: u32) -> Option<u32> {
        let hit = self.mag[i..i + 4]
            .iter()
            .position(|&m| (m.into() >> plane) & 1 == 1);
        self.sink.put(CX_RUN as u8, hit.is_some() as u32);
        let r = hit? as u32;
        self.sink.put(CX_UNIFORM as u8, r >> 1);
        self.sink.put(CX_UNIFORM as u8, r & 1);
        Some(r)
    }

    #[inline(always)]
    fn found(&mut self, i: usize, plane: u32) {
        if !self.rated {
            return;
        }
        if self.reversible {
            let o = self.mag[i].into() as f64;
            self.dist += o * o - self.err(i, plane);
        } else {
            self.dist += self.gain(true, i, plane);
        }
    }

    #[inline(always)]
    fn refined(&mut self, i: usize, plane: u32, _: u32) {
        if !self.rated {
            return;
        }
        if self.reversible {
            self.dist += self.err(i, plane + 1) - self.err(i, plane);
        } else {
            self.dist += self.gain(false, i, plane);
        }
    }
}

struct PassRec {
    count: usize,
    before: u32,
    raw_len: usize,
    dist: f64,
}

/// Coder state of one block. Each MQ pass is first scanned into `dec`, one byte per decision
/// (context in bits 0..5, decision in bit 7), then arithmetic coded alongside other blocks.
#[derive(Default)]
struct Block {
    flags: Flags,
    rows: Rows,
    wide: bool,
    whole: bool,
    ends: Vec<u32>,
    mag: Vec<u32>,
    /// Magnitudes beyond 32 bits, in place of `mag` while `deep`; such blocks take the
    /// flags route.
    long: Vec<u64>,
    deep: bool,
    neg: Vec<u8>,
    frac: Vec<u8>,
    ctx: Ctx,
    mq: MqEncoder,
    raw: RawEncoder,
    dec: Vec<u8>,
    at: usize,
    /// Tokens of `rows.toks` behind `at`.
    tok: usize,
    /// Decision indices at the end of each non-empty pass when `whole`, in order.
    end_marks: Vec<u32>,
    end_i: usize,
    seg: Vec<PassRec>,
    count: usize,
    before: u32,
    mode: u8,
    first: u32,
    stop: f64,
    rated: bool,
    reversible: bool,
    /// Samples are the points a decoder reconstructed.
    recon: bool,
    pass_no: u32,
    total: u32,
    kind: u32,
    plane: u32,
    raw_seg: bool,
    pass_dist: f64,
    dist: f64,
    sum: f64,
    marks: [(f64, f64); 3],
    out: CodedBlock,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<Block>> = std::cell::RefCell::default();
}

/// Codes one block; see [`Input`] for the parameters.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_block(
    width: usize,
    height: usize,
    src: Src,
    orientation: Orientation,
    style: BlockStyle,
    first: u32,
    stop: Option<f64>,
    limit: u32,
) -> CodedBlock {
    let input = Input {
        width,
        height,
        src,
        orientation,
        style,
        first,
        stop,
        limit,
    };
    encode_blocks(&[input]).pop().expect("one block")
}

/// Codes blocks; blocks coded to their last pass have the arithmetic coding of up to four
/// interleaved, blocks that may stop early are coded one at a time. The output of each block
/// does not depend on the batch.
pub(crate) fn encode_blocks(inputs: &[Input]) -> Vec<CodedBlock> {
    SCRATCH.with(|s| {
        let mut lanes = s.borrow_mut();
        if lanes.len() < LANES {
            lanes.resize_with(LANES, Block::default);
        }
        run(&mut lanes[..LANES], inputs)
    })
}

fn run(lanes: &mut [Block], inputs: &[Input]) -> Vec<CodedBlock> {
    let mut out = vec![CodedBlock::default(); inputs.len()];
    let mut queue = inputs.iter().zip(&mut out);
    let mut take = |b: &mut Block| {
        for (input, dst) in queue.by_ref() {
            if b.start(input) && b.begin() {
                return Some(dst);
            }
            *dst = std::mem::take(&mut b.out);
        }
        None
    };
    let mut live = Vec::with_capacity(LANES);
    for (k, b) in lanes.iter_mut().enumerate() {
        match take(b) {
            Some(dst) => live.push((k, dst)),
            None => break,
        }
    }
    while !live.is_empty() {
        let lane = |i: usize| live[i].0;
        let i = match live.len() {
            1 => burst(lanes.get_disjoint_mut([lane(0)])),
            2 => burst(lanes.get_disjoint_mut([lane(0), lane(1)])),
            3 => burst(lanes.get_disjoint_mut([lane(0), lane(1), lane(2)])),
            _ => burst(lanes.get_disjoint_mut([lane(0), lane(1), lane(2), lane(3)])),
        };
        let b = &mut lanes[live[i].0];
        if b.whole {
            b.seal();
        } else {
            b.last();
            if !b.finish() && b.scan() {
                continue;
            }
        }
        *live[i].1 = std::mem::take(&mut b.out);
        match take(b) {
            Some(dst) => live[i].1 = dst,
            None => {
                live.remove(i);
            }
        }
    }
    out
}

/// Codes one decision of each lane in turn until a lane is down to the last decision of its
/// pass; returns that lane.
#[inline(never)]
fn burst<const N: usize>(lanes: Result<[&mut Block; N], std::slice::GetDisjointMutError>) -> usize {
    let mut lanes = lanes.expect("distinct lanes");
    if N == 1 {
        let b = &mut *lanes[0];
        let end = b.dec.len() - usize::from(!b.whole);
        while b.at < end {
            let mark = b.end_marks.get(b.end_i).copied().unwrap_or(u32::MAX) as usize;
            let stop = mark.min(end);
            if stop > b.at {
                b.mq.r.run(&mut b.mq.out, &mut b.ctx, &b.dec[b.at..stop]);
                b.at = stop;
            }
            if b.at == mark {
                b.ends.push(b.mq.r.shifts());
                b.end_i += 1;
                let s = b.dec[b.at];
                b.mq.r.encode(
                    &mut b.mq.out,
                    &mut b.ctx[(s & 31) as usize],
                    (s >> 7) as u32,
                    true,
                );
                b.at += 1;
            }
        }
        b.tok = b.rows.toks.len();
        return 0;
    }
    loop {
        // Each lane runs as far as its next token, pass end mark, or the end of its pass.
        let end = lanes
            .each_ref()
            .map(|b| b.dec.len() - usize::from(!b.whole));
        let tok = lanes
            .each_ref()
            .map(|b| b.rows.toks.get(b.tok).copied().unwrap_or(u32::MAX) as usize);
        let mark = lanes
            .each_ref()
            .map(|b| b.end_marks.get(b.end_i).copied().unwrap_or(u32::MAX) as usize);
        let stop: [usize; N] = std::array::from_fn(|l| tok[l].min(mark[l]).min(end[l]));
        let left: [usize; N] = std::array::from_fn(|l| stop[l] - lanes[l].at);
        let n = *left.iter().min().expect("lanes");
        let mut r = lanes.each_ref().map(|b| b.mq.r);
        let mut v = lanes.each_mut().map(|b| {
            let b = &mut **b;
            (&b.dec[b.at..][..n], &mut b.ctx, &mut b.mq.out)
        });
        #[inline(always)]
        fn step(r: &mut Reg, s: u8, cx: &mut Ctx, out: &mut Vec<u8>) {
            r.encode(out, &mut cx[(s & 31) as usize], (s >> 7) as u32, false);
        }
        if let [a, b, c, d] = &mut v[..] {
            let [mut ra, mut rb, mut rc, mut rd] = [r[0], r[1], r[2], r[3]];
            for i in 0..n {
                step(&mut ra, a.0[i], a.1, a.2);
                step(&mut rb, b.0[i], b.1, b.2);
                step(&mut rc, c.0[i], c.1, c.2);
                step(&mut rd, d.0[i], d.1, d.2);
            }
            r[..4].copy_from_slice(&[ra, rb, rc, rd]);
        } else {
            for i in 0..n {
                for (r, (dec, cx, out)) in r.iter_mut().zip(v.iter_mut()) {
                    step(r, dec[i], cx, out);
                }
            }
        }
        let mut done = None;
        for (l, (b, r)) in lanes.iter_mut().zip(r).enumerate() {
            let b = &mut **b;
            b.mq.r = r;
            b.at += n;
            if b.at == end[l] {
                done = done.or(Some(l));
            } else if b.at == tok[l] {
                let s = b.dec[b.at];
                let cx = &mut b.ctx[(s & 31) as usize];
                let count = b.dec[b.at + 1] as u32;
                b.mq.r.repeat(&mut b.mq.out, cx, (s >> 7) as u32, count);
                b.at += 2;
                b.tok += 1;
            } else if b.at == mark[l] {
                b.ends.push(b.mq.r.shifts());
                b.end_i += 1;
                let s = b.dec[b.at];
                b.mq.r.encode(
                    &mut b.mq.out,
                    &mut b.ctx[(s & 31) as usize],
                    (s >> 7) as u32,
                    false,
                );
                b.at += 1;
                if b.at == end[l] {
                    done = done.or(Some(l));
                }
            }
        }
        if let Some(l) = done {
            return l;
        }
    }
}

impl Block {
    fn style(&self) -> BlockStyle {
        BlockStyle(self.mode)
    }

    fn start(&mut self, input: &Input) -> bool {
        let (width, height) = (input.width, input.height);
        self.deep = matches!(input.src, Src::Long { .. });
        self.reversible = matches!(input.src, Src::Int { .. } | Src::Short { .. }) || self.deep;
        self.recon = matches!(input.src, Src::Exact { .. });
        self.rated = input.stop.is_some();
        self.stop = input.stop.unwrap_or(0.0);
        self.mode = input.style.0;
        self.first = input.first;
        self.wide = width > 64 || self.deep;
        let n = if self.wide {
            width * height.div_ceil(4) * 4
        } else {
            64 * height
        };
        // Rows of 64 are written whole; narrower ones and the padding rows of wide blocks are
        // read as zeros past their samples.
        if self.wide || width < 64 {
            self.mag.clear();
            self.neg.clear();
            if self.rated {
                self.frac.clear();
            }
        }
        self.mag.resize(n, 0);
        self.neg.resize(n, 0);
        if self.rated {
            self.frac.resize(n, 0);
        }
        let mut max = 0u32;
        let mut top = 0u64;
        self.long.clear();
        if self.deep {
            self.long.resize(n, 0);
        }
        if !self.wide {
            for y in 0..height {
                let at = 64 * y..64 * y + width;
                let (mag, neg) = (&mut self.mag[at.clone()], &mut self.neg[at.clone()]);
                // Fractions serve distortions only.
                let frac = self.rated.then(|| &mut self.frac[at]);
                max |= match input.src {
                    Src::Int { values, stride } => ints(&values[y * stride..][..width], mag, neg),
                    Src::Short { values, stride } => {
                        shorts(&values[y * stride..][..width], mag, neg)
                    }
                    Src::Float {
                        values,
                        stride,
                        inv,
                    } => floats(&values[y * stride..][..width], inv, mag, neg, frac),
                    Src::Quant { values, stride } => {
                        quants(&values[y * stride..][..width], mag, neg, frac)
                    }
                    Src::Long { .. } => unreachable!("deep blocks take the flags route"),
                    Src::Exact {
                        values,
                        exact,
                        stride,
                    } => {
                        let row = &values[y * stride..][..width];
                        let m = ints(row, mag, neg);
                        for ((f, &a), &m) in frac
                            .into_iter()
                            .flatten()
                            .zip(&exact[y * stride..])
                            .zip(&*mag)
                        {
                            *f = fraction(a, m);
                        }
                        m
                    }
                };
            }
        } else {
            for y in 0..height {
                let base = (y / 4) * width * 4 + y % 4;
                let span = 4 * width - 3;
                let mag = &mut self.mag[base..][..span];
                let neg = &mut self.neg[base..][..span];
                let mut frac = self.rated.then(|| &mut self.frac[base..][..span]);
                match input.src {
                    Src::Int { values, stride } => {
                        for (x, &v) in values[y * stride..][..width].iter().enumerate() {
                            mag[4 * x] = v.unsigned_abs();
                            neg[4 * x] = (v < 0) as u8;
                            max |= mag[4 * x];
                        }
                    }
                    Src::Short { values, stride } => {
                        for (x, &v) in values[y * stride..][..width].iter().enumerate() {
                            mag[4 * x] = u32::from(v.unsigned_abs());
                            neg[4 * x] = (v < 0) as u8;
                            max |= mag[4 * x];
                        }
                    }
                    Src::Float {
                        values,
                        stride,
                        inv,
                    } => {
                        for (x, &v) in values[y * stride..][..width].iter().enumerate() {
                            let a = (v as f64).abs() * inv;
                            let m = a as u32;
                            mag[4 * x] = m;
                            neg[4 * x] = (v < 0.0) as u8;
                            if let Some(f) = frac.as_deref_mut() {
                                f[4 * x] = fraction(a, m);
                            }
                            max |= m;
                        }
                    }
                    Src::Quant { values, stride } => {
                        for (x, &v) in values[y * stride..][..width].iter().enumerate() {
                            let a = v.unsigned_abs();
                            (mag[4 * x], neg[4 * x]) = (u32::from(a >> 4), (v < 0) as u8);
                            if let Some(f) = frac.as_deref_mut() {
                                f[4 * x] = ((a & 15) << 4) as u8;
                            }
                            max |= mag[4 * x];
                        }
                    }
                    Src::Long { values, stride } => {
                        for (x, &v) in values[y * stride..][..width].iter().enumerate() {
                            self.long[base + 4 * x] = v.unsigned_abs();
                            neg[4 * x] = (v < 0) as u8;
                            top |= v.unsigned_abs();
                        }
                    }
                    Src::Exact {
                        values,
                        exact,
                        stride,
                    } => {
                        let row = values[y * stride..][..width]
                            .iter()
                            .zip(&exact[y * stride..]);
                        for (x, (&v, &a)) in row.enumerate() {
                            let m = v.unsigned_abs();
                            mag[4 * x] = m;
                            neg[4 * x] = (v < 0) as u8;
                            if let Some(f) = frac.as_deref_mut() {
                                f[4 * x] = fraction(a, m);
                            }
                            max |= m;
                        }
                    }
                }
            }
        }
        let planes = match self.deep {
            true => 64 - top.leading_zeros(),
            false => 32 - max.leading_zeros(),
        };
        self.out = CodedBlock::default();
        if planes == 0 {
            return false;
        }
        let causal = input.style.vertical_causal();
        self.total = (3 * planes - 2).min(input.limit);
        self.out.planes = planes;
        if self.total == 0 {
            return false;
        }
        if self.wide {
            self.flags.reset(width, height, input.orientation, causal);
        } else {
            let lo = planes - 1 - (self.total + 1) / 3;
            let o = input.orientation;
            let (mag, neg) = (&self.mag, &self.neg);
            self.rows.detect();
            self.rows
                .reset(width, height, o, causal, mag, neg, planes, lo);
        }
        self.out.passes.reserve(self.total as usize);
        self.ctx = fresh_contexts();
        self.pass_no = 0;
        (self.dist, self.sum) = (0.0, 0.0);
        self.marks = [(0.0, 0.0); 3];
        self.seg.clear();
        true
    }

    /// Scans the first pass with MQ decisions; a block whose passes all form one MQ codeword
    /// with fixed contexts and a fixed pass count is scanned whole, its pass ends marked by
    /// [`END`]. False once the block is complete.
    fn begin(&mut self) -> bool {
        let style = self.style();
        let last = self.total - 1;
        self.whole =
            self.stop == 0.0 && !style.reset() && segment_index_from(style, self.first, last) == 0;
        if !self.whole {
            return self.scan();
        }
        self.mq.restart();
        self.ends.clear();
        self.end_marks.clear();
        self.end_i = 0;
        self.seg.clear();
        self.at = 0;
        self.tok = 0;
        let mut dec = std::mem::take(&mut self.dec);
        dec.clear();
        for k in 0..self.total {
            (self.kind, self.plane) = if k == 0 {
                (2, self.out.planes - 1)
            } else {
                ((k - 1) % 3, self.out.planes - 2 - (k - 1) / 3)
            };
            let from = dec.len();
            let dist = self.pass(false, &mut dec);
            stand_alone(&mut dec, &mut self.rows.toks);
            if self.kind == 2 && style.segmentation_symbols() {
                for b in [1, 0, 1, 0] {
                    dec.put(CX_UNIFORM as u8, b);
                }
            }
            if dec.len() > from {
                self.end_marks.push((dec.len() - 1) as u32);
            }
            self.seg.push(PassRec {
                count: dec.len(),
                before: 0,
                raw_len: 0,
                dist,
            });
        }
        self.dec = dec;
        true
    }

    /// Terminates a block scanned whole once all its decisions are coded.
    fn seal(&mut self) {
        let mut ends = self.ends.iter();
        let (mut count, mut before) = (0, 0);
        for p in &mut self.seg {
            if p.count > count {
                before = *ends.next().expect("one end per pass");
            }
            count = p.count;
            p.before = before;
        }
        let predictable = self.style().predictable_termination();
        let bytes = self.mq.flush(predictable);
        self.dist = close(&mut self.out, &self.seg, bytes, false, predictable, 0.0);
        self.seg.clear();
    }

    /// Scans passes up to the next one with MQ decisions, completing raw and empty passes on
    /// the way; false once the block is complete.
    fn scan(&mut self) -> bool {
        loop {
            (self.kind, self.plane) = if self.pass_no == 0 {
                (2, self.out.planes - 1)
            } else {
                let k = self.pass_no - 1;
                (k % 3, self.out.planes - 2 - k / 3)
            };
            let raw = self.style().bypass() && self.pass_no >= self.first && self.kind != 2;
            if self.seg.is_empty() {
                self.raw_seg = raw;
                self.mq.restart();
                self.raw = RawEncoder::new();
                (self.count, self.before) = (0, 0);
            }
            self.at = 0;
            self.tok = 0;
            let mut dec = std::mem::take(&mut self.dec);
            dec.clear();
            self.pass_dist = self.pass(raw, &mut dec);
            stand_alone(&mut dec, &mut self.rows.toks);
            if self.kind == 2 && self.style().segmentation_symbols() {
                for b in [1, 0, 1, 0] {
                    dec.put(CX_UNIFORM as u8, b);
                }
            }
            self.dec = dec;
            if !self.dec.is_empty() {
                return true;
            }
            if self.finish() {
                return false;
            }
        }
    }

    /// Scans the current pass into `dec`, or straight into the raw coder when `raw`, and
    /// returns its distortion reduction.
    fn pass(&mut self, raw: bool, dec: &mut Vec<u8>) -> f64 {
        // Tokens are found by where they lie in the list: a list begun anew has none.
        if dec.is_empty() {
            self.rows.toks.clear();
        }
        if self.wide {
            if !raw {
                return self.flags_pass(dec);
            }
            let mut enc = std::mem::take(&mut self.raw);
            let d = self.flags_pass(&mut enc);
            self.raw = enc;
            return d;
        }
        match self.kind {
            0 => self.rows.significance(self.plane, raw, dec),
            1 => self.rows.refinement(self.plane, dec),
            _ => self.rows.cleanup(self.plane, dec),
        }
        if raw {
            for &b in dec.iter() {
                self.raw.put(u32::from(b >> 7));
            }
            dec.clear();
        }
        if !self.rated {
            return 0.0;
        }
        let (kind, plane) = (self.kind, self.plane);
        let r = &self.rows;
        r.dist(
            kind,
            plane,
            &self.mag,
            &self.frac,
            (self.reversible, self.recon),
        )
    }

    fn flags_pass<S: Sink>(&mut self, sink: &mut S) -> f64 {
        fn run<S: Sink, M: Copy + Into<u64>>(b: &mut Block, mag: &[M], sink: &mut S) -> f64 {
            let mut e = Enc {
                sink,
                mag,
                neg: &b.neg,
                frac: &b.frac,
                rated: b.rated,
                reversible: b.reversible,
                dist: 0.0,
                recon: b.recon,
            };
            match b.kind {
                0 => b.flags.significance(&mut e, b.plane),
                1 => b.flags.refinement(&mut e, b.plane),
                _ => b.flags.cleanup(&mut e, b.plane),
            }
            e.dist
        }
        match self.deep {
            true => {
                let long = std::mem::take(&mut self.long);
                let d = run(self, &long, sink);
                self.long = long;
                d
            }
            false => {
                let mag = std::mem::take(&mut self.mag);
                let d = run(self, &mag, sink);
                self.mag = mag;
                d
            }
        }
    }

    /// Codes the last decision of the pass, noting the shift count before it.
    fn last(&mut self) {
        let s = self.dec[self.at];
        self.before = self.mq.r.shifts();
        self.mq
            .encode(&mut self.ctx[(s & 31) as usize], (s >> 7) as u32);
        self.count += self.dec.len();
    }

    /// Closes the pass once its decisions are coded; true at the end of the block.
    fn finish(&mut self) -> bool {
        let pass_no = self.pass_no;
        self.pass_no += 1;
        if self.style().reset() {
            self.ctx = fresh_contexts();
        }
        self.seg.push(PassRec {
            count: self.count,
            before: self.before,
            raw_len: if self.raw_seg { self.raw.len() } else { 0 },
            dist: self.pass_dist,
        });
        self.sum += self.pass_dist;
        let mut end = self.pass_no == self.total;
        if !end && self.stop > 0.0 {
            let open = if self.raw_seg {
                self.raw.len() as f64
            } else {
                self.mq.r.shifts() as f64 / 8.0
            };
            let rate = self.out.data.len() as f64 + open;
            let mark = &mut self.marks[pass_no as usize % 3];
            let back = std::mem::replace(mark, (rate, self.sum));
            let floor = self.stop * (rate - back.0);
            let next = match (self.kind, self.plane) {
                (2, 0) => None,
                (2, p) => Some(p - 1),
                (_, p) => Some(p),
            };
            let expected = |p| match self.deep {
                true => expected(&self.long, p),
                false => expected(&self.mag, p),
            };
            end = self.sum - back.1 < floor && next.is_none_or(|p| expected(p) < floor * GROWTH);
        }
        let seg = |p: u32| segment_index_from(self.style(), self.first, p);
        if !end && seg(pass_no + 1) == seg(pass_no) {
            return false;
        }
        let predictable = self.style().predictable_termination();
        let bytes = if self.raw_seg {
            self.raw.flush(predictable)
        } else {
            self.mq.flush(predictable)
        };
        let (raw, dist) = (self.raw_seg, self.dist);
        self.dist = close(&mut self.out, &self.seg, bytes, raw, predictable, dist);
        self.seg.clear();
        end
    }
}

pub(super) fn fraction(a: f64, m: u32) -> u8 {
    ((a - m as f64) * 256.0) as u8
}

fn ints(values: &[i32], mag: &mut [u32], neg: &mut [u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target.
    return unsafe { neon::ints(values, mag, neg) };
    #[cfg(target_arch = "x86_64")]
    if crate::decode::simd::isa() != crate::decode::simd::Isa::Base {
        // SAFETY: AVX2 was detected by `simd::isa()`.
        return unsafe { avx2::ints(values, mag, neg) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut max = 0;
        for ((m, n), &v) in mag.iter_mut().zip(neg.iter_mut()).zip(values) {
            *m = v.unsigned_abs();
            *n = (v < 0) as u8;
            max |= *m;
        }
        max
    }
}

fn shorts(values: &[i16], mag: &mut [u32], neg: &mut [u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target.
    return unsafe { neon::shorts(values, mag, neg) };
    #[cfg(target_arch = "x86_64")]
    match crate::decode::simd::isa() {
        crate::decode::simd::Isa::Avx512
            if std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl") =>
        {
            // SAFETY: AVX-512BW + AVX-512VL were detected.
            return unsafe { avx512::shorts(values, mag, neg) };
        }
        crate::decode::simd::Isa::Base => {}
        _ => {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { avx2::shorts(values, mag, neg) };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut max = 0;
        for ((m, n), &v) in mag.iter_mut().zip(neg.iter_mut()).zip(values) {
            *m = u32::from(v.unsigned_abs());
            *n = (v < 0) as u8;
            max |= *m;
        }
        max
    }
}

/// Magnitudes and signs of samples quantised as [`Src::Quant`] holds them, and their fractions
/// where asked for; returns the OR of the magnitudes.
fn quants(values: &[i16], mag: &mut [u32], neg: &mut [u8], frac: Option<&mut [u8]>) -> u32 {
    let mut max = 0;
    for ((m, n), &v) in mag.iter_mut().zip(neg.iter_mut()).zip(values) {
        (*m, *n) = (u32::from(v.unsigned_abs() >> 4), (v < 0) as u8);
        max |= *m;
    }
    if let Some(frac) = frac {
        for (f, &v) in frac.iter_mut().zip(values) {
            *f = ((v.unsigned_abs() & 15) << 4) as u8;
        }
    }
    max
}

/// Magnitudes and signs of `values` scaled by `inv`, and their fractions where asked for;
/// returns the OR of the magnitudes.
fn floats(
    values: &[f32],
    inv: f64,
    mag: &mut [u32],
    neg: &mut [u8],
    mut frac: Option<&mut [u8]>,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if crate::decode::simd::cap() >= 2
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: AVX-512 BW and VL were detected just above.
        if let Some(m) = unsafe { avx512::floats(values, inv, mag, neg, frac.as_deref_mut()) } {
            return m;
        }
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target.
    if let Some(m) = unsafe { neon::floats(values, inv, mag, neg, frac.as_deref_mut()) } {
        return m;
    }
    #[cfg(any(target_feature = "simd128", target_arch = "x86_64"))]
    if cfg!(target_feature = "simd128") || crate::decode::simd::narrow() {
        // SAFETY: `narrow` is true only where the processor has SSE4.1 and SSSE3.
        if let Some(m) = unsafe { narrow::floats(values, inv, mag, neg, frac.as_deref_mut()) } {
            return m;
        }
    }
    let mut max = 0;
    for (i, &v) in values.iter().enumerate() {
        let a = (v as f64).abs() * inv;
        let m = a as u32;
        (mag[i], neg[i]) = (m, (v < 0.0) as u8);
        if let Some(f) = frac.as_deref_mut() {
            f[i] = fraction(a, m);
        }
        max |= m;
    }
    max
}

/// Expected distortion reduction of coding bit-plane `p`, from the magnitudes alone.
fn expected<M: Copy + Into<u64>>(mag: &[M], p: u32) -> f64 {
    let (mut fresh, mut known) = (0u32, 0u32);
    for &m in mag {
        let m: u64 = m.into();
        fresh += (m >> p == 1) as u32;
        known += (m >> p > 1) as u32;
    }
    4f64.powi(p as i32) * (2.25 * fresh as f64 + 0.25 * known as f64)
}

fn close(
    out: &mut CodedBlock,
    seg: &[PassRec],
    bytes: &[u8],
    raw: bool,
    predictable: bool,
    mut dist: f64,
) -> f64 {
    let base = out.data.len();
    let last = seg.len() - 1;
    let mut at = Position::new(bytes);
    let mut end = bytes.len();
    for (j, p) in seg.iter().enumerate() {
        let len = if j == last && predictable {
            bytes.len()
        } else {
            let l = if raw {
                p.raw_len
            } else if p.count == 0 {
                0
            } else {
                at.at(p.before) + 2
            };
            let mut v = l.min(bytes.len());
            while v > 0 && bytes[v - 1] == 0xFF {
                v -= 1;
            }
            v
        };
        if j == last {
            end = len;
        }
        dist += p.dist;
        out.passes.push(PassPoint {
            rate: (base + len) as u32,
            dist,
        });
    }
    out.data.extend_from_slice(&bytes[..end]);
    dist
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Bytes, CX_RUN, CX_UNIFORM, SC64, ZC128, around};
    use std::arch::aarch64::*;

    /// Byte `k` of the 64-byte table of eight words that byte `i` of transposed word pair `j`
    /// starts from.
    static GATHER: [[u8; 16]; 4] = {
        let mut t = [[0; 16]; 4];
        let mut j = 0;
        while j < 4 {
            let mut i = 0;
            while i < 16 {
                t[j][i] = (8 * (i % 8) + 2 * j + i / 8) as u8;
                i += 1;
            }
            j += 1;
        }
        t
    };

    /// Each 8x8 bit matrix of the two words, a row a byte, transposed.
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

    /// The 64 bytes whose bit `k` is bit `x` of `m[k]`, byte `x` of them, sixteen a vector.
    #[inline(always)]
    fn bytes_of(m: &[u64; 8]) -> [uint8x16_t; 4] {
        // SAFETY: `m` and GATHER hold 64 bytes each.
        unsafe {
            let p = m.as_ptr().cast::<u8>();
            let tab = uint8x16x4_t(
                vld1q_u8(p),
                vld1q_u8(p.add(16)),
                vld1q_u8(p.add(32)),
                vld1q_u8(p.add(48)),
            );
            std::array::from_fn(|j| {
                let g = vqtbl4q_u8(tab, vld1q_u8(GATHER[j].as_ptr()));
                vreinterpretq_u8_u64(transpose(vreinterpretq_u64_u8(g)))
            })
        }
    }

    /// Four masks summed in bits: bits 0, 1 and 2 of the count in each column.
    #[inline(always)]
    fn sum4(x: [u64; 4]) -> [u64; 3] {
        let (a, b) = (x[0] ^ x[1], x[2] ^ x[3]);
        let (ac, bc) = (x[0] & x[1], x[2] & x[3]);
        let c = a & b;
        let y = ac ^ bc;
        [a ^ b, y ^ c, ac & bc | y & c]
    }

    /// Sign coding bytes of a row of 64 columns from its significance and sign masks `sv` (as
    /// [`super::around`] gives them) and its own signs `neg`, in bit 7.
    #[inline(always)]
    fn sign_coding(tab: uint8x16x4_t, sv: &[u64; 8], neg: u64, raw: bool) -> [uint8x16_t; 4] {
        let pair = |k: usize| (sv[k] & !sv[k + 1], !(sv[k] & sv[k + 1]));
        let (w, e, n, s) = (pair(0), pair(2), pair(4), pair(6));
        let [a0, a1, a2] = sum4([w.0, e.0, w.1, e.1]);
        let [b0, b1, b2] = sum4([n.0, s.0, n.1, s.1]);
        let v = bytes_of(&[b0, b1, b2, a0, a1, a2, 0, neg]);
        // SAFETY: NEON is part of every aarch64 target.
        unsafe {
            let (low, top) = (vdupq_n_u8(0x3F), vdupq_n_u8(0x80));
            v.map(|v| match raw {
                true => vandq_u8(v, top),
                false => veorq_u8(vqtbl4q_u8(tab, vandq_u8(v, low)), vandq_u8(v, top)),
            })
        }
    }

    /// Zero coding bytes of a row of 64 columns from its neighbour masks `nb` (as
    /// [`super::around`] gives them) and decisions `d`: the neighbours are counted in bits
    /// sixty-four columns at once, and the counts looked up in [`ZC128`].
    #[inline(always)]
    fn zero_coding(tab: &[uint8x16x4_t; 2], nb: &[u64; 8], d: u64) -> [uint8x16_t; 4] {
        let [nw, n, ne, w, e, sw, s, se] = *nb;
        let [d0, d1, d2] = sum4([nw, ne, sw, se]);
        let bits = [d0, d1, d2, n ^ s, n & s, w ^ e, w & e, d];
        let v = bytes_of(&bits);
        // SAFETY: NEON is part of every aarch64 target.
        unsafe {
            let (low, top) = (vdupq_n_u8(0x7F), vdupq_n_u8(0x80));
            v.map(|v| {
                let i = vandq_u8(v, low);
                let c = vorrq_u8(
                    vqtbl4q_u8(tab[0], i),
                    vqtbl4q_u8(tab[1], vsubq_u8(i, vdupq_n_u8(64))),
                );
                vbslq_u8(top, v, c)
            })
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn ints(values: &[i32], mag: &mut [u32], neg: &mut [u8]) -> u32 {
        let n = values.len() / 8 * 8;
        assert!(mag.len() >= values.len() && neg.len() >= values.len());
        let mut or = vdupq_n_u32(0);
        // SAFETY: NEON is part of every aarch64 target; slices hold at least `values.len()`.
        unsafe {
            for i in (0..n).step_by(8) {
                let v0 = vld1q_s32(values.as_ptr().add(i));
                let v1 = vld1q_s32(values.as_ptr().add(i + 4));
                let m0 = vreinterpretq_u32_s32(vabsq_s32(v0));
                let m1 = vreinterpretq_u32_s32(vabsq_s32(v1));
                vst1q_u32(mag.as_mut_ptr().add(i), m0);
                vst1q_u32(mag.as_mut_ptr().add(i + 4), m1);
                or = vorrq_u32(or, vorrq_u32(m0, m1));
                let s0 = vshrq_n_u32::<31>(vreinterpretq_u32_s32(v0));
                let s1 = vshrq_n_u32::<31>(vreinterpretq_u32_s32(v1));
                let p = vmovn_u16(vcombine_u16(vmovn_u32(s0), vmovn_u32(s1)));
                vst1_u8(neg.as_mut_ptr().add(i), p);
            }
        }
        let mut l = [0u32; 4];
        // SAFETY: `l` holds four words.
        unsafe { vst1q_u32(l.as_mut_ptr(), or) };
        let mut max = l[0] | l[1] | l[2] | l[3];
        for i in n..values.len() {
            let v = values[i];
            let m = v.unsigned_abs();
            mag[i] = m;
            neg[i] = (v < 0) as u8;
            max |= m;
        }
        max
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn shorts(values: &[i16], mag: &mut [u32], neg: &mut [u8]) -> u32 {
        let n = values.len() / 8 * 8;
        assert!(mag.len() >= values.len() && neg.len() >= values.len());
        let mut or = vdupq_n_u16(0);
        // SAFETY: NEON is part of every aarch64 target; slices hold at least `values.len()`.
        unsafe {
            for i in (0..n).step_by(8) {
                let v = vld1q_s16(values.as_ptr().add(i));
                let a = vreinterpretq_u16_s16(vabsq_s16(v));
                or = vorrq_u16(or, a);
                vst1q_u32(mag.as_mut_ptr().add(i), vmovl_u16(vget_low_u16(a)));
                vst1q_u32(mag.as_mut_ptr().add(i + 4), vmovl_high_u16(a));
                let s = vmovn_u16(vshrq_n_u16::<15>(vreinterpretq_u16_s16(v)));
                vst1_u8(neg.as_mut_ptr().add(i), s);
            }
        }
        let mut l = [0u16; 8];
        // SAFETY: `l` holds eight shorts.
        unsafe { vst1q_u16(l.as_mut_ptr(), or) };
        let mut max = u32::from(l[0] | l[1] | l[2] | l[3] | l[4] | l[5] | l[6] | l[7]);
        for i in n..values.len() {
            let v = values[i];
            let m = u32::from(v.unsigned_abs());
            mag[i] = m;
            neg[i] = (v < 0) as u8;
            max |= m;
        }
        max
    }

    /// [`super::floats`] four samples at a time; `None` if a magnitude is not a number or does
    /// not fit 32 bits.
    #[target_feature(enable = "neon")]
    pub(super) fn floats(
        values: &[f32],
        inv: f64,
        mag: &mut [u32],
        neg: &mut [u8],
        frac: Option<&mut [u8]>,
    ) -> Option<u32> {
        match frac {
            Some(frac) => convert::<true>(values, inv, mag, neg, frac),
            None => convert::<false>(values, inv, mag, neg, &mut []),
        }
    }

    #[inline(always)]
    fn convert<const FRAC: bool>(
        values: &[f32],
        inv: f64,
        mag: &mut [u32],
        neg: &mut [u8],
        frac: &mut [u8],
    ) -> Option<u32> {
        let n = values.len() / 4 * 4;
        assert!(mag.len() >= n && neg.len() >= n && (!FRAC || frac.len() >= n));
        // SAFETY: NEON is part of every aarch64 target; i + 4 <= n, and `values`, `mag`, `neg`
        // and, when FRAC, `frac` hold at least n.
        unsafe {
            let (scale, big, unit) = (
                vdupq_n_f64(inv),
                vdupq_n_f64(4294967296.0),
                vdupq_n_f64(256.0),
            );
            let (mut or, mut fits) = (vdupq_n_u32(0), vdupq_n_u64(!0));
            for i in (0..n).step_by(4) {
                let v = vld1q_f32(values.as_ptr().add(i));
                let a = [
                    vmulq_f64(vabsq_f64(vcvt_f64_f32(vget_low_f32(v))), scale),
                    vmulq_f64(vabsq_f64(vcvt_high_f64_f32(v)), scale),
                ];
                fits = vandq_u64(fits, vandq_u64(vcltq_f64(a[0], big), vcltq_f64(a[1], big)));
                let m = [vcvtq_u64_f64(a[0]), vcvtq_u64_f64(a[1])];
                if FRAC {
                    let f = [
                        vcvtq_u64_f64(vmulq_f64(vsubq_f64(a[0], vcvtq_f64_u64(m[0])), unit)),
                        vcvtq_u64_f64(vmulq_f64(vsubq_f64(a[1], vcvtq_f64_u64(m[1])), unit)),
                    ];
                    let f = vcombine_u32(vmovn_u64(f[0]), vmovn_u64(f[1]));
                    let f = vmovn_u16(vcombine_u16(vmovn_u32(f), vdup_n_u16(0)));
                    vst1_lane_u32::<0>(frac.as_mut_ptr().add(i).cast(), vreinterpret_u32_u8(f));
                }
                let m = vcombine_u32(vmovn_u64(m[0]), vmovn_u64(m[1]));
                let s = vshrq_n_u32::<31>(vcltzq_f32(v));
                let s = vmovn_u16(vcombine_u16(vmovn_u32(s), vdup_n_u16(0)));
                vst1q_u32(mag.as_mut_ptr().add(i), m);
                vst1_lane_u32::<0>(neg.as_mut_ptr().add(i).cast(), vreinterpret_u32_u8(s));
                or = vorrq_u32(or, m);
            }
            if vminvq_u32(vreinterpretq_u32_u64(fits)) == 0 {
                return None;
            }
            let mut l = [0u32; 4];
            vst1q_u32(l.as_mut_ptr(), or);
            let mut max = l.iter().fold(0, |a, &b| a | b);
            for i in n..values.len() {
                let a = (values[i] as f64).abs() * inv;
                if a.is_nan() || a >= 4294967296.0 {
                    return None;
                }
                let m = a as u32;
                (mag[i], neg[i]) = (m, (values[i] < 0.0) as u8);
                if FRAC {
                    frac[i] = super::fraction(a, m);
                }
                max |= m;
            }
            Some(max)
        }
    }

    /// The bits of `m` spread to the even bits of 128.
    fn spread(m: u64) -> u128 {
        let mut x = m as u128;
        x = (x | x << 32) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
        x = (x | x << 16) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
        x = (x | x << 8) & 0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FF;
        x = (x | x << 4) & 0x0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F;
        x = (x | x << 2) & 0x3333_3333_3333_3333_3333_3333_3333_3333;
        (x | x << 1) & 0x5555_5555_5555_5555_5555_5555_5555_5555
    }

    /// For each byte of mask, the places of its set bits in order, then any.
    static PACK: [u64; 256] = {
        let mut t = [0u64; 256];
        let mut m = 0;
        while m < 256 {
            let (mut v, mut k, mut b) = (0u64, 0, 0);
            while b < 8 {
                if m >> b & 1 != 0 {
                    v |= (b as u64) << (8 * k);
                    k += 1;
                }
                b += 1;
            }
            t[m] = v;
            m += 1;
        }
        t
    };

    /// [`super::group`] a column at a time: the zero coding byte of each `lone` sample and the
    /// sign byte of each of `s` packed by a table shuffle, after the run decisions of a run mode
    /// column.
    #[target_feature(enable = "neon")]
    pub(super) fn group(out: &mut [u8], z: &[u8], g: &[u8], lone: u64, s: u64, at: u64) -> usize {
        let keep = spread(lone) | spread(s & lone) << 1;
        let mut k = 0;
        // SAFETY: z and g hold 64 bytes. A column gives at most ten bytes, so before the store
        // of the last `k` is at most 154 and the store ends within the 168 bytes of `out`.
        unsafe {
            let (zv, gv) = (vld1q_u8_x4(z[..64].as_ptr()), vld1q_u8_x4(g[..64].as_ptr()));
            let both = [
                vzip1q_u8(zv.0, gv.0),
                vzip2q_u8(zv.0, gv.0),
                vzip1q_u8(zv.1, gv.1),
                vzip2q_u8(zv.1, gv.1),
                vzip1q_u8(zv.2, gv.2),
                vzip2q_u8(zv.2, gv.2),
                vzip1q_u8(zv.3, gv.3),
                vzip2q_u8(zv.3, gv.3),
            ];
            let out = out[..168].as_mut_ptr();
            for (j, v) in both.into_iter().enumerate() {
                for (h, half) in [vget_low_u8(v), vget_high_u8(v)].into_iter().enumerate() {
                    let i = 8 * j + 4 * h;
                    let mut m = (keep >> (2 * i)) as usize & 255;
                    if at >> i & 1 != 0 {
                        let hit = (s >> i) as usize & 15;
                        *out.add(k) = CX_RUN as u8 | ((hit != 0) as u8) << 7;
                        k += 1;
                        if hit != 0 {
                            let r = hit.trailing_zeros() as usize;
                            *out.add(k) = CX_UNIFORM as u8 | ((r >> 1) as u8) << 7;
                            *out.add(k + 1) = CX_UNIFORM as u8 | ((r & 1) as u8) << 7;
                            *out.add(k + 2) = g[i + r];
                            k += 3;
                            let even =
                                |x: usize| x & 1 | (x & 2) << 1 | (x & 4) << 2 | (x & 8) << 3;
                            let after = 14 << r & 15;
                            m |= even(after) | even(after & hit) << 1;
                        }
                    }
                    let pick = vcreate_u8(PACK[m]);
                    vst1_u8(out.add(k), vtbl1_u8(half, pick));
                    k += m.count_ones() as usize;
                }
            }
        }
        k
    }

    /// [`super::Rows::contexts`] on 16 columns at a time, the tables looked up whole.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub(super) fn contexts(
        b: &mut Bytes,
        o: usize,
        n: usize,
        early: &[u64; 6],
        late: &[u64; 6],
        neg: &[u64; 6],
        code: &[u64; 4],
        d: &[u64; 4],
        sgn: &[u64; 4],
        raw: bool,
    ) {
        // SAFETY: the tables hold 64 bytes each, and every store is of 64 bytes from
        // `64 q`, below 256.
        unsafe {
            let tab = [
                vld1q_u8_x4(ZC128[o].as_ptr()),
                vld1q_u8_x4(ZC128[o][64..].as_ptr()),
            ];
            let any_sgn = (0..n).any(|r| sgn[r] != 0);
            let sc = any_sgn.then(|| vld1q_u8_x4(SC64.as_ptr()));
            let rows: [_; 4] = std::array::from_fn(|r| match r < n && code[r] != 0 {
                true => zero_coding(&tab, &around(r, early, late, neg).0, d[r]),
                false => [vdupq_n_u8(0); 4],
            });
            let signs: [_; 4] = std::array::from_fn(|r| match sc {
                Some(sc) if r < n && sgn[r] != 0 => {
                    sign_coding(sc, &around(r, early, late, neg).1, neg[r + 1], raw)
                }
                _ => [vdupq_n_u8(0); 4],
            });
            for q in 0..4 {
                let cut = |m: u64| (m >> (16 * q)) as u16;
                let mut z = [vdupq_n_u8(0); 4];
                let mut g = z;
                let mut any_z = false;
                let mut any_g = false;
                for r in 0..n {
                    if cut(code[r]) != 0 {
                        any_z = true;
                        z[r] = rows[r][q];
                    }
                    if cut(sgn[r]) != 0 {
                        any_g = true;
                        g[r] = signs[r][q];
                    }
                }
                if any_z {
                    vst4q_u8(
                        b.z[64 * q..].as_mut_ptr(),
                        uint8x16x4_t(z[0], z[1], z[2], z[3]),
                    );
                }
                if any_g {
                    vst4q_u8(
                        b.g[64 * q..].as_mut_ptr(),
                        uint8x16x4_t(g[0], g[1], g[2], g[3]),
                    );
                }
            }
        }
    }
}

/// The context kernel for WebAssembly's vector unit and for Intel processors with SSE4.1 and
/// no AVX2.
#[cfg(any(target_feature = "simd128", target_arch = "x86_64"))]
mod narrow {
    use super::{Bytes, CX_RUN, CX_UNIFORM, SC64, ZC128, around};
    use crate::encode::unit::*;

    /// The bits of `m` spread to the even bits of a word.
    fn spread(m: u32) -> u64 {
        let mut x = m as u64;
        x = (x | x << 16) & 0x0000_FFFF_0000_FFFF;
        x = (x | x << 8) & 0x00FF_00FF_00FF_00FF;
        x = (x | x << 4) & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x | x << 2) & 0x3333_3333_3333_3333;
        (x | x << 1) & 0x5555_5555_5555_5555
    }

    /// For each byte of mask, the places of its set bits in order, then any.
    static PACK: [u64; 256] = {
        let mut t = [0u64; 256];
        let mut m = 0;
        while m < 256 {
            let (mut v, mut k, mut b) = (0u64, 0, 0);
            while b < 8 {
                if m >> b & 1 != 0 {
                    v |= (b as u64) << (8 * k);
                    k += 1;
                }
                b += 1;
            }
            t[m] = v;
            m += 1;
        }
        t
    };

    /// [`super::group`] a column at a time: the zero coding byte of each `lone` sample and the
    /// sign byte of each of `s` packed by a table shuffle, after the run decisions of a run mode
    /// column.
    ///
    /// # Safety
    ///
    /// On an Intel processor, one with SSE4.1 and SSSE3.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    pub(super) unsafe fn group(
        out: &mut [u8],
        z: &[u8],
        g: &[u8],
        lone: u64,
        s: u64,
        at: u64,
    ) -> usize {
        let even = |m: u64| [spread(m as u32), spread((m >> 32) as u32)];
        let (a, b) = (even(lone), even(s & lone));
        let keep = [a[0] | b[0] << 1, a[1] | b[1] << 1];
        let mut k = 0;
        // SAFETY: z and g hold 64 bytes. A column gives at most ten bytes, so before the store
        // of the last `k` is at most 154 and the store ends within the 168 bytes of `out`.
        unsafe {
            let out = out[..168].as_mut_ptr();
            for q in 0..4 {
                let zv = v128_load(z[16 * q..16 * q + 16].as_ptr().cast());
                let gv = v128_load(g[16 * q..16 * q + 16].as_ptr().cast());
                let both = [zip_bytes_low(zv, gv), zip_bytes_high(zv, gv)];
                for (j, v) in both.into_iter().enumerate() {
                    for h in 0..2 {
                        let i = 16 * q + 8 * j + 4 * h;
                        let mut m = (keep[i / 32] >> (2 * (i % 32))) as usize & 255;
                        if at >> i & 1 != 0 {
                            let hit = (s >> i) as usize & 15;
                            *out.add(k) = CX_RUN as u8 | ((hit != 0) as u8) << 7;
                            k += 1;
                            if hit != 0 {
                                let r = hit.trailing_zeros() as usize;
                                *out.add(k) = CX_UNIFORM as u8 | ((r >> 1) as u8) << 7;
                                *out.add(k + 1) = CX_UNIFORM as u8 | ((r & 1) as u8) << 7;
                                *out.add(k + 2) = g[i + r];
                                k += 3;
                                let even =
                                    |x: usize| x & 1 | (x & 2) << 1 | (x & 4) << 2 | (x & 8) << 3;
                                let after = 14 << r & 15;
                                m |= even(after) | even(after & hit) << 1;
                            }
                        }
                        // The second half of the vector is eight bytes on.
                        let pick = low(PACK[m] + h as u64 * 0x0808_0808_0808_0808);
                        store_low(i8x16_swizzle(v, pick), out.add(k));
                        k += m.count_ones() as usize;
                    }
                }
            }
        }
        k
    }

    /// Byte `k` of the 64-byte table of eight words that byte `i` of transposed word pair `j`
    /// starts from.
    static GATHER: [[u8; 16]; 4] = {
        let mut t = [[0; 16]; 4];
        let mut j = 0;
        while j < 4 {
            let mut i = 0;
            while i < 16 {
                t[j][i] = (8 * (i % 8) + 2 * j + i / 8) as u8;
                i += 1;
            }
            j += 1;
        }
        t
    };

    /// A 64-byte table in four vectors.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    fn table(t: &[u8]) -> [v128; 4] {
        // SAFETY: each load reads the sixteen bytes of the slice it points into.
        std::array::from_fn(|k| unsafe { v128_load(t[16 * k..16 * k + 16].as_ptr().cast()) })
    }

    /// The bytes of a 64-byte table at `i`, and nothing where `i` is 64 or more: each quarter
    /// answers the indices that are its own and gives nothing for the rest.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    fn lookup(tab: &[v128; 4], i: v128) -> v128 {
        let at = |k: usize| i8x16_swizzle(tab[k], i8x16_sub(i, u8x16_splat(16 * k as u8)));
        v128_or(v128_or(at(0), at(1)), v128_or(at(2), at(3)))
    }

    /// Each 8x8 bit matrix of the two words, a row a byte, transposed.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    fn transpose(x: v128) -> v128 {
        let step = |x: v128, n: u32, m: u64| {
            let t = v128_and(v128_xor(x, u64x2_shr(x, n)), u64x2_splat(m));
            v128_xor(x, v128_xor(t, u64x2_shl(t, n)))
        };
        let x = step(x, 7, 0x00AA_00AA_00AA_00AA);
        let x = step(x, 14, 0x0000_CCCC_0000_CCCC);
        step(x, 28, 0x0000_0000_F0F0_F0F0)
    }

    /// The 64 bytes whose bit `k` is bit `x` of `m[k]`, byte `x` of them, sixteen a vector.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    fn bytes_of(m: &[u64; 8]) -> [v128; 4] {
        // SAFETY: each load reads two words of `m`, and sixteen bytes of GATHER.
        unsafe {
            let tab: [v128; 4] =
                std::array::from_fn(|k| v128_load(m[2 * k..2 * k + 2].as_ptr().cast()));
            std::array::from_fn(|j| transpose(lookup(&tab, v128_load(GATHER[j].as_ptr().cast()))))
        }
    }

    /// Four masks summed in bits: bits 0, 1 and 2 of the count in each column.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    fn sum4(x: [u64; 4]) -> [u64; 3] {
        let (a, b) = (x[0] ^ x[1], x[2] ^ x[3]);
        let (ac, bc) = (x[0] & x[1], x[2] & x[3]);
        let c = a & b;
        let y = ac ^ bc;
        [a ^ b, y ^ c, ac & bc | y & c]
    }

    /// Sign coding bytes of a row of 64 columns from its significance and sign masks `sv` (as
    /// [`super::around`] gives them) and its own signs `neg`, in bit 7.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    fn sign_coding(tab: &[v128; 4], sv: &[u64; 8], neg: u64, raw: bool) -> [v128; 4] {
        let pair = |k: usize| (sv[k] & !sv[k + 1], !(sv[k] & sv[k + 1]));
        let (w, e, n, s) = (pair(0), pair(2), pair(4), pair(6));
        let [a0, a1, a2] = sum4([w.0, e.0, w.1, e.1]);
        let [b0, b1, b2] = sum4([n.0, s.0, n.1, s.1]);
        let v = bytes_of(&[b0, b1, b2, a0, a1, a2, 0, neg]);
        let (low, top) = (u8x16_splat(0x3F), u8x16_splat(0x80));
        v.map(|v| match raw {
            true => v128_and(v, top),
            false => v128_xor(lookup(tab, v128_and(v, low)), v128_and(v, top)),
        })
    }

    /// Zero coding bytes of a row of 64 columns from its neighbour masks `nb` (as
    /// [`super::around`] gives them) and decisions `d`: the neighbours are counted in bits
    /// sixty-four columns at once, and the counts looked up in [`ZC128`].
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    fn zero_coding(tab: &[[v128; 4]; 2], nb: &[u64; 8], d: u64) -> [v128; 4] {
        let [nw, n, ne, w, e, sw, s, se] = *nb;
        let [d0, d1, d2] = sum4([nw, ne, sw, se]);
        let v = bytes_of(&[d0, d1, d2, n ^ s, n & s, w ^ e, w & e, d]);
        let (low, top) = (u8x16_splat(0x7F), u8x16_splat(0x80));
        v.map(|v| {
            let i = v128_and(v, low);
            let c = v128_or(
                lookup(&tab[0], i),
                lookup(&tab[1], i8x16_sub(i, u8x16_splat(64))),
            );
            v128_bitselect(v, c, top)
        })
    }

    /// Writes byte `x` of each of the four vectors in turn, for each `x`.
    ///
    /// # Safety
    ///
    /// `out` addresses 64 bytes.
    #[inline]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    unsafe fn weave(v: [v128; 4], out: *mut u8) {
        let (a, b) = (zip_bytes_low(v[0], v[1]), zip_bytes_low(v[2], v[3]));
        let (c, d) = (zip_bytes_high(v[0], v[1]), zip_bytes_high(v[2], v[3]));
        let woven = [
            zip_words_low(a, b),
            zip_words_high(a, b),
            zip_words_low(c, d),
            zip_words_high(c, d),
        ];
        for (k, w) in woven.into_iter().enumerate() {
            // SAFETY: the caller's 64 bytes hold four vectors.
            unsafe { v128_store(out.add(16 * k).cast(), w) };
        }
    }

    /// [`super::Rows::contexts`] on 16 columns at a time, the tables looked up whole.
    ///
    /// # Safety
    ///
    /// On an Intel processor, one with SSE4.1 and SSSE3.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    pub(super) unsafe fn contexts(
        b: &mut Bytes,
        o: usize,
        n: usize,
        early: &[u64; 6],
        late: &[u64; 6],
        neg: &[u64; 6],
        code: &[u64; 4],
        d: &[u64; 4],
        sgn: &[u64; 4],
        raw: bool,
    ) {
        let tab = [table(&ZC128[o][..64]), table(&ZC128[o][64..])];
        let sc = table(&SC64);
        let none = [u8x16_splat(0); 4];
        let around: [_; 4] = std::array::from_fn(|r| around(r, early, late, neg));
        let rows: [_; 4] = std::array::from_fn(|r| match r < n && code[r] != 0 {
            true => zero_coding(&tab, &around[r].0, d[r]),
            false => none,
        });
        let signs: [_; 4] = std::array::from_fn(|r| match r < n && sgn[r] != 0 {
            true => sign_coding(&sc, &around[r].1, neg[r + 1], raw),
            false => none,
        });
        for q in 0..4 {
            let cut = |m: u64| (m >> (16 * q)) as u16;
            let (mut z, mut g, mut any) = (none, none, false);
            for r in 0..n {
                if cut(code[r]) != 0 {
                    z[r] = rows[r][q];
                }
                if cut(sgn[r]) != 0 {
                    any = true;
                    g[r] = signs[r][q];
                }
            }
            // SAFETY: every store is of 64 bytes from `64 q`, below 256.
            unsafe {
                weave(z, b.z[64 * q..64 * q + 64].as_mut_ptr());
                if any {
                    weave(g, b.g[64 * q..64 * q + 64].as_mut_ptr());
                }
            }
        }
    }

    /// [`super::floats`] four samples at a time; `None` if a magnitude is not a number or does
    /// not fit 31 bits.
    ///
    /// # Safety
    ///
    /// On an Intel processor, one with SSE4.1 and SSSE3.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "sse4.1,ssse3"))]
    pub(super) unsafe fn floats(
        values: &[f32],
        inv: f64,
        mag: &mut [u32],
        neg: &mut [u8],
        mut frac: Option<&mut [u8]>,
    ) -> Option<u32> {
        let n = values.len() / 4 * 4;
        assert!(mag.len() >= n && neg.len() >= n && frac.as_ref().is_none_or(|f| f.len() >= n));
        let (scale, big, unit) = (
            f64x2_splat(inv),
            f64x2_splat(2147483648.0),
            f64x2_splat(256.0),
        );
        let zero = u32x4_splat(0);
        let (mut or, mut fits) = (zero, u32x4_splat(!0));
        // Four lanes below 256 as four bytes.
        let bytes = |x: v128| first(u8x16_narrow_i16x8(u16x8_narrow_i32x4(x, x), x));
        for i in (0..n).step_by(4) {
            // SAFETY: i + 4 <= n, and `values`, `mag`, `neg` and `frac` hold at least n.
            unsafe {
                let v = v128_load(values.as_ptr().add(i).cast());
                let x = f32x4_abs(v);
                let a = [
                    f64x2_mul(f64x2_promote_low_f32x4(x), scale),
                    f64x2_mul(f64x2_promote_low_f32x4(high_half(x)), scale),
                ];
                fits = v128_and(fits, v128_and(f64x2_lt(a[0], big), f64x2_lt(a[1], big)));
                let m = [
                    i32x4_trunc_sat_f64x2_zero(a[0]),
                    i32x4_trunc_sat_f64x2_zero(a[1]),
                ];
                if let Some(frac) = frac.as_deref_mut() {
                    let f = |a: v128, m: v128| {
                        let part = f64x2_sub(a, f64x2_convert_low_i32x4(m));
                        i32x4_trunc_sat_f64x2_zero(f64x2_mul(part, unit))
                    };
                    let f = bytes(join_low(f(a[0], m[0]), f(a[1], m[1])));
                    frac.as_mut_ptr().add(i).cast::<u32>().write_unaligned(f);
                }
                let m = join_low(m[0], m[1]);
                let s = bytes(u32x4_shr(f32x4_lt(v, zero), 31));
                v128_store(mag.as_mut_ptr().add(i).cast(), m);
                neg.as_mut_ptr().add(i).cast::<u32>().write_unaligned(s);
                or = v128_or(or, m);
            }
        }
        if halves(fits) != [!0; 2] {
            return None;
        }
        let [a, b] = halves(or);
        let mut max = (a | a >> 32 | b | b >> 32) as u32;
        for i in n..values.len() {
            let a = (values[i] as f64).abs() * inv;
            let m = a as u32;
            (mag[i], neg[i]) = (m, (values[i] < 0.0) as u8);
            if let Some(frac) = frac.as_deref_mut() {
                frac[i] = super::fraction(a, m);
            }
            max |= m;
        }
        Some(max)
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Bytes, SC25, ZC45, around};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn ints(values: &[i32], mag: &mut [u32], neg: &mut [u8]) -> u32 {
        let n = values.len() / 8 * 8;
        assert!(mag.len() >= values.len() && neg.len() >= values.len());
        let mut or = _mm256_setzero_si256();
        let zero = _mm256_setzero_si256();
        // SAFETY: slices hold at least `values.len()`.
        unsafe {
            for i in (0..n).step_by(8) {
                let v = _mm256_loadu_si256(values.as_ptr().add(i).cast());
                let m = _mm256_abs_epi32(v);
                _mm256_storeu_si256(mag.as_mut_ptr().add(i).cast(), m);
                or = _mm256_or_si256(or, m);
                let s = _mm256_srli_epi32::<31>(v);
                let s16 = _mm256_packus_epi32(s, zero);
                let s16 = _mm256_permute4x64_epi64::<0xD8>(s16);
                let s8 = _mm_packus_epi16(_mm256_castsi256_si128(s16), _mm_setzero_si128());
                _mm_storel_epi64(neg.as_mut_ptr().add(i).cast(), s8);
            }
        }
        let mut l = [0u32; 8];
        // SAFETY: `l` holds 8 words.
        unsafe { _mm256_storeu_si256(l.as_mut_ptr().cast(), or) };
        let mut max = l.into_iter().fold(0u32, |a, b| a | b);
        for i in n..values.len() {
            let v = values[i];
            let m = v.unsigned_abs();
            mag[i] = m;
            neg[i] = (v < 0) as u8;
            max |= m;
        }
        max
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn shorts(values: &[i16], mag: &mut [u32], neg: &mut [u8]) -> u32 {
        let n = values.len() / 8 * 8;
        assert!(mag.len() >= values.len() && neg.len() >= values.len());
        let mut or = _mm_setzero_si128();
        // SAFETY: slices hold at least `values.len()`.
        unsafe {
            for i in (0..n).step_by(8) {
                let v = _mm_loadu_si128(values.as_ptr().add(i).cast());
                let a = _mm_abs_epi16(v);
                or = _mm_or_si128(or, a);
                _mm256_storeu_si256(mag.as_mut_ptr().add(i).cast(), _mm256_cvtepu16_epi32(a));
                let s = _mm_srli_epi16::<15>(v);
                let s8 = _mm_packus_epi16(s, _mm_setzero_si128());
                _mm_storel_epi64(neg.as_mut_ptr().add(i).cast(), s8);
            }
        }
        let mut l = [0u16; 8];
        // SAFETY: `l` holds 8 shorts.
        unsafe { _mm_storeu_si128(l.as_mut_ptr().cast(), or) };
        let mut max = u32::from(l.into_iter().fold(0u16, |a, b| a | b));
        for i in n..values.len() {
            let v = values[i];
            let m = u32::from(v.unsigned_abs());
            mag[i] = m;
            neg[i] = (v < 0) as u8;
            max |= m;
        }
        max
    }

    /// 0xFF in byte `i` where bit `i` of `m` is set.
    #[target_feature(enable = "avx2")]
    fn expand(m: u32) -> __m256i {
        let pick = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
        let v = _mm256_shuffle_epi8(_mm256_set1_epi32(m as i32), pick);
        _mm256_cmpeq_epi8(_mm256_and_si256(v, bits), bits)
    }

    #[target_feature(enable = "avx2")]
    fn weight(m: u32, w: i8) -> __m256i {
        _mm256_and_si256(expand(m), _mm256_set1_epi8(w))
    }

    /// Bytes of `t` at indices below `16 n`.
    #[target_feature(enable = "avx2")]
    fn lookup(t: &[u8; 64], i: __m256i, n: usize) -> __m256i {
        let lo = _mm256_and_si256(i, _mm256_set1_epi8(15));
        let hi = _mm256_and_si256(_mm256_srli_epi16(i, 4), _mm256_set1_epi8(15));
        let table = |k: usize| {
            // SAFETY: t holds 64 bytes and k < n <= 3.
            let v = unsafe { _mm_loadu_si128(t.as_ptr().add(16 * k).cast()) };
            _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(v), lo)
        };
        let mut r = table(0);
        for k in 1..n {
            let at = _mm256_cmpeq_epi8(hi, _mm256_set1_epi8(k as i8));
            r = _mm256_blendv_epi8(r, table(k), at);
        }
        r
    }

    /// Stores four rows of 32 bytes column by column, byte `4 x + r`.
    #[target_feature(enable = "avx2")]
    fn columns(v: [__m256i; 4], out: &mut [u8]) {
        let a = _mm256_unpacklo_epi8(v[0], v[1]);
        let b = _mm256_unpackhi_epi8(v[0], v[1]);
        let c = _mm256_unpacklo_epi8(v[2], v[3]);
        let d = _mm256_unpackhi_epi8(v[2], v[3]);
        let e = [
            _mm256_unpacklo_epi16(a, c),
            _mm256_unpackhi_epi16(a, c),
            _mm256_unpacklo_epi16(b, d),
            _mm256_unpackhi_epi16(b, d),
        ];
        let o = [
            _mm256_permute2x128_si256::<0x20>(e[0], e[1]),
            _mm256_permute2x128_si256::<0x20>(e[2], e[3]),
            _mm256_permute2x128_si256::<0x31>(e[0], e[1]),
            _mm256_permute2x128_si256::<0x31>(e[2], e[3]),
        ];
        let out = &mut out[..128];
        for (j, v) in o.into_iter().enumerate() {
            // SAFETY: out was cut to 128 bytes and 32 j + 32 <= 128.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(32 * j).cast(), v) };
        }
    }

    /// [`super::Rows::contexts`] on 32 columns at a time.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub(super) fn contexts(
        b: &mut Bytes,
        o: usize,
        n: usize,
        early: &[u64; 6],
        late: &[u64; 6],
        neg: &[u64; 6],
        code: &[u64; 4],
        d: &[u64; 4],
        sgn: &[u64; 4],
        raw: bool,
    ) {
        for half in 0..2 {
            let cut = |m: u64| (m >> (32 * half)) as u32;
            let mut z = [_mm256_setzero_si256(); 4];
            let mut g = z;
            let mut signs = false;
            for r in 0..n {
                let (nb, sv) = around(r, early, late, neg);
                if cut(code[r]) != 0 {
                    let mut i = _mm256_setzero_si256();
                    for (&m, w) in nb.iter().zip([1, 5, 1, 15, 15, 1, 5, 1]) {
                        i = _mm256_add_epi8(i, weight(cut(m), w));
                    }
                    let c = lookup(&ZC45[o], i, 3);
                    z[r] = _mm256_or_si256(c, weight(cut(d[r]), -128));
                }
                if cut(sgn[r]) != 0 {
                    signs = true;
                    let s = weight(cut(neg[r + 1]), -128);
                    g[r] = if raw {
                        s
                    } else {
                        let mut i = _mm256_set1_epi8(12);
                        for (k, step) in [(0, 5), (2, 5), (4, 1), (6, 1)] {
                            let (v, n) = (cut(sv[k]), cut(sv[k + 1]));
                            i = _mm256_add_epi8(i, weight(v & !n, step));
                            i = _mm256_sub_epi8(i, weight(v & n, step));
                        }
                        _mm256_xor_si256(lookup(&SC25, i, 2), s)
                    };
                }
            }
            columns(z, &mut b.z[128 * half..]);
            if signs {
                columns(g, &mut b.g[128 * half..]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{Bytes, CX_RUN, CX_UNIFORM, SC25, ZC45, around};
    use std::arch::x86_64::*;

    /// Magnitudes and signs of 16-bit samples on AVX-512; returns OR of magnitudes.
    #[target_feature(enable = "avx512bw,avx512vl")]
    pub(super) unsafe fn shorts(values: &[i16], mag: &mut [u32], neg: &mut [u8]) -> u32 {
        let zero = _mm512_setzero_si512();
        let ones = _mm256_set1_epi8(1);
        let mut max = zero;
        let n = values.len().min(mag.len()).min(neg.len());
        let chunks = n / 32;
        for i in 0..chunks {
            let off = 32 * i;
            // SAFETY: `off + 32 <= n <= values/mag/neg len()`.
            unsafe {
                let v = _mm512_loadu_si512(values.as_ptr().add(off).cast());
                let a = _mm512_abs_epi16(v);
                let lo = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(a));
                let hi = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(a));
                _mm512_storeu_si512(mag.as_mut_ptr().add(off).cast(), lo);
                _mm512_storeu_si512(mag.as_mut_ptr().add(off + 16).cast(), hi);
                max = _mm512_or_si512(max, _mm512_or_si512(lo, hi));
                let sign = _mm512_cmpgt_epi16_mask(zero, v);
                let n8 = _mm256_maskz_mov_epi8(sign, ones);
                _mm256_storeu_si256(neg.as_mut_ptr().add(off).cast(), n8);
            }
        }
        let mut buf = [0u32; 16];
        // SAFETY: `buf` holds 16 words.
        unsafe { _mm512_storeu_si512(buf.as_mut_ptr().cast(), max) };
        let mut top = buf.into_iter().fold(0u32, |a, b| a | b);
        for i in 32 * chunks..n {
            let v = values[i];
            let m = u32::from(v.unsigned_abs());
            mag[i] = m;
            neg[i] = (v < 0) as u8;
            top |= m;
        }
        top
    }

    /// Bit-planes `lo..top` of a row of 64 samples into `bit[p * h]`, and its sign mask.
    #[target_feature(enable = "avx512bw,avx512vbmi")]
    pub(super) fn planes(
        row: &[u32; 64],
        neg: &[u8; 64],
        lo: usize,
        top: usize,
        bit: &mut [u64],
        h: usize,
        sign: &mut u64,
    ) {
        let one = _mm512_set1_epi8(1);
        // SAFETY: neg holds 64 bytes.
        *sign = _mm512_test_epi8_mask(unsafe { _mm512_loadu_si512(neg.as_ptr().cast()) }, one);
        let v: [__m512i; 4] =
            // SAFETY: row holds 64 words and 16 i + 16 <= 64.
            std::array::from_fn(|i| unsafe { _mm512_loadu_si512(row.as_ptr().add(16 * i).cast()) });
        for j in lo / 8..top.div_ceil(8) {
            let c = _mm512_set1_epi32(8 * j as i32);
            let b = v.map(|v| _mm512_cvtepi32_epi8(_mm512_srlv_epi32(v, c)));
            let lo2 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b[0]), b[1]);
            let hi2 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b[2]), b[3]);
            let bytes = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo2), hi2);
            for p in (8 * j).max(lo)..(8 * j + 8).min(top) {
                let m = _mm512_set1_epi8((1u8 << (p - 8 * j)) as i8);
                bit[p * h] = _mm512_test_epi8_mask(bytes, m);
            }
        }
    }

    /// [`super::group`] by byte compression; `None` when a run mode column turns significant
    /// in its first row, which has no free byte for the run decisions.
    #[target_feature(enable = "avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    pub(super) fn group(
        out: &mut [u8],
        z: &[u8],
        g: &[u8],
        lone: u64,
        s: u64,
        at: u64,
    ) -> Option<usize> {
        const ONES: u64 = 0x1111_1111_1111_1111;
        let nib = |m: u64| m | m << 1 | m << 2 | m << 3;
        let col = |m: u64| (m | m >> 1 | m >> 2 | m >> 3) & ONES;
        let above = |m: u64| m << 1 & (ONES * 14) | m << 2 & (ONES * 12) | m << 3 & (ONES * 8);
        let hit = col(s) & at;
        let hs = s & nib(hit);
        let first = hs & !above(hs);
        if first & at != 0 {
            return None;
        }
        let rest = above(first) & nib(hit);
        let (u1, u0) = (col(first & (ONES * 12)), col(first & (ONES * 10)));
        let zsel = lone | at | rest | hit << 1;
        let gsel = lone & s | hit | first | rest & s;
        let flip = _mm512_set1_epi8(-128);
        // SAFETY: z holds 64 bytes.
        let mut zv = unsafe { _mm512_loadu_si512(z.as_ptr().cast()) };
        // SAFETY: g holds 64 bytes.
        let mut gv = unsafe { _mm512_loadu_si512(g.as_ptr().cast()) };
        zv = _mm512_mask_mov_epi8(zv, at, _mm512_set1_epi8(CX_RUN as i8));
        zv = _mm512_mask_add_epi8(zv, hit, zv, flip);
        let uniform = _mm512_set1_epi8(CX_UNIFORM as i8);
        gv = _mm512_mask_mov_epi8(gv, hit, uniform);
        gv = _mm512_mask_add_epi8(gv, u1, gv, flip);
        zv = _mm512_mask_mov_epi8(zv, hit << 1, uniform);
        zv = _mm512_mask_add_epi8(zv, u0 << 1, zv, flip);
        let lo = _mm512_unpacklo_epi8(zv, gv);
        let hi = _mm512_unpackhi_epi8(zv, gv);
        let a = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), hi);
        let b = _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), hi);
        let pair = |z: u64, g: u64| _pdep_u64(z, ONES * 5) | _pdep_u64(g, ONES * 10);
        let ka = pair(zsel & 0xFFFF_FFFF, gsel & 0xFFFF_FFFF);
        let kb = pair(zsel >> 32, gsel >> 32);
        let n = ka.count_ones() as usize;
        // SAFETY: out holds 128 bytes: the stores cover 0..64 and n..n + 64 with n <= 64.
        unsafe {
            _mm512_storeu_si512(out.as_mut_ptr().cast(), _mm512_maskz_compress_epi8(ka, a));
            let at = out.as_mut_ptr().add(n);
            _mm512_storeu_si512(at.cast(), _mm512_maskz_compress_epi8(kb, b));
        }
        Some(n + kb.count_ones() as usize)
    }

    /// [`super::floats`] eight samples at a time; `None` if a magnitude is not a number or
    /// does not fit 32 bits.
    #[target_feature(enable = "avx512bw,avx512vl")]
    pub(super) fn floats(
        values: &[f32],
        inv: f64,
        mag: &mut [u32],
        neg: &mut [u8],
        mut frac: Option<&mut [u8]>,
    ) -> Option<u32> {
        let (scale, big, unit) = (
            _mm512_set1_pd(inv),
            _mm512_set1_pd(4294967296.0),
            _mm512_set1_pd(256.0),
        );
        let one = _mm_set1_epi8(1);
        let mut or = _mm256_setzero_si256();
        let n = values.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            // SAFETY: i + 8 <= n <= values.len().
            let v = unsafe { _mm256_loadu_ps(values.as_ptr().add(i)) };
            let a = _mm512_mul_pd(_mm512_abs_pd(_mm512_cvtps_pd(v)), scale);
            if _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, big) != 0xFF {
                return None;
            }
            let m = _mm512_cvttpd_epu32(a);
            if let Some(frac) = frac.as_deref_mut() {
                let f = _mm512_mul_pd(_mm512_sub_pd(a, _mm512_cvtepu32_pd(m)), unit);
                let f = _mm256_cvtepi32_epi8(_mm512_cvttpd_epi32(f));
                // SAFETY: frac is as long as values and i + 8 <= n.
                unsafe { _mm_storel_epi64(frac.as_mut_ptr().add(i).cast(), f) };
            }
            let below = _mm256_cmp_ps_mask::<_CMP_LT_OQ>(v, _mm256_setzero_ps());
            let s = _mm_maskz_mov_epi8(u16::from(below), one);
            // SAFETY: mag and neg are as long as values and i + 8 <= n.
            unsafe {
                _mm256_storeu_si256(mag.as_mut_ptr().add(i).cast(), m);
                _mm_storel_epi64(neg.as_mut_ptr().add(i).cast(), s);
            }
            or = _mm256_or_si256(or, m);
        }
        let mut lanes = [0u32; 8];
        // SAFETY: lanes holds 32 bytes.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), or) };
        let mut max = lanes.iter().fold(0, |a, &b| a | b);
        for i in n..values.len() {
            let a = (values[i] as f64).abs() * inv;
            if a.is_nan() || a >= 4294967296.0 {
                return None;
            }
            let m = a as u32;
            (mag[i], neg[i]) = (m, (values[i] < 0.0) as u8);
            if let Some(frac) = frac.as_deref_mut() {
                frac[i] = super::fraction(a, m);
            }
            max |= m;
        }
        Some(max)
    }

    #[target_feature(enable = "avx512bw,avx512vbmi")]
    fn zc(tab: __m512i, d: u64, nb: &[u64; 8]) -> __m512i {
        let (one, five, fifteen) = (
            _mm512_set1_epi8(1),
            _mm512_set1_epi8(5),
            _mm512_set1_epi8(15),
        );
        let mut i = _mm512_maskz_mov_epi8(nb[0], one);
        i = _mm512_mask_add_epi8(i, nb[2], i, one);
        i = _mm512_mask_add_epi8(i, nb[5], i, one);
        i = _mm512_mask_add_epi8(i, nb[7], i, one);
        i = _mm512_mask_add_epi8(i, nb[1], i, five);
        i = _mm512_mask_add_epi8(i, nb[6], i, five);
        i = _mm512_mask_add_epi8(i, nb[3], i, fifteen);
        i = _mm512_mask_add_epi8(i, nb[4], i, fifteen);
        let c = _mm512_permutexvar_epi8(i, tab);
        _mm512_mask_add_epi8(c, d, c, _mm512_set1_epi8(-128))
    }

    #[target_feature(enable = "avx512bw,avx512vbmi")]
    fn sc(tab: __m512i, neg: u64, raw: bool, sv: &[u64; 8]) -> __m512i {
        let flip = _mm512_set1_epi8(-128);
        if raw {
            return _mm512_maskz_mov_epi8(neg, flip);
        }
        let mut i = _mm512_set1_epi8(12);
        for (k, step) in [(0, 5), (2, 5), (4, 1), (6, 1)] {
            let v = _mm512_set1_epi8(step);
            let (s, n) = (sv[k], sv[k + 1]);
            i = _mm512_mask_add_epi8(i, s & !n, i, v);
            i = _mm512_mask_sub_epi8(i, s & n, i, v);
        }
        let c = _mm512_permutexvar_epi8(i, tab);
        _mm512_mask_add_epi8(c, neg, c, flip)
    }

    /// Stores four rows of bytes column by column, byte `4 x + r`.
    #[target_feature(enable = "avx512bw,avx512vbmi")]
    fn columns(v: [__m512i; 4], out: &mut [u8; 256]) {
        let a = _mm512_unpacklo_epi8(v[0], v[1]);
        let b = _mm512_unpackhi_epi8(v[0], v[1]);
        let c = _mm512_unpacklo_epi8(v[2], v[3]);
        let d = _mm512_unpackhi_epi8(v[2], v[3]);
        let e = [
            _mm512_unpacklo_epi16(a, c),
            _mm512_unpackhi_epi16(a, c),
            _mm512_unpacklo_epi16(b, d),
            _mm512_unpackhi_epi16(b, d),
        ];
        let f0 = _mm512_shuffle_i64x2::<0x44>(e[0], e[1]);
        let f1 = _mm512_shuffle_i64x2::<0xEE>(e[0], e[1]);
        let f2 = _mm512_shuffle_i64x2::<0x44>(e[2], e[3]);
        let f3 = _mm512_shuffle_i64x2::<0xEE>(e[2], e[3]);
        let o = [
            _mm512_shuffle_i64x2::<0x88>(f0, f2),
            _mm512_shuffle_i64x2::<0xDD>(f0, f2),
            _mm512_shuffle_i64x2::<0x88>(f1, f3),
            _mm512_shuffle_i64x2::<0xDD>(f1, f3),
        ];
        for (j, v) in o.into_iter().enumerate() {
            // SAFETY: out holds 256 bytes and 64 j + 64 <= 256.
            unsafe { _mm512_storeu_si512(out.as_mut_ptr().add(64 * j).cast(), v) };
        }
    }

    /// [`super::Rows::contexts`] on 64 columns at once.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512bw,avx512vbmi")]
    pub(super) fn contexts(
        b: &mut Bytes,
        o: usize,
        n: usize,
        early: &[u64; 6],
        late: &[u64; 6],
        neg: &[u64; 6],
        code: &[u64; 4],
        d: &[u64; 4],
        sgn: &[u64; 4],
        raw: bool,
    ) {
        // SAFETY: each orientation's table holds 64 bytes.
        let zt = unsafe { _mm512_loadu_si512(ZC45[o].as_ptr().cast()) };
        // SAFETY: SC25 holds 64 bytes.
        let st = unsafe { _mm512_loadu_si512(SC25.as_ptr().cast()) };
        let mut z = [_mm512_setzero_si512(); 4];
        let mut g = z;
        for r in 0..n {
            let (nb, sv) = around(r, early, late, neg);
            if code[r] != 0 {
                z[r] = zc(zt, d[r], &nb);
            }
            if sgn[r] != 0 {
                g[r] = sc(st, neg[r + 1], raw, &sv);
            }
        }
        columns(z, &mut b.z);
        if sgn.iter().any(|&s| s != 0) {
            columns(g, &mut b.g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::t1::{BlockResult, decode_block};
    use crate::decode::t2::Segment;

    fn segments_for(style: BlockStyle, cb: &CodedBlock, passes: usize) -> Vec<Segment> {
        let mut out: Vec<Segment> = Vec::new();
        let mut start = 0usize;
        for p in 0..passes {
            let s = segment_index_from(style, 10, p as u32);
            while out.len() <= s {
                out.push(Segment::default());
            }
            let end = cb.passes[p].rate as usize;
            out[s].passes += 1;
            out[s].data.extend_from_slice(&cb.data[start..end]);
            start = end;
        }
        out
    }

    fn src(values: &[i32], stride: usize) -> Src<'_> {
        Src::Int { values, stride }
    }

    fn noise(w: usize, h: usize) -> Vec<i32> {
        let mut seed = 7u32;
        (0..w * h)
            .map(|i| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                let v = ((seed >> 16) % 2000) as i32 - 1000;
                if i % 5 == 0 { 0 } else { v >> (i % 7) }
            })
            .collect()
    }

    fn assert_prefix(values: &[i32], r: &BlockResult, what: &str) {
        for (k, v) in values.iter().enumerate() {
            let m = v.unsigned_abs();
            let got = r.magnitude[k];
            if got != 0 {
                let low = r.low_plane[k] as u32;
                assert_eq!(got, ((m >> low) << low) as u64, "{what} sample {k}");
                assert_eq!(r.negative[k], *v < 0, "{what} sample {k}");
            }
        }
    }

    /// A decision list with its repeat tokens written out.
    fn spelled(dec: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < dec.len() {
            match dec[i] & REPEAT {
                0 => out.push(dec[i]),
                _ => {
                    out.resize(out.len() + dec[i + 1] as usize, dec[i] & !REPEAT);
                    i += 1;
                }
            }
            i += 1;
        }
        out
    }

    #[test]
    fn row_masks_match_the_flag_scan() {
        let orientations = [
            Orientation::Ll,
            Orientation::Hl,
            Orientation::Lh,
            Orientation::Hh,
        ];
        for (w, h) in [(64, 64), (17, 13), (64, 5), (3, 64), (33, 9), (1, 1)] {
            let values = noise(w, h);
            let n = w * h.div_ceil(4) * 4;
            let (mut mag, mut neg) = (vec![0; n], vec![0; n]);
            for (k, v) in values.iter().enumerate() {
                let i = (k / w / 4) * w * 4 + k / w % 4 + 4 * (k % w);
                (mag[i], neg[i]) = (v.unsigned_abs(), (*v < 0) as u8);
            }
            let frac = vec![0; n];
            for (o, unit) in orientations
                .into_iter()
                .flat_map(|o| [(o, 0), (o, 1), (o, 2)])
            {
                for style in [BlockStyle(0), BlockStyle(0x08)] {
                    let input = Input {
                        width: w,
                        height: h,
                        src: src(&values, w),
                        orientation: o,
                        style,
                        first: 10,
                        stop: Some(0.0),
                        limit: u32::MAX,
                    };
                    let mut b = Block::default();
                    if !b.start(&input) {
                        continue;
                    }
                    #[cfg(target_arch = "x86_64")]
                    if unit < 2 {
                        let (top, causal) = (b.out.planes, style.vertical_causal());
                        let rows = &mut b.rows;
                        rows.vbmi = false;
                        rows.avx2 &= unit == 1;
                        rows.reset(w, h, o, causal, &b.mag, &b.neg, top, 0);
                    }
                    let _ = unit;
                    let mut flags = Flags::default();
                    flags.reset(w, h, o, style.vertical_causal());
                    for k in 0..b.total {
                        (b.kind, b.plane) = if k == 0 {
                            (2, b.out.planes - 1)
                        } else {
                            ((k - 1) % 3, b.out.planes - 2 - (k - 1) / 3)
                        };
                        let (mut got, mut want) = (Vec::new(), Vec::new());
                        let d = b.pass(false, &mut got);
                        let mut e = Enc {
                            sink: &mut want,
                            mag: &mag,
                            neg: &neg,
                            frac: &frac,
                            rated: true,
                            reversible: true,
                            dist: 0.0,
                            recon: false,
                        };
                        match b.kind {
                            0 => flags.significance(&mut e, b.plane),
                            1 => flags.refinement(&mut e, b.plane),
                            _ => flags.cleanup(&mut e, b.plane),
                        }
                        let at = format!("{w}x{h} {o:?} {:#x} unit {unit} pass {k}", style.0);
                        assert_eq!(d, e.dist, "{at}");
                        assert_eq!(spelled(&got), want, "{at}");
                    }
                }
            }
        }
    }

    #[test]
    fn deep_lossy_passes_add_up_to_the_error_removed() {
        let mut seed = 7u32;
        for (w, h) in [(64, 64), (90, 20)] {
            let values: Vec<f32> = (0..w * h)
                .map(|_| {
                    seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                    let v = (seed >> 8) as f32 / 2048.0 * if seed & 1 == 0 { 1.0 } else { -0.3 };
                    if seed.is_multiple_of(5) {
                        v
                    } else {
                        v / 4096.0
                    }
                })
                .collect();
            let input = Input {
                width: w,
                height: h,
                src: Src::Float {
                    values: &values,
                    stride: w,
                    inv: 1.0,
                },
                orientation: Orientation::Hl,
                style: BlockStyle(0),
                first: 0,
                stop: Some(0.0),
                limit: u32::MAX,
            };
            let b = encode_blocks(&[input]).pop().expect("one block");
            assert!(b.planes > 12 && b.passes.len() == 3 * b.planes as usize - 2);
            let removed: f64 = values
                .iter()
                .map(|v| {
                    let a = v.abs() as f64;
                    let m = a as u32;
                    let x = m as f64 + fraction(a, m) as f64 / 256.0;
                    if m == 0 {
                        0.0
                    } else {
                        x * x - (x - m as f64 - 0.5).powi(2)
                    }
                })
                .sum();
            let d: Vec<f64> = b.passes.iter().map(|p| p.dist).collect();
            assert!(d.windows(2).all(|p| p[1] >= p[0]), "{w}x{h}");
            let last = *d.last().expect("passes");
            assert!(
                (last - removed).abs() <= removed * 1e-12,
                "{w}x{h} {last} {removed}"
            );
        }
    }

    #[test]
    fn early_stop_codes_a_decodable_prefix() {
        let (w, h) = (32, 32);
        let values = noise(w, h);
        for mode in [0, 0x01, 0x04, 0x05, 0x10, 0x14, 0x20] {
            let style = BlockStyle(mode);
            let o = Orientation::Hh;
            let full = encode_block(w, h, src(&values, w), o, style, 10, Some(0.0), u32::MAX);
            let cut = encode_block(w, h, src(&values, w), o, style, 10, Some(1e3), u32::MAX);
            assert!(cut.truncated() && !full.truncated(), "mode {mode}");
            for (a, b) in cut.passes.iter().zip(&full.passes) {
                assert_eq!(a.dist, b.dist, "mode {mode}");
            }
            let n = cut.passes.len();
            let r = decode_block(w, h, o, style, cut.planes, &segments_for(style, &cut, n));
            assert_prefix(&values, &r, &format!("mode {mode}"));
        }
    }

    #[test]
    fn limit_caps_coded_passes() {
        let (w, h) = (32, 32);
        let values = noise(w, h);
        let o = Orientation::Hl;
        for mode in [0, 0x04, 0x01] {
            let style = BlockStyle(mode);
            let full = encode_block(w, h, src(&values, w), o, style, 10, None, u32::MAX);
            for limit in [0, 1, 2, 5] {
                let cb = encode_block(w, h, src(&values, w), o, style, 10, None, limit);
                assert_eq!(cb.planes, full.planes, "mode {mode} limit {limit}");
                assert_eq!(cb.passes.len(), limit as usize, "mode {mode} limit {limit}");
            }
        }
    }

    #[test]
    fn batches_match_single_blocks() {
        let blocks: Vec<Vec<i32>> = (0..7).map(|k| noise(16 + k, 24 - k)).collect();
        for mode in [0, 0x01, 0x02, 0x04, 0x10, 0x20, 0x3F] {
            let style = BlockStyle(mode);
            let inputs: Vec<Input> = blocks
                .iter()
                .enumerate()
                .map(|(k, v)| Input {
                    width: 16 + k,
                    height: 24 - k,
                    src: src(v, 16 + k),
                    orientation: Orientation::Lh,
                    style,
                    first: 10,
                    stop: [None, Some(0.0), Some(3e2)][k % 3],
                    limit: [u32::MAX, 4][k % 2],
                })
                .collect();
            let batch = encode_blocks(&inputs);
            for (i, b) in inputs.iter().zip(&batch) {
                let one = encode_blocks(std::slice::from_ref(i)).remove(0);
                assert_eq!(one.data, b.data, "mode {mode}");
                assert_eq!(one.passes.len(), b.passes.len(), "mode {mode}");
            }
        }
    }

    #[test]
    fn blocks_round_trip_in_every_mode() {
        let (w, h) = (17, 13);
        let values = noise(w, h);
        for mode in 0..64u8 {
            let style = BlockStyle(mode);
            for o in [
                Orientation::Ll,
                Orientation::Hl,
                Orientation::Lh,
                Orientation::Hh,
            ] {
                let cb = encode_block(w, h, src(&values, w), o, style, 10, Some(0.0), u32::MAX);
                let n = cb.passes.len();
                for passes in [n, n / 2, 1] {
                    let segs = segments_for(style, &cb, passes);
                    let r = decode_block(w, h, o, style, cb.planes, &segs);
                    if passes == n {
                        let all = values.iter().map(|v| v.unsigned_abs() as u64);
                        assert!(r.magnitude.iter().copied().eq(all), "mode {mode}");
                    }
                    assert_prefix(&values, &r, &format!("mode {mode}"));
                }
            }
        }
    }

    #[test]
    fn floats_match_one_at_a_time() {
        let mut seed = 7u32;
        let v: Vec<f32> = (0..200)
            .map(|i| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                match i % 50 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => -0.001,
                    // Past what any kernel takes, and not a number.
                    3 if i > 100 => 3e12,
                    4 if i > 150 => f32::NAN,
                    _ => ((seed >> 8) % 20001) as f32 * 0.37 - 3700.0,
                }
            })
            .collect();
        for inv in [1.0, 0.25, 3.7, 1e-3] {
            for n in [0, 3, 4, 17, 64, 120, 200] {
                let v = &v[..n];
                let a: Vec<f64> = v.iter().map(|&x| (x as f64).abs() * inv).collect();
                let want: Vec<u32> = a.iter().map(|&a| a as u32).collect();
                let sign: Vec<u8> = v.iter().map(|&x| (x < 0.0) as u8).collect();
                let part: Vec<u8> = a.iter().zip(&want).map(|(&a, &m)| fraction(a, m)).collect();
                for rated in [false, true] {
                    let (mut mag, mut neg, mut frac) = (vec![9; n], vec![9; n], vec![9; n]);
                    let max = floats(v, inv, &mut mag, &mut neg, rated.then_some(&mut frac[..]));
                    assert_eq!(max, want.iter().fold(0, |a, &b| a | b), "{inv} {n}");
                    assert_eq!((&mag, &neg), (&want, &sign), "{inv} {n}");
                    if rated {
                        assert_eq!(frac, part, "{inv} {n}");
                    }
                }
            }
        }
    }
}
