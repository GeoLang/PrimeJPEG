//! Cleanup decoding of HT code-blocks on AVX2 with BMI2, on Arm by the kernels in `arm`, and
//! in WebAssembly and on Intel processors without AVX2 by those in `plain`.
//!
//! Two code-blocks are decoded at a time. Their context codewords are read a quad pair of
//! each in turn, so the two dependency chains (a codeword's length places the next) overlap;
//! each block keeps its own place, and one that ends a row or the block moves on without
//! the other. A quad row at a time, the walk leaves table entries and raw prefix bits in a
//! small fixed row, and the sample kernel turns that row into two rows of 16-bit samples:
//! residuals and exponent bounds in vectors, then one bit deposit per four or eight samples.
//! Runs of quads with no context and no MEL event are stepped over whole.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::cell::RefCell;
use std::mem::offset_of;

use super::{Block, Decoded, Mel, With, pack_backward, pack_forward, plan};
use super::{PAD, TABLES};

#[cfg(target_arch = "aarch64")]
mod arm;
mod deal;
#[cfg(any(target_arch = "wasm32", target_arch = "x86_64"))]
mod plain;
#[macro_use]
mod walk;
#[cfg(target_arch = "aarch64")]
pub(super) use arm::{available, signed};
#[cfg(target_arch = "aarch64")]
use arm::{bump, contexts, row_begin, samples};
#[cfg(not(target_arch = "x86_64"))]
use deal::{dep, events_used, group};
#[cfg(target_arch = "wasm32")]
pub(super) use plain::available;
#[cfg(target_arch = "wasm32")]
use plain::{bump, contexts, row_begin, samples};

/// Quads in the widest row taken; wider code-blocks go the general way.
const QM: usize = 512;

/// A context codeword table with the MEL event in its index: bits 0..7 the stream, 7..11
/// the context, 11 the event. An entry has the codeword's length in bits 0..3, bit 6 set
/// when a residual follows, the next quad's share of its context in 7..11, bit 14 set when
/// the event was used, bit 15 when more than one sample is significant, bit 16 when any is,
/// rho in 20..24, e1 in 24..28 and ek in 28..32.
const fn fold(src: &[u32; 2048]) -> [u32; 4096] {
    let mut out = [0u32; 4096];
    let mut i = 0;
    while i < 4096 {
        let old = src[i & 2047];
        let rho = old >> 20 & 15;
        let mut e = old & 0x787 | (old >> 16 & 1) << 6 | old & 0xFFF0_0000;
        if rho & rho.wrapping_sub(1) != 0 {
            e |= 1 << 15;
        }
        if rho != 0 {
            e |= 1 << 16;
        }
        if i >> 7 & 15 == 0 {
            e = if i >> 11 == 1 { e | 1 << 14 } else { 1 << 14 };
        }
        out[i] = e;
        i += 1;
    }
    out
}

static FOLD: [[u32; 4096]; 2] = [fold(&TABLES[0]), fold(&TABLES[1])];

/// Residual prefixes of a quad pair by six stream bits, bit 6 set when the first quad has a
/// residual and bit 7 when the second has; entries from 256 serve a first-row pair whose
/// MEL event was 0. Byte 0 of an entry is the stream bits used. Its low half describes the
/// first quad's residual and its high half the second's: byte 1 the shift to the suffix,
/// byte 2 the suffix mask, byte 3 the value before the suffix.
static PREFIX: [u64; 5 * 64] = {
    const fn prefix(b: usize) -> (usize, usize) {
        match b & 7 {
            0 => (5, 3),
            4 => (3, 3),
            2 | 6 => (2, 2),
            _ => (1, 1),
        }
    }
    const fn suffix(p: usize) -> usize {
        match p {
            3 => 1,
            5 => 5,
            _ => 0,
        }
    }
    const fn half(total: usize, shift: usize, suffix: usize, base: usize) -> u64 {
        (total | shift << 8 | ((1usize << suffix) - 1) << 16 | base << 24) as u64
    }
    let mut t = [0u64; 5 * 64];
    let mut b = 0;
    while b < 64 {
        let (p0, n0) = prefix(b);
        let (p1, n1) = prefix(b >> n0);
        let (s0, s1) = (suffix(p0), suffix(p1));
        t[64 + b] = half(n0 + s0, n0, s0, p0);
        t[128 + b] = half(n0 + s0, 0, 0, 0) | half(0, n0, s0, p0) << 32;
        t[192 + b] = half(n0 + n1 + s0 + s1, n0 + n1, s0, p0) | half(0, n0 + n1 + s0, s1, p1) << 32;
        t[256 + b] = if p0 > 2 {
            half(n0 + 1 + s0, n0 + 1, s0, p0) | half(0, 0, 0, 1 + (b >> n0 & 1)) << 32
        } else {
            t[192 + b]
        };
        b += 1;
    }
    t
};

/// A quad row of one block between the walk and the sample kernel.
#[repr(C, align(64))]
struct Row {
    /// Context from the row above, per quad, placed for the table index.
    ctx: [u32; QM + 8],
    /// Read as the entry left of the row's first quad; stays zero.
    lead: [u32; 8],
    /// Table entry per quad; zero where a run was stepped over.
    rec: [u32; QM + 8],
    raw_lead: u64,
    /// The VLC window at each pair's residual prefixes.
    raw: [u64; QM / 2 + 1],
    /// The prefix table entry of each pair.
    up: [u64; QM / 2 + 1],
    /// Next VLC bytes to refill from.
    vlc: *const u8,
    /// The pair the interleaved walk stops at.
    end: usize,
    /// Quads with no context from above, 64 to a word.
    bare: [u64; QM / 64],
    /// MEL events of runs stepped over since the events were last loaded.
    skipped: usize,
}

/// Everything the interleaved walk reads or writes, in reach of one base register.
#[repr(C, align(64))]
struct Core {
    table: [u32; 4096],
    prefix: [u64; 5 * 64],
    rows: [Row; 2],
}

const TABLE: usize = offset_of!(Core, table);
const PREFIXES: usize = offset_of!(Core, prefix);
const ROWS: usize = offset_of!(Core, rows);
const CTX: usize = offset_of!(Row, ctx);
const REC: usize = offset_of!(Row, rec);
const RAW: usize = offset_of!(Row, raw);
const UP: usize = offset_of!(Row, up);
const VLC: usize = offset_of!(Row, vlc);
const END: usize = offset_of!(Row, end);
const BARE: usize = offset_of!(Row, bare);
const SKIPPED: usize = offset_of!(Row, skipped);

/// Where a block's walk is in its row: the quad pair, the VLC window with its count of
/// valid bits, and MEL events with the next one at bit 11.
#[derive(Clone, Copy, Default)]
struct Cursor {
    j: usize,
    w: u64,
    n: u64,
    ev: u64,
    /// The context bits the pair before leaves the next quad: its second entry's, held here
    /// so that a step need not wait for the entry to come back from memory.
    left: u32,
}

#[derive(Clone, Copy)]
struct Shape {
    w: usize,
    h: usize,
    /// Quads across, the last possibly half outside.
    qw: usize,
    qh: usize,
    /// Quads across rounded up to pairs, and to eights.
    qs: usize,
    q8: usize,
}

impl Shape {
    fn new(w: usize, h: usize) -> Self {
        let qs = 2 * w.div_ceil(4);
        Shape {
            w,
            h,
            qw: w.div_ceil(2),
            qh: h.div_ceil(2),
            qs,
            q8: qs.next_multiple_of(8),
        }
    }

    /// Samples from one output row to the next.
    fn stride(&self) -> usize {
        2 * self.q8
    }
}

/// A block being decoded.
struct Lane {
    index: usize,
    shape: Shape,
    /// The plane a sample word's half step sits above: the cleanup's, or one below it
    /// where the words are [`Decoded::Words`]' `half` ones.
    p0: u32,
    half: bool,
    refines: bool,
    /// Quad row, and the pairs of it whose MEL events are loaded.
    r: usize,
    from: usize,
    to: usize,
    mel: Mel,
    /// MEL events used so far.
    at: usize,
    cur: Cursor,
    ms_end: usize,
    ms_at: usize,
    fits: bool,
    /// Which of the slot's `edges` holds the row above.
    flip: usize,
}

/// Buffers of a lane that outlive its blocks.
#[derive(Default)]
struct Slot {
    /// The cleanup segment from the MEL stream on.
    tail: Vec<u8>,
    vlc: Vec<u8>,
    ms: Vec<u8>,
    events: Vec<u8>,
    out: Vec<u16>,
    /// Rho of every quad, a quad row after another, for blocks with refinement passes.
    rho: Vec<u8>,
    /// Refinement scratch: per stripe and 16 columns, a word with a bit per sample down
    /// its column and then across.
    sig: Vec<u64>,
    /// Bottom samples of a quad row, `v | 1` where significant, a quad's two in one word:
    /// the row above and the row being made.
    edges: [Vec<u32>; 2],
}

#[cfg(target_arch = "x86_64")]
const EMPTY: u8 = 0;
#[cfg(target_arch = "x86_64")]
const BYTES: u8 = 1;
#[cfg(target_arch = "x86_64")]
const WORDS: u8 = 2;

/// Row scratch of the sample kernel, per quad: deposit masks, bit counts, implied top bits,
/// significance, and the fields deposited. Groups of eight quads are `EMPTY`, or hold
/// samples as `BYTES` (a pair of quads to an entry) or `WORDS`.
#[repr(C, align(32))]
struct Scratch {
    mask: [u64; QM + 8],
    bits: [u64; QM + 8],
    top: [u64; QM + 8],
    sig: [u64; QM + 8],
    field: [u64; QM + 8],
    kind: [u8; QM / 8 + 1],
}

struct State {
    core: Box<Core>,
    slots: [Slot; 2],
    scratch: Box<Scratch>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

impl State {
    fn new() -> Self {
        const ROW: Row = Row {
            ctx: [0; QM + 8],
            lead: [0; 8],
            rec: [0; QM + 8],
            raw_lead: 0,
            raw: [0; QM / 2 + 1],
            up: [0; QM / 2 + 1],
            vlc: std::ptr::null(),
            end: 0,
            bare: [0; QM / 64],
            skipped: 0,
        };
        State {
            core: Box::new(Core {
                table: FOLD[1],
                prefix: PREFIX,
                rows: [ROW; 2],
            }),
            slots: Default::default(),
            scratch: Box::new(Scratch {
                mask: [0; QM + 8],
                bits: [0; QM + 8],
                top: [0; QM + 8],
                sig: [0; QM + 8],
                field: [0; QM + 8],
                kind: [0; QM / 8 + 1],
            }),
        }
    }
}

walk!("avx2,bmi1,bmi2,lzcnt,popcnt", "avx2,bmi1,bmi2,lzcnt");

/// The walk over the helpers that need neither AVX2 nor bit deposit.
#[cfg(target_arch = "x86_64")]
pub(super) mod soft {
    use super::deal::{dep, events_used, group};
    use super::plain::{bump, contexts, row_begin, samples};
    use super::*;

    walk!("sse2", "sse2");
}

/// Whether [`soft`] decodes here: on an Intel processor that is not given the wider kernels.
#[cfg(target_arch = "x86_64")]
pub(super) fn soft_runs() -> bool {
    crate::decode::simd::narrow()
}

#[cfg(target_arch = "x86_64")]
/// Whether this CPU runs the kernels here, and at a speed that pays: bit deposit is
/// microcoded before Zen 3.
pub(super) fn available() -> bool {
    static YES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *YES.get_or_init(|| {
        crate::decode::simd::cap() >= 1
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
            && !slow_deposit()
    })
}

#[cfg(target_arch = "x86_64")]
fn slow_deposit() -> bool {
    // SAFETY: every x86-64 processor has `cpuid`; newer compilers count the call as safe.
    #[allow(unused_unsafe)]
    let (vendor, id) = unsafe { (__cpuid(0), __cpuid(1)) };
    let amd = (vendor.ebx, vendor.edx, vendor.ecx) == (0x6874_7541, 0x6974_6E65, 0x444D_4163);
    let family = (id.eax >> 8 & 15) + (id.eax >> 20 & 255);
    amd && family < 0x19
}

#[cfg(target_arch = "x86_64")]
/// [`super::signed`] over whole vectors; returns the samples done.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn signed(
    src: &[u16],
    dst: &mut [i16],
    down: u32,
    up: u32,
    tops: &mut [u16; 16],
) -> usize {
    let mag = _mm256_set1_epi16(0x7FFF);
    let (count, rise) = (_mm_cvtsi32_si128(down as i32), _mm_cvtsi32_si128(up as i32));
    // SAFETY: `tops` holds 16 words.
    let mut top = unsafe { _mm256_loadu_si256(tops.as_ptr().cast()) };
    let (src, _) = src.as_chunks::<16>();
    let (dst, _) = dst.as_chunks_mut::<16>();
    for (d, s) in dst.iter_mut().zip(src) {
        // SAFETY: both chunks hold 16 words.
        unsafe {
            let v = _mm256_loadu_si256(s.as_ptr().cast());
            let (m, sign) = (_mm256_and_si256(v, mag), _mm256_srai_epi16::<15>(v));
            top = _mm256_max_epu16(top, m);
            let m = _mm256_srl_epi16(_mm256_sll_epi16(m, rise), count);
            let v = _mm256_sub_epi16(_mm256_xor_si256(m, sign), sign);
            _mm256_storeu_si256(d.as_mut_ptr().cast(), v);
        }
    }
    // SAFETY: as above.
    unsafe { _mm256_storeu_si256(tops.as_mut_ptr().cast(), top) };
    16 * dst.len().min(src.len())
}

/// Every fourth bit: one row of a word of sample bits.
const ROW: u64 = 0x1111_1111_1111_1111;

/// SigProp of a group of four columns: of the samples that are `open`, the members are next
/// to significant ones, as `ext` has them or as they turn significant before them in the
/// group; each member takes a bit of `stream` and the signs of those that turn significant
/// follow. Returns those that turn significant, their signs and the bits taken.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "bmi2")]
fn group(open: u16, ext: u16, stream: u64) -> (u16, u16, u32, u16) {
    let mut members = open & ext;
    let mut on = dep::<16>(stream, members as u64) as u16;
    loop {
        let right = on << 4;
        let spread = (on << 1 & 0xEEEE) | right | (right << 1 & 0xEEE0) | (right >> 1 & 0x7770);
        let wider = open & (ext | spread);
        if wider == members {
            break;
        }
        members = wider;
        on = dep::<16>(stream, members as u64) as u16;
    }
    let used = members.count_ones();
    let signs = dep::<16>(stream >> used, on as u64) as u16;
    let last = on >> 12;
    (
        on,
        signs,
        used + on.count_ones(),
        (last | last << 1 | last >> 1) & 0xF,
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "bmi2")]
fn dep<const BITS: u32>(src: u64, mask: u64) -> u64 {
    _pdep_u64(src, mask)
}

/// Adds `add[k]` to each of the 16 samples of row `r` whose bit is set in `m[k]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn bump<const N: usize>(v: &mut [u16; 16], r: usize, m: [u64; N], add: [u16; N]) {
    let lane = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768,
    );
    let mut d = _mm256_setzero_si256();
    for (m, add) in m.into_iter().zip(add) {
        let m = _mm256_set1_epi16(_pext_u64(m, ROW << r) as i16);
        let on = _mm256_cmpeq_epi16(_mm256_and_si256(m, lane), lane);
        d = _mm256_add_epi16(d, _mm256_and_si256(on, _mm256_set1_epi16(add as i16)));
    }
    // SAFETY: `v` is 16 words.
    unsafe {
        let p = v.as_mut_ptr().cast::<__m256i>();
        _mm256_storeu_si256(p, _mm256_add_epi16(_mm256_loadu_si256(p), d));
    }
}

#[inline(always)]
unsafe fn load64(p: *const u8) -> u64 {
    // SAFETY: the caller has eight readable bytes at `p`.
    u64::from_le(unsafe { p.cast::<u64>().read_unaligned() })
}

#[cfg(target_arch = "x86_64")]
/// MEL events the entries of quads `a..b` used, eight quads at a time.
#[target_feature(enable = "avx2")]
fn events_used(rec: &[u32; QM + 8], a: usize, b: usize) -> usize {
    let mut acc = _mm256_setzero_si256();
    for q in (a..b).step_by(8) {
        // SAFETY: `q + 8` is within the row by its eight spare entries.
        let e = unsafe { _mm256_loadu_si256(rec[q..].as_ptr().cast()) };
        let used = _mm256_and_si256(_mm256_srli_epi32::<14>(e), _mm256_set1_epi32(1));
        acc = _mm256_add_epi32(acc, used);
    }
    let s = _mm256_sad_epu8(acc, _mm256_setzero_si256());
    let s = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
    (_mm_cvtsi128_si64(s) + _mm_extract_epi64::<1>(s)) as usize
}

#[cfg(target_arch = "x86_64")]
/// Contexts of the next row from this row's entries.
#[target_feature(enable = "avx2")]
fn contexts(row: &mut Row, q8: usize) {
    let base: *mut Row = row;
    for q in (0..q8).step_by(8) {
        // SAFETY: `lead` is before `rec` and eight spare entries after its quads, in one
        // `repr(C)` struct, so the three loads stay inside it; `ctx` has `q8` and more.
        unsafe {
            let rec = base.cast::<u8>().add(REC).cast::<u32>();
            let mid = _mm256_loadu_si256(rec.add(q).cast());
            let left = _mm256_loadu_si256(rec.add(q).sub(1).cast());
            let right = _mm256_loadu_si256(rec.add(q + 1).cast());
            let west = _mm256_or_si256(_mm256_srli_epi32::<2>(left), mid);
            let east = _mm256_or_si256(_mm256_slli_epi32::<2>(right), mid);
            let ctx = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi32::<14>(west), _mm256_set1_epi32(0x80)),
                _mm256_and_si256(_mm256_srli_epi32::<15>(east), _mm256_set1_epi32(0x100)),
            );
            _mm256_storeu_si256(base.cast::<u8>().add(CTX + 4 * q).cast(), ctx);
        }
    }
}

#[cfg(target_arch = "x86_64")]
/// Clears the row's entries and prefixes and notes which quads have no context from above.
#[target_feature(enable = "avx2")]
fn row_begin(row: &mut Row, l: &Lane) {
    let (zero, q8) = (_mm256_setzero_si256(), l.shape.q8);
    for k in 0..l.shape.qs.div_ceil(64) {
        let mut none = 0u64;
        for q in (64 * k..q8.min(64 * k + 64)).step_by(8) {
            // SAFETY: `rec` and `ctx` have `q8` entries and more, `up` half as many of twice
            // the size.
            unsafe {
                _mm256_storeu_si256(row.rec.as_mut_ptr().add(q).cast(), zero);
                _mm256_storeu_si256(row.up.as_mut_ptr().cast::<u8>().add(4 * q).cast(), zero);
                let ctx = _mm256_loadu_si256(row.ctx.as_ptr().add(q).cast());
                let none_here = _mm256_castsi256_ps(_mm256_cmpeq_epi32(ctx, zero));
                none |= (_mm256_movemask_ps(none_here) as u64) << (q % 64);
            }
        }
        row.bare[k] = bare(l, k, none);
    }
}

/// Word `k` of the quads with no context from above, `none`, kept to the block's quads;
/// every quad of the first row.
fn bare(l: &Lane, k: usize, none: u64) -> u64 {
    let quads = match l.shape.qs - 64 * k {
        64.. => !0,
        n => (1u64 << n) - 1,
    };
    if l.r == 0 { quads } else { none & quads }
}

/// Loads the MEL events of the next pairs of the lane's row and sets the interleaved walk's
/// bounds for them. Events are loaded for up to 16 pairs, which use 48 of them at most, three
/// to a first-row pair.
fn chunk_begin(row: &mut Row, l: &mut Lane, slot: &mut Slot) {
    l.to = (l.from + 16).min(l.shape.qs / 2);
    if l.mel.head < l.at + 64 {
        l.mel.events(&slot.tail, l.at + 192, &mut slot.events);
    }
    let events = &slot.events[l.at >> 3..][..8];
    let events = u64::from_le_bytes(events.try_into().expect("eight bytes")) >> (l.at & 7);
    l.cur.ev = events << 11;
    l.cur.j = l.from;
    if l.from == 0 {
        l.cur.left = 0;
    }
    row.skipped = 0;
    row.end = l.to.min(l.shape.qw / 2).max(l.from);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn splat(v: [i8; 16]) -> __m256i {
    // SAFETY: AVX2 is enabled wherever this is inlined; the load reads the array.
    unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(v.as_ptr().cast())) }
}

#[cfg(target_arch = "x86_64")]
/// MagSgn of one quad row from the walk's row: two rows of 16-bit words, the sign in bit
/// 15 and below it twice the magnitude with the half step above plane `p0`.
///
/// # Safety
/// `ms` must be the lane's unstuffed MagSgn stream, readable `8 * q8 + 8` bytes past its
/// end; `top` and `bottom` must have `2 * q8` words.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn samples(
    row: &Row,
    l: &mut Lane,
    ms: *const u8,
    wk: &mut Scratch,
    edges: &mut [Vec<u32>; 2],
    top: &mut [u16],
    bottom: &mut [u16],
) {
    let q8 = l.shape.q8;
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi32(-1);
    let shift = _mm_cvtsi32_si128(l.p0 as i32);
    // A value of `u` planes and its half step take `u + 1` bits above plane `p0`.
    let limit = 13 - l.p0 as i32;
    let small = _mm256_set1_epi32(limit.min(6));
    let [a, b] = edges;
    let (above, below) = if l.flip == 0 { (&*a, b) } else { (&*b, a) };
    let (above, below) = (above.as_ptr().cast::<u8>(), below.as_mut_ptr());
    l.flip ^= 1;
    let (top, bottom) = (top.as_mut_ptr(), bottom.as_mut_ptr());
    let base = std::ptr::from_ref(row).cast::<u8>();
    let mut most = zero;
    // SAFETY: every group read or written is of quads below `q8`, at most `QM`: the row's
    // arrays, the scratch and the two bottom rows have that many and their spare entries,
    // and the caller vouches for the stream and the output rows.
    unsafe {
        let rec = base.add(REC).cast::<u32>();
        let (raw, up) = (base.add(RAW), base.add(UP));
        for q in (0..q8).step_by(8) {
            let e = _mm256_loadu_si256(rec.add(q).cast());
            if _mm256_testz_si256(e, _mm256_set1_epi32(0x00F0_0000)) != 0 {
                wk.kind[q / 8] = EMPTY;
                continue;
            }
            // Residuals: both quads of a pair read the pair's window, each by its own
            // half of the prefix entry.
            let entry = _mm256_loadu_si256(up.add(4 * q).cast());
            let window = _mm256_blend_epi32::<0xAA>(
                _mm256_loadu_si256(raw.add(4 * q).cast()),
                _mm256_loadu_si256(raw.add(4 * q).sub(4).cast()),
            );
            let to_suffix = _mm256_shuffle_epi8(
                entry,
                splat([1, -1, -1, -1, 5, -1, -1, -1, 9, -1, -1, -1, 13, -1, -1, -1]),
            );
            let suffix = _mm256_shuffle_epi8(
                entry,
                splat([2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1]),
            );
            let u = _mm256_add_epi32(
                _mm256_srli_epi32::<24>(entry),
                _mm256_and_si256(_mm256_srlv_epi32(window, to_suffix), suffix),
            );
            // Exponent bound: the four samples above a quad are ored and the float
            // exponent of that gives their longest length.
            let west = _mm256_loadu_si256(above.add(4 * (1 + q) - 2).cast());
            let east = _mm256_loadu_si256(above.add(4 * (1 + q) + 2).cast());
            let near = _mm256_or_si256(west, east);
            let near = _mm256_and_si256(
                _mm256_or_si256(near, _mm256_srli_epi32::<16>(near)),
                _mm256_set1_epi32(0xFFFF),
            );
            let exp = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(near)));
            let many = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<16>(e));
            let kappa = _mm256_and_si256(_mm256_subs_epu16(exp, _mm256_set1_epi32(128)), many);
            // `u` planes less one; the entry's bit 16 adds the one.
            let planes = _mm256_add_epi32(u, kappa);
            most = _mm256_max_epi32(most, planes);
            let quad = _mm256_add_epi32(_mm256_srli_epi32::<16>(e), planes);
            if _mm256_testz_si256(_mm256_cmpgt_epi32(planes, small), ones) != 0 {
                wk.kind[q / 8] = BYTES;
                let a = _mm256_shuffle_epi8(
                    quad,
                    splat([0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12]),
                );
                let b = _mm256_shuffle_epi8(
                    quad,
                    splat([1, 1, 1, 1, 5, 5, 5, 5, 9, 9, 9, 9, 13, 13, 13, 13]),
                );
                let high = _mm256_set1_epi32(0x8040_2010u32 as i32);
                let low = _mm256_set1_epi32(0x0804_0201);
                let sig = _mm256_cmpeq_epi8(_mm256_and_si256(a, high), high);
                let ek = _mm256_cmpeq_epi8(_mm256_and_si256(b, high), high);
                let e1 = _mm256_cmpeq_epi8(_mm256_and_si256(b, low), low);
                let m = _mm256_and_si256(
                    _mm256_add_epi8(_mm256_and_si256(a, _mm256_set1_epi8(15)), ek),
                    sig,
                );
                let mask = _mm256_shuffle_epi8(
                    splat([0, 1, 3, 7, 15, 31, 63, 127, -1, -1, -1, -1, -1, -1, -1, -1]),
                    m,
                );
                let implied = _mm256_shuffle_epi8(
                    splat([1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0]),
                    m,
                );
                _mm256_store_si256(wk.mask.as_mut_ptr().add(q).cast(), mask);
                _mm256_store_si256(wk.bits.as_mut_ptr().add(q).cast(), _mm256_sad_epu8(m, zero));
                _mm256_store_si256(
                    wk.top.as_mut_ptr().add(q).cast(),
                    _mm256_and_si256(implied, e1),
                );
                _mm256_store_si256(
                    wk.sig.as_mut_ptr().add(q).cast(),
                    _mm256_and_si256(sig, _mm256_set1_epi8(1)),
                );
                continue;
            }
            wk.kind[q / 8] = WORDS;
            let quad = _mm256_or_si256(
                _mm256_andnot_si256(_mm256_set1_epi32(15), quad),
                _mm256_min_epi32(_mm256_sub_epi32(planes, ones), _mm256_set1_epi32(15)),
            );
            let rho = _mm256_set1_epi64x(0x0080_0040_0020_0010);
            let e1s = _mm256_set1_epi64x(0x0800_0400_0200_0100);
            let eks = _mm256_set1_epi64x(0x8000_4000_2000_1000u64 as i64);
            let low = splat([0, 1, 3, 7, 15, 31, 63, 127, -1, -1, -1, -1, -1, -1, -1, -1]);
            let high = splat([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 7, 15, 31, 63, 127]);
            let halves = [
                _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3),
                _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7),
            ];
            for (h, half) in halves.into_iter().enumerate() {
                let r4 = _mm256_permutevar8x32_epi32(quad, half);
                let r4 = _mm256_or_si256(r4, _mm256_slli_epi32::<16>(r4));
                let sig = _mm256_cmpeq_epi16(_mm256_and_si256(r4, rho), rho);
                let ek = _mm256_cmpeq_epi16(_mm256_and_si256(r4, eks), eks);
                let e1 = _mm256_cmpeq_epi16(_mm256_and_si256(r4, e1s), e1s);
                let m = _mm256_and_si256(
                    _mm256_add_epi16(_mm256_and_si256(r4, _mm256_set1_epi16(15)), ek),
                    sig,
                );
                let mask = _mm256_or_si256(
                    _mm256_shuffle_epi8(low, m),
                    _mm256_slli_epi16::<8>(_mm256_shuffle_epi8(high, m)),
                );
                let k = q + 4 * h;
                _mm256_store_si256(wk.mask.as_mut_ptr().add(k).cast(), mask);
                _mm256_store_si256(wk.bits.as_mut_ptr().add(k).cast(), _mm256_sad_epu8(m, zero));
                _mm256_store_si256(
                    wk.top.as_mut_ptr().add(k).cast(),
                    _mm256_and_si256(_mm256_sub_epi16(mask, ones), e1),
                );
                _mm256_store_si256(
                    wk.sig.as_mut_ptr().add(k).cast(),
                    _mm256_srli_epi16::<15>(sig),
                );
            }
        }
        let over = _mm256_cmpgt_epi32(most, _mm256_set1_epi32(limit));
        l.fits &= _mm256_testz_si256(over, ones) != 0;

        let mut at = l.ms_at;
        for q in (0..q8).step_by(8) {
            let fields = match wk.kind[q / 8] {
                EMPTY => continue,
                BYTES => q..q + 4,
                _ => q..q + 8,
            };
            for i in fields {
                let bits = load64(ms.add(at >> 3)) >> (at & 7);
                *wk.field.as_mut_ptr().add(i) = dep::<64>(bits, *wk.mask.as_ptr().add(i));
                at += *wk.bits.as_ptr().add(i) as usize;
            }
        }
        l.ms_at = at.min(l.ms_end);

        for q in (0..q8).step_by(8) {
            match wk.kind[q / 8] {
                EMPTY => {
                    _mm256_storeu_si256(top.add(2 * q).cast(), zero);
                    _mm256_storeu_si256(bottom.add(2 * q).cast(), zero);
                    _mm256_storeu_si256(below.add(1 + q).cast(), zero);
                }
                BYTES => {
                    let field = _mm256_load_si256(wk.field.as_ptr().add(q).cast());
                    let v =
                        _mm256_or_si256(field, _mm256_load_si256(wk.top.as_ptr().add(q).cast()));
                    let v1 = _mm256_or_si256(v, _mm256_load_si256(wk.sig.as_ptr().add(q).cast()));
                    let sign = _mm256_and_si256(_mm256_slli_epi16::<7>(v), _mm256_set1_epi8(-128));
                    let one = _mm256_set1_epi16(1);
                    let even = splat([0, -1, 2, -1, 4, -1, 6, -1, 8, -1, 10, -1, 12, -1, 14, -1]);
                    let odd = splat([1, -1, 3, -1, 5, -1, 7, -1, 9, -1, 11, -1, 13, -1, 15, -1]);
                    let even_high =
                        splat([-1, 0, -1, 2, -1, 4, -1, 6, -1, 8, -1, 10, -1, 12, -1, 14]);
                    let odd_high =
                        splat([-1, 1, -1, 3, -1, 5, -1, 7, -1, 9, -1, 11, -1, 13, -1, 15]);
                    let upper = _mm256_shuffle_epi8(v1, even);
                    let lower = _mm256_shuffle_epi8(v1, odd);
                    _mm256_storeu_si256(below.add(1 + q).cast(), lower);
                    let word = |v1: __m256i, sign: __m256i| {
                        let half = _mm256_and_si256(v1, one);
                        let v = _mm256_add_epi16(v1, _mm256_add_epi16(half, half));
                        _mm256_or_si256(_mm256_sll_epi16(v, shift), sign)
                    };
                    _mm256_storeu_si256(
                        top.add(2 * q).cast(),
                        word(upper, _mm256_shuffle_epi8(sign, even_high)),
                    );
                    _mm256_storeu_si256(
                        bottom.add(2 * q).cast(),
                        word(lower, _mm256_shuffle_epi8(sign, odd_high)),
                    );
                }
                _ => {
                    let rows = splat([0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15]);
                    let odd = splat([2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1]);
                    for k in [q, q + 4] {
                        let field = _mm256_load_si256(wk.field.as_ptr().add(k).cast());
                        let v = _mm256_or_si256(
                            field,
                            _mm256_load_si256(wk.top.as_ptr().add(k).cast()),
                        );
                        let sig = _mm256_load_si256(wk.sig.as_ptr().add(k).cast());
                        let v1 = _mm256_or_si256(v, sig);
                        let value = _mm256_add_epi16(_mm256_add_epi16(v1, sig), sig);
                        let word = _mm256_or_si256(
                            _mm256_sll_epi16(value, shift),
                            _mm256_slli_epi16::<15>(v),
                        );
                        let split = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_shuffle_epi8(
                            word, rows,
                        ));
                        _mm_storeu_si128(top.add(2 * k).cast(), _mm256_castsi256_si128(split));
                        _mm_storeu_si128(
                            bottom.add(2 * k).cast(),
                            _mm256_extracti128_si256::<1>(split),
                        );
                        // The second store's upper half is zeros that the next group, or
                        // the row's spare entries, take.
                        let lower = _mm256_shuffle_epi8(v1, odd);
                        _mm_storel_epi64(below.add(1 + k).cast(), _mm256_castsi256_si128(lower));
                        _mm_storeu_si128(
                            below.add(3 + k).cast(),
                            _mm256_extracti128_si256::<1>(lower),
                        );
                    }
                }
            }
        }
    }
}
