//! Whole-image decoding: dequantization, inverse transforms and tile assembly.

use super::dwt::{self, Kernel, Lifting, Rows};
use super::fixed::{self, Fix};
use super::geom::{self, Band, Orientation, Rect, Resolution, Synth, ceil_shift};
use super::out::{Coef, Fuse, Place, fuse_bytes, fuse_output};
use super::stream::{stream, stream_planes};
use super::t2::{self, CodeBlock, Tile, TileComponent};
use super::xfer::{Window, clip, emit, joined};
use super::{ht, region, t1};
use crate::codestream::part2::{self, Collection, MctArray, MctSegment, Nlt, NltKind};
use crate::codestream::{Codestream, HeaderParams, QuantStyle, Quantization};
use crate::error::{Error, Result};
use rayon::prelude::*;
use std::borrow::Cow;

/// One decoded component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Component {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Precision in bits.
    pub precision: u8,
    /// Samples are signed.
    pub signed: bool,
    /// Samples in raster order.
    pub data: Vec<i32>,
}

/// Decoded components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// Components in codestream order.
    pub components: Vec<Component>,
}

/// The quantisation of component `c` in a tile: the nearest of the tile's QCC, the tile's QCD, the
/// main header's QCC and its QCD (T.800 A.6.4, A.6.5).
fn quantization<'a>(cs: &'a Codestream, tile: &Tile, c: usize) -> &'a Quantization {
    let parts: Vec<_> = cs.parts(tile.index).collect();
    let c16 = c as u16;
    parts
        .iter()
        .find_map(|p| p.header.qcc.get(&c16).map(|q| &q.quantization))
        .or_else(|| parts.iter().find_map(|p| p.header.qcd.as_ref()))
        .or_else(|| cs.main.qcc.get(&c16).map(|q| &q.quantization))
        .unwrap_or_else(|| cs.main.qcd.as_ref().expect("QCD checked during parse"))
}

/// The region-of-interest shift of component `c`, from the tile's RGN or the main header's.
fn roi_shift(cs: &Codestream, tile: &Tile, c: usize) -> u32 {
    let c16 = c as u16;
    cs.parts(tile.index)
        .find_map(|p| p.header.rgn.get(&c16))
        .or_else(|| cs.main.rgn.get(&c16))
        .map_or(0, |r| r.shift as u32)
}

/// Exponent and mantissa of `band`'s quantisation step; a derived step is worked out from the LL
/// band's (T.800 Equation E-5).
fn step(q: &Quantization, band: &Band, ll_n2: u32) -> (f64, u16) {
    match q.style {
        QuantStyle::ScalarDerived => {
            let s = q.steps[0];
            let eps = s.exponent as f64 + (band.n2 as f64 - ll_n2 as f64) / 2.0;
            (eps.max(0.0), s.mantissa)
        }
        _ => {
            let s = q
                .steps
                .get(band.index)
                .or(q.steps.last())
                .copied()
                .expect("steps checked during parse");
            (s.exponent as f64, s.mantissa)
        }
    }
}

/// Leaves the code-blocks of `tile` the coding passes that matter at the codestream's
/// tolerance, for a decode without its `reduce` highest levels. A bit-plane is left out
/// where the error its loss spreads over the picture, the subband's step at that plane
/// times the weight of the subband's synthesis, stays under the tolerance. An HT block's
/// cleanup pass codes all its planes at once, so it loses whole passes instead.
pub(super) fn tolerate(cs: &Codestream, tile: &mut Tile, reduce: u32) {
    if cs.tolerance.is_nan() || cs.tolerance <= 0.0 {
        return;
    }
    for c in 0..tile.components.len() {
        let coding = &tile.components[c].coding;
        // Regions of interest shift bit-planes, and the weights are those of the two
        // wavelets of T.800 over a plain decomposition.
        if roi_shift(cs, tile, c) != 0
            || coding.transform > 1
            || coding.decomposition_index.is_some()
        {
            continue;
        }
        let ht = coding.block_style.ht();
        let reversible = coding.transform == 1;
        let q = quantization(cs, tile, c).clone();
        let precision = cs.siz.components[c].precision as f64;
        // A step's error is spread evenly over it: its root mean square is the step over
        // the root of twelve.
        let allowed = cs.tolerance as f64 * 2f64.powf(precision - 8.0) * 12f64.sqrt();
        let tc = &mut tile.components[c];
        let ll_n2 = tc.resolutions.first().and_then(|r| r.bands.first());
        let ll_n2 = ll_n2.map_or(0, |b| b.n2);
        for (res, precincts) in tc.resolutions.iter().zip(&mut tc.precincts) {
            for (bi, band) in res.bands.iter().enumerate() {
                if band.level <= reduce && band.orientation != Orientation::Ll {
                    continue;
                }
                let (eps, mantissa) = step(&q, band, ll_n2);
                let delta = match reversible {
                    true => 1.0,
                    false => {
                        2f64.powf(precision + band.gain as f64 - eps)
                            * (1.0 + mantissa as f64 / 2048.0)
                    }
                };
                let (xh, yh) = match band.orientation {
                    Orientation::Ll => (false, false),
                    Orientation::Hl => (true, false),
                    Orientation::Lh => (false, true),
                    Orientation::Hh => (true, true),
                };
                let depth = band.level.saturating_sub(reduce);
                let weight = crate::encode::dwt::band_norm(depth, xh, yh, reversible);
                let spare = (allowed / (delta * weight)).log2().floor();
                if spare < 1.0 {
                    continue;
                }
                // The band's bit-planes (T.800 Equation E-2), of which a block codes those
                // under its missing ones.
                let planes = (q.guard_bits as u32 + eps as u32).saturating_sub(1);
                for precinct in precincts.iter_mut() {
                    let Some(blocks) = precinct.bands.get_mut(bi) else {
                        continue;
                    };
                    for cb in &mut blocks.blocks {
                        let coded = planes.saturating_sub(cb.zero_bitplanes);
                        if cb.ht.unwrap_or(ht) {
                            cb.cut_ht(coded, spare as u32);
                            continue;
                        }
                        let kept = coded.saturating_sub(spare as u32);
                        cb.cut((3 * kept).saturating_sub(2));
                    }
                }
            }
        }
    }
}

pub(crate) fn atk_kernel(cs: &Codestream, tile: u32, transform: u8) -> Result<Kernel> {
    Ok(match transform {
        0 => Kernel::Irr97,
        1 => Kernel::Rev53,
        i => {
            let headers = t2::tile_headers(cs, tile);
            let atk = headers
                .iter()
                .flat_map(|h| h.part2.atk.iter())
                .chain(cs.main.part2.atk.iter())
                .find(|a| a.index == i)
                .ok_or_else(|| Error::invalid("COD", format!("refers to missing ATK {i}")))?;
            Kernel::from_atk(atk)
        }
    })
}

#[derive(Debug, Clone)]
/// The samples of a band or of a component on its way out, in the arithmetic its route uses:
/// integers for reversible data, else doubles, floats or 16-bit fixed point.
pub(super) enum Samples {
    Int(Vec<i32>),
    /// Reversible samples of components of 30 bits and more, whose coefficients outgrow 32.
    Long(Vec<i64>),
    /// Reversible samples that synthesis keeps within 16 bits.
    Short(Vec<i16>),
    Float(Vec<f64>),
    Single(Vec<f32>),
    Fixed(Vec<Fix>),
}

impl Samples {
    fn len(&self) -> usize {
        match self {
            Samples::Int(v) => v.len(),
            Samples::Long(v) => v.len(),
            Samples::Short(v) => v.len(),
            Samples::Float(v) => v.len(),
            Samples::Single(v) => v.len(),
            Samples::Fixed(v) => v.len(),
        }
    }

    fn floats(&self) -> Vec<f64> {
        match self {
            Samples::Int(v) => v.iter().map(|&x| x as f64).collect(),
            Samples::Long(v) => v.iter().map(|&x| x as f64).collect(),
            Samples::Short(v) => v.iter().map(|&x| x as f64).collect(),
            Samples::Float(v) => v.clone(),
            Samples::Single(v) => v.iter().map(|&x| x as f64).collect(),
            Samples::Fixed(_) => (0..self.len()).map(|i| self.get(i)).collect(),
        }
    }

    fn ints(&self) -> Vec<i64> {
        match self {
            Samples::Int(v) => v.iter().map(|&x| x as i64).collect(),
            Samples::Long(v) => v.clone(),
            Samples::Short(v) => v.iter().map(|&x| x as i64).collect(),
            Samples::Float(v) => v.iter().map(|&x| x.round() as i64).collect(),
            Samples::Single(v) => v.iter().map(|&x| x.round() as i64).collect(),
            Samples::Fixed(_) => (0..self.len())
                .map(|i| self.get(i).round() as i64)
                .collect(),
        }
    }

    fn get(&self, i: usize) -> f64 {
        match self {
            Samples::Int(v) => v.get(i).map_or(0.0, |&x| x as f64),
            Samples::Long(v) => v.get(i).map_or(0.0, |&x| x as f64),
            Samples::Short(v) => v.get(i).map_or(0.0, |&x| x as f64),
            Samples::Float(v) => v.get(i).copied().unwrap_or(0.0),
            Samples::Single(v) => v.get(i).map_or(0.0, |&x| x as f64),
            Samples::Fixed(v) => v.get(i).map_or(0.0, |x| x.0 as f64 / fixed::UNIT as f64),
        }
    }
}

/// The raster places of a block's samples in the order the passes scan them: columns of four down
/// each stripe.
pub(crate) fn scan_order(w: usize, h: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(w * h);
    for y0 in (0..h).step_by(4) {
        for x in 0..w {
            for y in y0..(y0 + 4).min(h) {
                out.push(y * w + x);
            }
        }
    }
    out
}

/// Reconstructs a trellis-coded index and moves the trellis on (T.801 D.4): the state says which of
/// the two union quantisers the index belongs to.
pub(crate) fn tcq_value(state: &mut usize, q: i64, delta: f64) -> f64 {
    const NEXT: [[usize; 2]; 8] = [
        [0, 4],
        [4, 0],
        [1, 5],
        [5, 1],
        [6, 2],
        [2, 6],
        [7, 3],
        [3, 7],
    ];
    let union1 = matches!(*state, 2 | 3 | 6 | 7);
    let q = if union1 && q.abs() == 1 { -q } else { q };
    let level = if union1 {
        if q >= 0 { 2 * q } else { 2 * q + 1 }
    } else if q > 0 {
        2 * q - 1
    } else {
        2 * q
    } as f64;
    let r = if q.abs() <= 2 { 0.125 } else { 0.0 };
    *state = NEXT[*state][(q & 1) as usize];
    (level - level.signum() * r) * delta
}

/// What decoding the code-blocks of one band needs beside the blocks themselves.
pub(crate) struct BandDecode<'a> {
    pub(super) band: &'a Band,
    pub(super) bytes: &'a [u8],
    pub(super) precision: i32,
    pub(super) q: &'a Quantization,
    pub(super) ll_n2: u32,
    pub(super) roi: u32,
    pub(super) reversible: bool,
}

#[derive(Clone, Copy)]
/// A band's bit-planes `mb` (T.800 Equation E-2), its step size and its deadzone.
pub(crate) struct BlockDecode {
    pub(crate) mb: u32,
    pub(crate) delta: f64,
    pub(crate) nz: f64,
}

/// Decodes a block to samples of its band: entropy decoding, the region-of-interest shift undone,
/// and dequantisation to the mid-point of what was not decoded.
fn decode_codeblock(
    tc: &TileComponent,
    cb: &CodeBlock,
    d: &BandDecode,
    b: &BlockDecode,
) -> Samples {
    let style = tc.coding.block_style;
    let bw = cb.rect.width() as usize;
    let bh = cb.rect.height() as usize;
    let planes = (b.mb + d.roi).saturating_sub(cb.zero_bitplanes);
    let res = joined(cb, d.bytes, |segs| {
        if cb.ht.unwrap_or(style.ht()) {
            ht::decode_block(bw, bh, style.vertical_causal(), planes, segs)
        } else {
            t1::decode_block_with(
                bw,
                bh,
                d.band.orientation,
                style,
                tc.coding.bypass_start(),
                planes,
                segs,
            )
        }
    });
    let full = planes > 0 && cb.passes >= 3 * planes - 2;
    if d.q.trellis && !d.reversible && d.roi == 0 && full {
        let mut floats = vec![0f64; bw * bh];
        let mut state = 0usize;
        for k in scan_order(bw, bh) {
            let m = res.magnitude[k] as i64;
            let q = if res.negative[k] { -m } else { m };
            floats[k] = tcq_value(&mut state, q, b.delta / 2.0);
        }
        return Samples::Float(floats);
    }
    let mut ints = if d.reversible {
        vec![0i64; bw * bh]
    } else {
        Vec::new()
    };
    let mut floats = if d.reversible {
        Vec::new()
    } else {
        vec![0f64; bw * bh]
    };
    for k in 0..bw * bh {
        let mut mag = res.magnitude[k];
        let mut low = res.low_plane[k] as u32;
        if d.q.trellis && !d.reversible {
            mag &= !1;
            low = low.max(1);
        }
        if mag == 0 {
            continue;
        }
        if d.roi > 0 && mag >= 1u64 << d.roi.min(63) {
            mag >>= d.roi.min(63);
            low = low.saturating_sub(d.roi);
        }
        let neg = res.negative[k];
        if d.reversible {
            let mut v = mag as i64;
            if low > 0 {
                v += 1 << (low - 1).min(62);
            }
            ints[k] = if neg { -v } else { v };
        } else {
            let v = mag as f64 + RECON * 2f64.powi(low as i32) - b.nz;
            let v = if neg { -v } else { v };
            floats[k] = v * b.delta;
        }
    }
    if d.reversible {
        Samples::Long(ints)
    } else {
        Samples::Float(floats)
    }
}

/// A sample type a whole band is decoded in, and its place in [`Samples`].
pub(super) trait Whole: Coef + 'static {
    fn take(s: Samples) -> Option<Vec<Self>>;
    fn wrap(v: Vec<Self>) -> Samples;
    fn vec(s: &Samples) -> Option<&[Self]>;
    /// The level buffers of this type that the thread keeps; see [`level`].
    fn kept() -> Option<&'static Kept<Self>> {
        None
    }
}

/// Level buffers a thread is done with, kept for the next small tile it decodes.
pub(super) type Kept<T> = std::thread::LocalKey<std::cell::RefCell<Vec<Vec<T>>>>;

thread_local! {
    static SHORTS: std::cell::RefCell<Vec<Vec<i16>>> = const { std::cell::RefCell::new(Vec::new()) };
    static FIXES: std::cell::RefCell<Vec<Vec<Fix>>> = const { std::cell::RefCell::new(Vec::new()) };
    static SINGLES: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Bytes of the largest level buffer a thread keeps, that of a tile decoded whole because it
/// is small, and bytes of all it keeps of one type: three components of such a tile.
const KEEP: usize = 1 << 18;
const KEPT: usize = 1 << 20;

/// A level buffer of `n` zero samples: one this thread kept, where it has one that large.
/// A picture of many small tiles asks for the same few buffers for every tile, and an
/// allocator that maps each afresh has every page of them faulted in again.
fn level<T: Whole>(n: usize) -> Vec<T> {
    let held = T::kept().and_then(|k| {
        k.with_borrow_mut(|k| {
            let at = k.iter().rposition(|v| v.capacity() >= n)?;
            Some(k.swap_remove(at))
        })
    });
    match held {
        Some(mut v) => {
            v.clear();
            v.resize(n, T::default());
            v
        }
        None => vec![T::default(); n],
    }
}

/// Keeps `v` for [`level`], if it is small and there is room.
fn keep<T: Whole>(v: Vec<T>) {
    let bytes = v.capacity() * size_of::<T>();
    if let Some(k) = T::kept().filter(|_| (1..=KEEP).contains(&bytes)) {
        k.with_borrow_mut(|k| {
            let held: usize = k.iter().map(|v| v.capacity() * size_of::<T>()).sum();
            if held + bytes <= KEPT {
                k.push(v);
            }
        });
    }
}

/// [`keep`] of the samples of a component that has been written out.
fn keep_samples(s: Samples) {
    match s {
        Samples::Short(v) => keep(v),
        Samples::Fixed(v) => keep(v),
        Samples::Single(v) => keep(v),
        Samples::Int(_) | Samples::Long(_) | Samples::Float(_) => {}
    }
}

impl Whole for i32 {
    fn take(s: Samples) -> Option<Vec<i32>> {
        match s {
            Samples::Int(v) => Some(v),
            Samples::Long(v) => Some(v.into_iter().map(|x| x as i32).collect()),
            _ => None,
        }
    }
    fn wrap(v: Vec<i32>) -> Samples {
        Samples::Int(v)
    }
    fn vec(s: &Samples) -> Option<&[i32]> {
        match s {
            Samples::Int(v) => Some(v),
            _ => None,
        }
    }
}

impl Whole for i64 {
    fn take(s: Samples) -> Option<Vec<i64>> {
        match s {
            Samples::Long(v) => Some(v),
            Samples::Int(v) => Some(v.into_iter().map(i64::from).collect()),
            _ => None,
        }
    }
    fn wrap(v: Vec<i64>) -> Samples {
        Samples::Long(v)
    }
    fn vec(s: &Samples) -> Option<&[i64]> {
        match s {
            Samples::Long(v) => Some(v),
            _ => None,
        }
    }
}

impl Whole for i16 {
    fn take(_: Samples) -> Option<Vec<i16>> {
        None
    }
    fn wrap(v: Vec<i16>) -> Samples {
        Samples::Short(v)
    }
    fn vec(s: &Samples) -> Option<&[i16]> {
        match s {
            Samples::Short(v) => Some(v),
            _ => None,
        }
    }
    fn kept() -> Option<&'static Kept<i16>> {
        Some(&SHORTS)
    }
}

impl Whole for f32 {
    fn take(s: Samples) -> Option<Vec<f32>> {
        match s {
            Samples::Single(v) => Some(v),
            Samples::Float(v) => Some(v.into_iter().map(|x| x as f32).collect()),
            Samples::Int(_) | Samples::Long(_) | Samples::Short(_) | Samples::Fixed(_) => None,
        }
    }
    fn wrap(v: Vec<f32>) -> Samples {
        Samples::Single(v)
    }
    fn vec(s: &Samples) -> Option<&[f32]> {
        match s {
            Samples::Single(v) => Some(v),
            _ => None,
        }
    }
    fn kept() -> Option<&'static Kept<f32>> {
        Some(&SINGLES)
    }
}

impl Whole for dwt::Irr53s {
    fn take(s: Samples) -> Option<Vec<dwt::Irr53s>> {
        f32::take(s).map(dwt::Irr53s::take)
    }
    fn wrap(v: Vec<dwt::Irr53s>) -> Samples {
        Samples::Single(dwt::Irr53s::give(v))
    }
    fn vec(s: &Samples) -> Option<&[dwt::Irr53s]> {
        // SAFETY: Irr53s is a transparent f32, so the slices have one layout.
        f32::vec(s).map(|v| unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) })
    }
}

#[cfg(target_arch = "x86_64")]
impl Whole for dwt::Soft {
    fn take(s: Samples) -> Option<Vec<dwt::Soft>> {
        f32::take(s).map(dwt::Soft::take)
    }
    fn wrap(v: Vec<dwt::Soft>) -> Samples {
        Samples::Single(dwt::Soft::give(v))
    }
    fn vec(s: &Samples) -> Option<&[dwt::Soft]> {
        // SAFETY: Soft is a transparent f32, so the slices have one layout.
        f32::vec(s).map(|v| unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) })
    }
}

impl Whole for Fix {
    fn take(_: Samples) -> Option<Vec<Fix>> {
        None
    }
    fn wrap(v: Vec<Fix>) -> Samples {
        Samples::Fixed(v)
    }
    fn vec(s: &Samples) -> Option<&[Fix]> {
        match s {
            Samples::Fixed(v) => Some(v),
            _ => None,
        }
    }
    fn kept() -> Option<&'static Kept<Fix>> {
        Some(&FIXES)
    }
}

impl Whole for f64 {
    fn take(s: Samples) -> Option<Vec<f64>> {
        match s {
            Samples::Float(v) => Some(v),
            _ => None,
        }
    }
    fn wrap(v: Vec<f64>) -> Samples {
        Samples::Float(v)
    }
    fn vec(s: &Samples) -> Option<&[f64]> {
        match s {
            Samples::Float(v) => Some(v),
            _ => None,
        }
    }
}

/// The bit-planes and step size of a band (T.800 Equations E-2 and E-3).
pub(crate) fn block_decode(d: &BandDecode) -> BlockDecode {
    let band = d.band;
    let (eps, mu) = step(d.q, band, d.ll_n2);
    BlockDecode {
        mb: (d.q.guard_bits as u32 + eps.ceil() as u32).saturating_sub(1),
        delta: 2f64.powf(d.precision as f64 + band.gain as f64 - eps) * (1.0 + mu as f64 / 2048.0),
        nz: d.q.deadzone(band.index),
    }
}

/// `b` with the scaling of irreversible synthesis in its step, as [`dwt::Bands::scaled`]
/// has band rows carry it. The step is rounded to what a sample holds, so that paths that
/// multiply in more precision and then round give the same samples as those that do not.
pub(super) fn folded<T: dwt::Fast>(mut b: BlockDecode, band: &Band) -> BlockDecode {
    match band.orientation {
        Orientation::Ll => b.delta = T::held(b.delta * T::GAIN),
        Orientation::Hh => b.delta = T::held(b.delta / T::GAIN),
        _ => {}
    }
    b
}

pub(crate) fn band_blocks(
    tc: &TileComponent,
    r: usize,
    bi: usize,
    window: Rect,
) -> impl Iterator<Item = &CodeBlock> {
    tc.precincts[r]
        .iter()
        .filter_map(move |p| p.bands.get(bi))
        .flat_map(|pb| pb.blocks.iter())
        .filter(move |cb| cb.included && cb.passes > 0 && !cb.rect.intersect(&window).is_empty())
}

fn decode_into<T: Whole>(
    tc: &TileComponent,
    cb: &CodeBlock,
    d: &BandDecode,
    b: &BlockDecode,
    rows: &Rows<T>,
    at: (usize, usize),
) {
    clip(cb, d.band.rect, rows, at, |rows, at| {
        decode_block(tc, cb, d, b, rows, at)
    });
}

/// A code-block and where it goes: the rows, the place in them, and how its band decodes.
type Spot<'r, T> = (
    &'r CodeBlock,
    (usize, usize),
    &'r Rows<T>,
    &'r BandDecode<'r>,
    &'r BlockDecode,
);

/// Decodes code-blocks into their places a few to a task, those [`emit`] would take
/// through the HT decoder through [`ht::with_decoded_run`] where that runs.
fn decode_all<T: Whole>(tc: &TileComponent, jobs: &[Spot<T>]) {
    let each = jobs.iter().map(|j| samples(j.0.rect)).sum::<usize>() / jobs.len().max(1);
    let style = tc.coding.block_style;
    let causal = style.vertical_causal();
    let runs = |&(cb, _, _, d, _): &Spot<T>| {
        ht::runs()
            && d.roi == 0
            && !(d.q.trellis && !d.reversible)
            && cb.ht.unwrap_or(style.ht())
            && samples(cb.rect) > 0
    };
    jobs.par_chunks(super::task(each).max(2)).for_each(|jobs| {
        for &(cb, at, rows, d, b) in jobs.iter().filter(|j| !runs(j)) {
            decode_into(tc, cb, d, b, rows, at);
        }
        ht::with_decoded_run(
            jobs.len(),
            &mut |i, f| {
                let (cb, _, _, d, b) = jobs[i];
                if runs(&jobs[i]) {
                    let (w, h) = (cb.rect.width() as usize, cb.rect.height() as usize);
                    let planes = b.mb.saturating_sub(cb.zero_bitplanes);
                    joined(cb, d.bytes, |segs| f((w, h, causal, planes, segs)));
                }
            },
            &mut |i, p| {
                let (cb, at, rows, d, b) = jobs[i];
                clip(cb, d.band.rect, rows, at, |rows, (x0, y0)| {
                    let row = |y: usize| rows.segment(x0, y0 + y, cb.rect.width() as usize);
                    super::simd::wide(
                        #[inline(always)]
                        || p.emit_words(row, T::conv(b), T::word(b)),
                    );
                });
            },
        );
    });
}

fn decode_block<T: Whole>(
    tc: &TileComponent,
    cb: &CodeBlock,
    d: &BandDecode,
    b: &BlockDecode,
    rows: &Rows<T>,
    at: (usize, usize),
) {
    let bw = cb.rect.width() as usize;
    if bw == 0 || cb.rect.height() == 0 {
        return;
    }
    if d.roi == 0 && !(d.q.trellis && !d.reversible) {
        let planes = b.mb.saturating_sub(cb.zero_bitplanes);
        emit(tc, cb, d, planes, rows, at, T::conv(b));
        return;
    }
    if let Some(src) = T::take(decode_codeblock(tc, cb, d, b)) {
        for (y, src) in src.chunks(bw).enumerate() {
            rows.segment(at.0, at.1 + y, bw).copy_from_slice(src);
        }
    }
}

fn decode_band(tc: &TileComponent, r: usize, bi: usize, d: &BandDecode, long: bool) -> Samples {
    let band = d.band;
    let b = block_decode(d);
    let w = band.rect.width() as usize;
    let h = band.rect.height() as usize;
    let blocks: Vec<&CodeBlock> = band_blocks(tc, r, bi, band.rect).collect();
    fn run<T: Whole>(
        tc: &TileComponent,
        blocks: &[&CodeBlock],
        d: &BandDecode,
        b: &BlockDecode,
        w: usize,
        h: usize,
    ) -> Samples {
        let mut out = vec![T::default(); w * h];
        let rows = Rows::new(&mut out, w);
        let jobs: Vec<Spot<T>> = blocks.iter().map(|&cb| (cb, (0, 0), &rows, d, b)).collect();
        decode_all(tc, &jobs);
        drop(jobs);
        T::wrap(out)
    }
    if d.reversible && long {
        run::<i64>(tc, &blocks, d, &b, w, h)
    } else if d.reversible {
        run::<i32>(tc, &blocks, d, &b, w, h)
    } else {
        run::<f64>(tc, &blocks, d, &b, w, h)
    }
}

/// A tile-component's levels as the fast synthesis takes them: one split into four bands
/// each.
pub(super) struct Plan {
    /// The resolution whose samples are the lowest band: 0, or the last of the lowest ones
    /// that hold no sample, under levels whose low halves are empty.
    pub(super) first: usize,
    pub(super) levels: Vec<dwt::Level>,
    pub(super) crops: Vec<(usize, usize)>,
    pub(super) quads: Vec<[usize; 3]>,
}

/// The levels of `resolutions` as one split each into four bands, or with `one_way` also into
/// two bands across or down (Part 2). Levels too small for all of them, down to a single
/// sample, are planned as well: synthesis takes their lines of one sample as they are or
/// halves them.
fn plan(resolutions: &[Resolution], one_way: bool) -> Option<Plan> {
    let first = resolutions
        .iter()
        .rposition(|r| r.rect.is_empty())
        .unwrap_or(0);
    let base = resolutions.get(first)?;
    if first == 0
        && !base.rect.is_empty()
        && (base.bands.len() != 1 || base.bands[0].rect != base.rect)
    {
        return None;
    }
    let mut levels = Vec::new();
    let mut crops = Vec::new();
    let mut quads = Vec::new();
    for (r, res) in resolutions.iter().enumerate().skip(first + 1) {
        let Some(Synth::Split(split, rect, kids)) = &res.synth else {
            return None;
        };
        // The bands of the level in the places of the high-low, low-high and high-high
        // quadrants; a level split one way has only the first or the second.
        let none = usize::MAX;
        let (bands, across, down) = match (split, kids.as_slice()) {
            (1, [Synth::Lower, Synth::Band(a), Synth::Band(b), Synth::Band(c)]) => {
                ([*a, *b, *c], true, true)
            }
            (2, [Synth::Lower, Synth::Band(a)]) if one_way => ([*a, none, none], true, false),
            (3, [Synth::Lower, Synth::Band(b)]) if one_way => ([none, *b, none], false, true),
            _ => return None,
        };
        let rect = *rect;
        let half = |a0: u32, a1: u32, split: bool| match split {
            true => [(a0.div_ceil(2), a1.div_ceil(2)), (a0 / 2, a1 / 2)],
            false => [(a0, a1), (a1, a1)],
        };
        let xs = half(rect.x0, rect.x1, across);
        let ys = half(rect.y0, rect.y1, down);
        let want = [
            (xs[0], ys[0]),
            (xs[1], ys[0]),
            (xs[0], ys[1]),
            (xs[1], ys[1]),
        ];
        let lower = resolutions[r - 1].rect;
        let (lx, ly) = want[0];
        let ll = Rect {
            x0: lx.0,
            y0: ly.0,
            x1: lx.1,
            y1: ly.1,
        };
        if !ll.is_empty() && lower.intersect(&ll) != ll {
            return None;
        }
        let rects = [
            Some(Some(ll)),
            (bands[0] != none).then(|| res.bands.get(bands[0]).map(|b| b.rect)),
            (bands[1] != none).then(|| res.bands.get(bands[1]).map(|b| b.rect)),
            (bands[2] != none).then(|| res.bands.get(bands[2]).map(|b| b.rect)),
        ];
        for (got, &(x, y)) in rects.iter().zip(&want) {
            let Some(got) = got else {
                continue;
            };
            let Some(g) = got else {
                return None;
            };
            if (g.x0, g.x1) != x || (g.y0, g.y1) != y {
                return None;
            }
        }
        if rect != res.rect {
            return None;
        }
        crops.push(match ll.is_empty() {
            true => (0, 0),
            false => ((ll.x0 - lower.x0) as usize, (ll.y0 - lower.y0) as usize),
        });
        levels.push(dwt::Level {
            w: rect.width() as usize,
            h: rect.height() as usize,
            nl: (xs[0].1 - xs[0].0) as usize,
            nlv: (ys[0].1 - ys[0].0) as usize,
            px: (rect.x0 % 2) as usize,
            py: (rect.y0 % 2) as usize,
            xs: across,
            ys: down,
        });
        quads.push(bands);
    }
    Some(Plan {
        first,
        levels,
        crops,
        quads,
    })
}

impl Plan {
    fn slot(&self, r: usize, bi: usize) -> Option<(usize, (usize, usize))> {
        if r == 0 {
            return Some((0, (0, 0)));
        }
        let l = self.levels[r - 1];
        let off = match self.quads[r - 1].iter().position(|&k| k == bi)? {
            0 => (l.nl, 0),
            1 => (0, l.nlv),
            _ => (l.nl, l.nlv),
        };
        Some((r - 1, off))
    }

    fn sizes(&self, r0: Rect) -> Vec<(usize, usize)> {
        if self.levels.is_empty() {
            return vec![(r0.width() as usize, r0.height() as usize)];
        }
        self.levels.iter().map(|l| (l.w, l.h)).collect()
    }

    fn synthesize<T: Whole>(&self, bufs: &mut [Vec<T>], scaled: bool) -> Option<dwt::Level> {
        let mut last = None;
        for (k, l) in self.levels.iter().enumerate() {
            let (cur, rest) = bufs[k..].split_first_mut().expect("level buffer");
            if let Some(next) = rest.first_mut() {
                let (above, crop) = (self.levels[k + 1], self.crops[k + 1]);
                dwt::synth_level(cur, *l, next, above, crop, scaled);
            } else if l.xs && l.ys {
                dwt::lift_level(cur, *l, scaled);
                last = Some(*l);
            } else {
                // Later stages interleave a last level of four bands; one split one way is
                // put in order here.
                dwt::lift_level(cur, *l, scaled);
                let mut out = vec![T::default(); l.w * l.h];
                for (r, row) in out.chunks_mut(l.w).enumerate() {
                    dwt::level_row(cur, *l, r, row);
                }
                *cur = out;
            }
        }
        last
    }
}

/// Decodes the bands of a window and synthesises them level by level in `T`. The last level is left
/// to the caller where its rows can go straight into the output.
fn reconstruct_fast<T: Whole>(
    k: &Coding,
    p: &Plan,
    window: &[Resolution],
) -> (Samples, Option<dwt::Level>) {
    let first = p.first;
    let window = &window[first..];
    let sizes = p.sizes(window[0].bands[0].rect);
    let mut bufs: Vec<Vec<T>> = sizes.iter().map(|&(w, h)| level(w * h)).collect();
    let rows: Vec<Rows<T>> = bufs
        .iter_mut()
        .zip(&sizes)
        .map(|(b, &(w, _))| Rows::new(b, w))
        .collect();
    let d: Vec<Vec<(BandDecode, BlockDecode)>> = window
        .iter()
        .map(|res| {
            res.bands
                .iter()
                .map(|band| {
                    let d = k.band(band);
                    // With no level to lift, nothing would take the synthesis scaling back out.
                    let b = match p.levels.is_empty() {
                        true => block_decode(&d),
                        false => folded::<T>(block_decode(&d), band),
                    };
                    (d, b)
                })
                .collect()
        })
        .collect();
    let mut jobs = Vec::new();
    for (r, bands) in d.iter().enumerate() {
        for (bi, (bd, b)) in bands.iter().enumerate() {
            let Some((buf, off)) = p.slot(r, bi) else {
                continue;
            };
            let blocks = band_blocks(k.tc, first + r, bi, bd.band.rect);
            jobs.extend(blocks.map(|cb| (cb, off, &rows[buf], bd, b)));
        }
    }
    decode_all(k.tc, &jobs);
    drop(jobs);
    drop(rows);
    let last = p.synthesize(&mut bufs, !k.kernel.reversible());
    let top = bufs.pop().expect("level buffer");
    bufs.into_iter().for_each(keep);
    (T::wrap(top), last)
}

/// [`reconstruct_fast`] of irreversible data with the last levels in 16-bit fixed point, as
/// stripes have them: every sample comes out the same either way.
fn reconstruct_fixed(k: &Coding, p: &Plan, window: &[Resolution]) -> (Samples, Option<dwt::Level>) {
    let window = &window[p.first..];
    let sizes = p.sizes(window[0].bands[0].rect);
    let base = p.levels.len().saturating_sub(fixed::LEVELS);
    let (under, over) = sizes.split_at(base);
    let mut low: Vec<Vec<f32>> = under.iter().map(|&(w, h)| level(w * h)).collect();
    let mut fine: Vec<Vec<Fix>> = over.iter().map(|&(w, h)| level(w * h)).collect();
    let rows = |b: &mut [Vec<f32>]| -> Vec<Rows<f32>> {
        let each = b.iter_mut().zip(under);
        each.map(|(b, &(w, _))| Rows::new(b, w)).collect()
    };
    let (coarse, sharp) = (rows(&mut low), {
        let each = fine.iter_mut().zip(over);
        each.map(|(b, &(w, _))| Rows::new(b, w)).collect::<Vec<_>>()
    });
    let d: Vec<Vec<(BandDecode, [BlockDecode; 2])>> = window
        .iter()
        .map(|res| {
            res.bands
                .iter()
                .map(|band| {
                    let d = k.band(band);
                    let b = block_decode(&d);
                    (d, [folded::<f32>(b, band), fixed::fold(b, band)])
                })
                .collect()
        })
        .collect();
    let (mut low_jobs, mut fine_jobs) = (Vec::new(), Vec::new());
    for (r, bands) in d.iter().enumerate() {
        for (bi, (bd, [b, f])) in bands.iter().enumerate() {
            let Some((buf, off)) = p.slot(r, bi) else {
                continue;
            };
            let blocks = band_blocks(k.tc, p.first + r, bi, bd.band.rect);
            match buf.checked_sub(base) {
                Some(at) => fine_jobs.extend(blocks.map(|cb| (cb, off, &sharp[at], bd, f))),
                None => low_jobs.extend(blocks.map(|cb| (cb, off, &coarse[buf], bd, b))),
            }
        }
    }
    rayon::join(
        || decode_all(k.tc, &low_jobs),
        || decode_all(k.tc, &fine_jobs),
    );
    drop((low_jobs, fine_jobs));
    drop((coarse, sharp));
    for i in 0..base {
        let (cur, rest) = low[i..].split_first_mut().expect("level buffer");
        match rest.first_mut() {
            Some(next) => dwt::synth_level(
                cur,
                p.levels[i],
                next,
                p.levels[i + 1],
                p.crops[i + 1],
                true,
            ),
            None => dwt::lift_level(cur, p.levels[i], true),
        }
    }
    if let Some(under) = low.last() {
        let (l, top, (cx, cy)) = (p.levels[base - 1], p.levels[base], p.crops[base]);
        let gain = (<Fix as dwt::Fast>::GAIN * fixed::UNIT as f64) as f32;
        fine[0]
            .par_chunks_mut(top.w)
            .take(top.nlv)
            .enumerate()
            .with_min_len(super::task(top.w))
            .for_each_init(Vec::new, |line, (r, d)| {
                line.resize(l.w, 0.0);
                dwt::level_row(under, l, cy + r, line);
                super::simd::wide(
                    #[inline(always)]
                    || Fix::lower(&line[cx..cx + top.nl], &mut d[..top.nl], gain),
                );
            });
    }
    let mut last = None;
    for i in base..p.levels.len() {
        let (cur, rest) = fine[i - base..].split_first_mut().expect("level buffer");
        match rest.first_mut() {
            Some(next) => dwt::synth_level(
                cur,
                p.levels[i],
                next,
                p.levels[i + 1],
                p.crops[i + 1],
                true,
            ),
            None => {
                dwt::lift_level(cur, p.levels[i], true);
                last = Some(p.levels[i]);
            }
        }
    }
    let top = fine.pop().expect("level buffer");
    low.into_iter().for_each(keep);
    fine.into_iter().for_each(keep);
    (Samples::Fixed(top), last)
}

/// Whether the last levels of a component's irreversible synthesis are in 16-bit fixed
/// point: samples are shallow enough for it and plainly quantised, the vector unit is
/// there, and the caller has not asked for floating point throughout.
pub(super) fn fixed_point(cs: &Codestream, k: &Coding) -> bool {
    k.kernel == Kernel::Irr97 && sixteen(cs, k)
}

/// Whether the samples of `k`, a coding of the irreversible 5/3 kernel, are lifted in 16-bit
/// fixed point.
pub(super) fn fixed_53(cs: &Codestream, k: &Coding) -> bool {
    k.kernel.irr53() && sixteen(cs, k)
}

/// Whether a lossy coding of `cs` is decoded in 16-bit fixed point where its kernel allows.
fn sixteen(cs: &Codestream, k: &Coding) -> bool {
    !cs.precise
        && k.single
        && k.roi == 0
        && !k.q.trellis
        && cs
            .siz
            .components
            .iter()
            .all(|c| c.precision <= fixed::DEPTH)
        && fixed::vectors()
}

/// A component whose last level may not be synthesised yet: `need` is the part of it that is
/// wanted.
pub(super) struct Lazy {
    pub(super) samples: Samples,
    pub(super) rect: Rect,
    pub(super) level: Option<dwt::Level>,
    pub(super) need: Rect,
}

/// Finishes a component: its last level if that is still to do, and the cut to what is wanted.
/// 16-bit samples stay as they are where `short` says what comes next takes them so.
fn settle(l: Lazy, short: bool) -> (Samples, Rect) {
    fn finish<T: dwt::Fast>(v: Vec<T>, level: Option<dwt::Level>, from: Rect, to: Rect) -> Vec<T> {
        let Some(lv) = level else {
            return cut(v, from, to);
        };
        let mut o = vec![T::default(); lv.w * lv.h];
        o.par_chunks_mut(lv.w)
            .enumerate()
            .with_min_len(super::task(lv.w))
            .for_each(|(r, d)| dwt::level_row(&v, lv, r, d));
        cut(o, from, to)
    }
    let samples = match l.samples {
        Samples::Int(v) => Samples::Int(finish(v, l.level, l.rect, l.need)),
        Samples::Long(v) => Samples::Long(finish(v, l.level, l.rect, l.need)),
        Samples::Short(v) if short => Samples::Short(finish(v, l.level, l.rect, l.need)),
        Samples::Short(v) => Samples::Int(
            finish(v, l.level, l.rect, l.need)
                .into_iter()
                .map(i32::from)
                .collect(),
        ),
        Samples::Float(v) => Samples::Float(finish(v, l.level, l.rect, l.need)),
        Samples::Single(v) => Samples::Single(finish(v, l.level, l.rect, l.need)),
        Samples::Fixed(v) => Samples::Single(
            finish(v, l.level, l.rect, l.need)
                .into_iter()
                .map(|x| x.0 as f32 / fixed::UNIT as f32)
                .collect(),
        ),
    };
    (samples, l.need)
}

fn samples(r: Rect) -> usize {
    r.width() as usize * r.height() as usize
}

fn cut<T: Copy>(v: Vec<T>, from: Rect, to: Rect) -> Vec<T> {
    if from == to {
        return v;
    }
    let (w, x0) = (from.width() as usize, (to.x0 - from.x0) as usize);
    let n = to.width() as usize;
    (to.y0..to.y1)
        .flat_map(|y| {
            let at = (y - from.y0) as usize * w + x0;
            v[at..at + n].iter().copied()
        })
        .collect()
}

/// How one tile-component is coded: its bands, wavelet, quantisation and precision, and the
/// resolutions kept.
pub(crate) struct Coding<'a> {
    pub(crate) tc: &'a TileComponent,
    pub(super) bytes: &'a [u8],
    pub(crate) kernel: Kernel,
    pub(super) keep: usize,
    pub(crate) q: &'a Quantization,
    pub(crate) roi: u32,
    pub(super) precision: i32,
    pub(super) ll_n2: u32,
    pub(super) single: bool,
    /// Reversible coefficients are lifted in 64 bits, as components of 30 bits and more need.
    pub(super) long: bool,
    /// Single sample overlap (T.801 I.3): the kernel's lifting steps and the cells' width and
    /// height in the tile-component.
    pub(super) sso: Option<(Lifting, u32, u32)>,
}

impl<'a> Coding<'a> {
    pub(crate) fn new(
        cs: &'a Codestream,
        bytes: &'a [u8],
        tile: &'a Tile,
        c: usize,
        reduce: u32,
    ) -> Result<Coding<'a>> {
        let tc = &tile.components[c];
        let kernel = atk_kernel(cs, tile.index, tc.coding.transform)?;
        let sso = sso_cells(tc.coding.sso)?
            .map(|(xc, yc)| {
                let nested = tc.resolutions.iter().any(|r| match &r.synth {
                    Some(Synth::Split(_, _, parts)) => parts.iter().any(|p| matches!(p, Synth::Split(..))),
                    _ => false,
                });
                // A level whose cells hold one sample would leave every sample a corner.
                let small = cell_sizes(tc, xc, yc).iter().skip(1).any(|&(x, y)| x < 2 || y < 2);
                match kernel.whole_sample() {
                    Some(l) if !nested && !small => Ok((l, xc, yc)),
                    _ => Err(Error::Unsupported {
                        what: "single sample overlap",
                        detail: "with a kernel that is not whole-sample symmetric, further splits of detail subbands, or cells of under two samples at a level".into(),
                    }),
                }
            })
            .transpose()?;
        let precision = cs.siz.components[c].precision;
        Ok(Coding {
            long: kernel.reversible() && precision >= LONG,
            tc,
            bytes,
            kernel,
            sso,
            keep: tc.resolutions.len().saturating_sub(reduce as usize).max(1),
            q: quantization(cs, tile, c),
            roi: roi_shift(cs, tile, c),
            precision: cs.siz.components[c].precision as i32,
            ll_n2: tc.resolutions[0].bands.first().map_or(0, |b| b.n2),
            single: !cs.exact && cs.siz.components.iter().all(|c| c.precision <= 16),
        })
    }

    fn window(&self, area: Rect) -> Option<(Rect, Cow<'a, [Resolution]>)> {
        let tc = self.tc;
        let res = &tc.resolutions[..self.keep];
        let need = region::need(&res[self.keep - 1], (tc.dx, tc.dy), area);
        // A window over the whole tile-component narrows nothing, and single sample overlap
        // places its cells from the tile-component's edges.
        if need == res[self.keep - 1].rect || self.sso.is_some() {
            if self.sso.is_some() && need.is_empty() {
                return None;
            }
            return Some((need, Cow::Borrowed(res)));
        }
        let margin = region::reach(&self.kernel);
        let (need, res) = region::plan(&tc.resolutions, self.keep, (tc.dx, tc.dy), area, margin)?;
        Some((need, Cow::Owned(res)))
    }

    /// The plan of the fast synthesis for `window`, where its kernel has one: the
    /// irreversible 5/3 kernel in single precision only, and levels split one way for
    /// kernels without scaling. The 9/7 kernel's scaling is folded into the bands as for
    /// levels split both ways. Without `whole`, for decoding in lines, the last level splits
    /// across, as the output takes its rows.
    fn fast(&self, window: &[Resolution], whole: bool) -> Option<Plan> {
        if self.sso.is_some() {
            return None;
        }
        let kernel = match self.kernel {
            Kernel::Rev53 | Kernel::Irr97 => true,
            _ => self.single && self.kernel.irr53(),
        };
        let one_way = !matches!(self.kernel, Kernel::Irr97);
        plan(window, one_way).filter(|p| kernel && (whole || p.levels.last().is_none_or(|l| l.xs)))
    }

    fn layout(&self, area: Rect) -> Option<Window> {
        let (need, res) = self.window(area)?;
        let res = res.into_owned();
        let plan = self.fast(&res, false).filter(|p| !p.levels.is_empty())?;
        Some(Window { need, res, plan })
    }

    pub(crate) fn band<'b>(&'b self, band: &'b Band) -> BandDecode<'b> {
        BandDecode {
            band,
            bytes: self.bytes,
            precision: self.precision,
            q: self.q,
            ll_n2: self.ll_n2,
            roi: self.roi,
            reversible: self.kernel.reversible(),
        }
    }
}

/// Decodes the part of a component that `area` needs; `fix` takes the last level of
/// irreversible data in 16-bit fixed point where a level is there to take.
/// `mct` says the reversible colour transform follows, which adds to what samples reach.
fn decode_component(k: &Coding, area: Rect, fix: bool, mct: bool) -> Lazy {
    let Some((need, window)) = k.window(area) else {
        return Lazy {
            samples: Samples::Int(Vec::new()),
            rect: Rect::default(),
            level: None,
            need: Rect::default(),
        };
    };
    let (keep, reversible) = (k.keep, k.kernel.reversible());
    if let Some(p) = k.fast(&window, true) {
        // A component alone may fill 16 bits; three under the colour transform may reach a
        // quarter of that each, which keeps its sums within them.
        let most = i16::MAX as u64 >> (2 * mct as u32);
        let short =
            reversible && !k.long && k.roi == 0 && super::stream::reach(k, &window, &p) <= most;
        #[cfg_attr(not(target_arch = "x86_64"), allow(clippy::unnecessary_literal_unwrap))]
        let (samples, level) = if short {
            reconstruct_fast::<i16>(k, &p, &window)
        } else if reversible && k.long {
            reconstruct_fast::<i64>(k, &p, &window)
        } else if reversible {
            reconstruct_fast::<i32>(k, &p, &window)
        } else if k.kernel.irr53() {
            reconstruct_fast::<dwt::Irr53s>(k, &p, &window)
        } else if fix && !p.levels.is_empty() {
            reconstruct_fixed(k, &p, &window)
        } else if k.single {
            #[cfg(target_arch = "x86_64")]
            let soft = dwt::soft().then(|| reconstruct_fast::<dwt::Soft>(k, &p, &window));
            #[cfg(not(target_arch = "x86_64"))]
            let soft = None;
            soft.unwrap_or_else(|| reconstruct_fast::<f32>(k, &p, &window))
        } else {
            reconstruct_fast::<f64>(k, &p, &window)
        };
        return Lazy {
            samples,
            rect: window[keep - 1].rect,
            level,
            need,
        };
    }
    let (samples, rect) = whole(k, &window);
    Lazy {
        samples,
        rect,
        level: None,
        need,
    }
}

/// Every band of `window` decoded and synthesised in one piece, by the general procedure:
/// integers for reversible data, else floats.
fn whole(k: &Coding, window: &[Resolution]) -> (Samples, Rect) {
    let (tc, reversible) = (k.tc, k.kernel.reversible());
    let fast = matches!(k.kernel, Kernel::Rev53 | Kernel::Irr97);
    let kernel = &k.kernel;
    let mut bands: Vec<Vec<Samples>> = Vec::with_capacity(window.len());
    for (r, res) in window.iter().enumerate() {
        bands.push(
            res.bands
                .par_iter()
                .enumerate()
                .with_min_len(super::task(samples(res.rect)))
                .map(|(bi, band)| decode_band(tc, r, bi, &k.band(band), k.long))
                .collect(),
        );
    }
    if reversible && k.long {
        let (v, rect) = whole_int::<i64>(k, window, bands, fast);
        (Samples::Long(v), rect)
    } else if reversible {
        let (v, rect) = whole_int::<i32>(k, window, bands, fast);
        (Samples::Int(v), rect)
    } else if kernel.irr53() && k.sso.is_none() {
        // The irreversible 5/3 goes the fast way, the samples held as they are.
        let bands = bands
            .into_iter()
            .map(|r| {
                r.into_iter()
                    .map(|b| match b {
                        Samples::Float(v) => dwt::Irr53::take(v),
                        b => dwt::Irr53::take(b.floats()),
                    })
                    .collect()
            })
            .collect();
        let (v, rect) = reconstruct(
            window,
            bands,
            &|b: &mut [dwt::Irr53], i0| kernel.synth_float(dwt::Irr53::plain(b), i0),
            &|d: &mut [dwt::Irr53], w, i0| kernel.synth_float_down(dwt::Irr53::plain(d), w, i0),
            true,
            None,
        );
        (Samples::Float(dwt::Irr53::give(v)), rect)
    } else {
        let bands = bands
            .into_iter()
            .map(|r| {
                r.into_iter()
                    .map(|b| match b {
                        Samples::Float(v) => v,
                        b => b.floats(),
                    })
                    .collect()
            })
            .collect();
        let cells = k.sso.as_ref().map(|(l, xc, yc)| {
            let line = move |b: &mut [f64], i0, dc| l.sso_synth_float(b, i0, dc);
            (line, cell_sizes(k.tc, *xc, *yc))
        });
        let (v, rect) = reconstruct(
            window,
            bands,
            &|b: &mut [f64], i0| kernel.synth_float(b, i0),
            &|d: &mut [f64], w, i0| kernel.synth_float_down(d, w, i0),
            fast,
            cells
                .as_ref()
                .map(|(l, c)| (l as SsoLine<f64>, c.as_slice())),
        );
        (Samples::Float(v), rect)
    }
}

/// The reversible part of [`whole`], in integers of type `T`.
fn whole_int<T: Whole + dwt::Int>(
    k: &Coding,
    window: &[Resolution],
    bands: Vec<Vec<Samples>>,
    fast: bool,
) -> (Vec<T>, Rect) {
    let bands = bands
        .into_iter()
        .map(|r| {
            r.into_iter()
                .map(|b| T::take(b).unwrap_or_default())
                .collect()
        })
        .collect();
    let cells = k.sso.as_ref().map(|(l, xc, yc)| {
        let line = move |b: &mut [T], i0, dc| l.sso_synth_int(b, i0, dc);
        (line, cell_sizes(k.tc, *xc, *yc))
    });
    reconstruct(
        window,
        bands,
        &|b: &mut [T], i0| k.kernel.synth_int(b, i0),
        &|_, _, _| false,
        fast,
        cells.as_ref().map(|(l, c)| (l as SsoLine<T>, c.as_slice())),
    )
}

/// Synthesis of one line whose first sample is at the given coordinate.
type Line<'a, T> = &'a dyn Fn(&mut [T], u32);

/// Synthesis down the columns of rows of a given width, where a kernel has that form.
type Down<'a, T> = &'a dyn Fn(&mut [T], usize, u32) -> bool;

/// Single sample overlap synthesis of one line: its first coordinate and its cell size.
type SsoLine<'a, T> = &'a dyn Fn(&mut [T], u32, u32);

/// Single sample overlap synthesis, and the cell sizes of each resolution.
type SsoCells<'a, T> = Option<(SsoLine<'a, T>, &'a [(u32, u32)])>;

/// The single sample overlap cells of a Part 2 coding style (T.801 Table A.11): their width
/// and height, when it is used.
pub(crate) fn sso_cells(sso: u16) -> Result<Option<(u32, u32)>> {
    if sso & 0x0800 != 0 {
        return Err(Error::Unsupported {
            what: "single sample overlap",
            detail: "the TBDWT flag, which no clause defines".into(),
        });
    }
    Ok((sso & 0x8000 != 0).then(|| (1 << (sso & 0xF), 1 << (sso >> 4 & 0xF))))
}

/// The cell width and height of the single sample overlap at each resolution of `tc`, lowest
/// first: the cells of the tile-component halve with each split that halves their direction
/// (T.801 I.3.2.1).
fn cell_sizes(tc: &TileComponent, xc: u32, yc: u32) -> Vec<(u32, u32)> {
    let mut out = vec![(xc, yc); tc.resolutions.len()];
    let (mut x, mut y) = (xc, yc);
    for r in (0..tc.resolutions.len()).rev() {
        out[r] = (x.max(1), y.max(1));
        if let Some(Synth::Split(split, ..)) = &tc.resolutions[r].synth {
            let (across, down) = geom::split_dirs(*split);
            x >>= across;
            y >>= down;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn synth_node<T: dwt::Fast>(
    node: &Synth,
    bands: &mut [Vec<T>],
    info: &[Band],
    lower: &mut Option<(Vec<T>, Rect)>,
    line: Line<T>,
    down: Down<T>,
    fast: bool,
    cells: Option<(SsoLine<T>, (u32, u32))>,
) -> (Vec<T>, Rect) {
    match node {
        Synth::Lower => lower.take().unwrap_or((
            Vec::new(),
            Rect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            },
        )),
        Synth::Band(i) => (
            bands.get_mut(*i).map(std::mem::take).unwrap_or_default(),
            info[*i].rect,
        ),
        Synth::Split(split, rect, kids) => {
            let parts: Vec<(Vec<T>, Rect)> = kids
                .iter()
                .map(|k| synth_node(k, bands, info, lower, line, down, fast, cells))
                .collect();
            let parts = if fast && cells.is_none() {
                match dwt::synth_fast(*split, *rect, parts) {
                    Ok(data) => return (data, *rect),
                    Err(parts) => parts,
                }
            } else {
                parts
            };
            let refs: Vec<(&[T], Rect)> = parts.iter().map(|(d, r)| (d.as_slice(), *r)).collect();
            let mut data = dwt::interleave(*split, *rect, &refs);
            match cells {
                Some((sso, (xc, yc))) => {
                    let rows = |row: &mut [T], x0| sso(row, x0, xc);
                    let cols = |col: &mut [T], y0| sso(col, y0, yc);
                    dwt::inverse_split_two(&mut data, *split, *rect, rows, cols);
                }
                None => dwt::inverse_split_down(&mut data, *split, *rect, line, down),
            }
            (data, *rect)
        }
    }
}

/// The general route: any decomposition Part 2 allows, a node at a time.
fn reconstruct<T: dwt::Fast>(
    res: &[Resolution],
    mut bands: Vec<Vec<Vec<T>>>,
    line: Line<T>,
    down: Down<T>,
    fast: bool,
    cells: SsoCells<T>,
) -> (Vec<T>, Rect) {
    let mut cur = (
        bands
            .first_mut()
            .and_then(|b| b.first_mut())
            .map(std::mem::take)
            .unwrap_or_default(),
        res[0].rect,
    );
    for (r, res) in res.iter().enumerate().skip(1) {
        let (Some(node), Some(rb)) = (&res.synth, bands.get_mut(r)) else {
            break;
        };
        let mut lower = Some(cur);
        let cells = cells.map(|(sso, sizes)| (sso, sizes[r]));
        cur = synth_node(node, rb, &res.bands, &mut lower, line, down, fast, cells);
    }
    cur
}

/// A component of the output: its size and corner in an area at a reduced size, its depth and sign.
#[derive(Clone)]
pub(super) struct OutputSpec {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) ox: u32,
    pub(super) oy: u32,
    pub(super) precision: u8,
    pub(super) signed: bool,
}

impl OutputSpec {
    pub(super) fn component(&self, data: Vec<i32>) -> Component {
        Component {
            width: self.width,
            height: self.height,
            precision: self.precision,
            signed: self.signed,
            data,
        }
    }
}

fn main_mcc<'a>(
    cs: &'a Codestream,
    headers: &[&'a HeaderParams],
    index: u8,
) -> Vec<&'a part2::MccSegment> {
    let tile: Vec<_> = headers
        .iter()
        .flat_map(|h| h.part2.mcc.iter())
        .filter(|m| m.index == index)
        .collect();
    if !tile.is_empty() {
        return tile;
    }
    cs.main
        .part2
        .mcc
        .iter()
        .filter(|m| m.index == index)
        .collect()
}

fn mco_stages<'a>(cs: &'a Codestream, headers: &[&'a HeaderParams]) -> Option<&'a Vec<u8>> {
    if !cs.siz.is_part2() {
        return None;
    }
    headers
        .iter()
        .find_map(|h| h.part2.mco.as_ref())
        .or(cs.main.part2.mco.as_ref())
}

/// The codestream component an output component is made from, through the multi-component
/// transform's stages.
fn source_component(cs: &Codestream, mut j: usize) -> usize {
    if let Some(stages) = mco_stages(cs, &[]) {
        for &stage in stages.iter().rev() {
            let Ok(colls) = part2::mcc_collections(&main_mcc(cs, &[], stage)) else {
                break;
            };
            if let Some(coll) = colls.iter().find(|c| c.outputs.contains(&(j as u16))) {
                let pos = coll
                    .outputs
                    .iter()
                    .position(|&o| o as usize == j)
                    .unwrap_or(0);
                j = coll
                    .inputs
                    .get(pos)
                    .or(coll.inputs.first())
                    .map_or(j, |&i| i as usize);
            }
        }
    }
    j.min(cs.siz.components.len() - 1)
}

fn reduced_shifts(cs: &Codestream, c: usize, reduce: u32) -> (u32, u32) {
    if reduce == 0 {
        return (0, 0);
    }
    let Ok((_, levels)) = t2::tile_coding(cs, 0, c as u16) else {
        return (reduce, reduce);
    };
    levels
        .iter()
        .take(reduce as usize)
        .map(|l| geom::split_dirs(l.split))
        .fold((0, 0), |(a, b), (x, y)| (a + x, b + y))
}

/// The components a decode of `area` at `reduce` gives.
pub(super) fn output_specs(cs: &Codestream, reduce: u32, area: Rect) -> Vec<OutputSpec> {
    let siz = &cs.siz;
    let cbd = cs.main.part2.cbd.as_ref().filter(|_| siz.is_part2());
    let count = cbd.map_or(siz.components.len(), |c| c.count);
    (0..count)
        .map(|j| {
            let sc = source_component(cs, j);
            let comp = &siz.components[sc];
            let (dx, dy) = (comp.dx as u32, comp.dy as u32);
            let (hs, vs) = reduced_shifts(cs, sc, reduce);
            let ox = ceil_shift(area.x0.div_ceil(dx), hs);
            let oy = ceil_shift(area.y0.div_ceil(dy), vs);
            let (precision, signed) = match cbd {
                Some(c) => c.depth(j),
                None => (comp.precision, comp.signed),
            };
            let (precision, signed) = match find_nlt(cs, &[], j) {
                Some(n) if n.kind != NltKind::None => (n.precision, n.signed),
                _ => (precision, signed),
            };
            OutputSpec {
                width: ceil_shift(area.x1.div_ceil(dx), hs) - ox,
                height: ceil_shift(area.y1.div_ceil(dy), vs) - oy,
                ox,
                oy,
                precision,
                signed,
            }
        })
        .collect()
}

fn find_nlt<'a>(cs: &'a Codestream, headers: &[&'a HeaderParams], j: usize) -> Option<&'a Nlt> {
    if !cs.siz.is_part2() {
        return None;
    }
    let tile: Vec<&Nlt> = headers.iter().flat_map(|h| h.part2.nlt.iter()).collect();
    let main: Vec<&Nlt> = cs.main.part2.nlt.iter().collect();

    [
        (&tile, j as u16),
        (&tile, 0xFFFF),
        (&main, j as u16),
        (&main, 0xFFFF),
    ]
    .into_iter()
    .find_map(|(list, want)| list.iter().find(|n| n.component == want).copied())
}

/// The least and greatest value of a sample.
fn range(precision: u8, signed: bool) -> (i64, i64) {
    let p = precision.clamp(1, 38) as u32;
    if signed {
        (-(1i64 << (p - 1)), (1i64 << (p - 1)) - 1)
    } else {
        (0, (1i64 << p) - 1)
    }
}

fn nominal(precision: u8, signed: bool) -> f64 {
    let p = precision.clamp(1, 38) as i32;
    if signed {
        2f64.powi(p - 1) - 1.0
    } else {
        2f64.powi(p) - 1.0
    }
}

/// Binary complement to sign-magnitude (T.801 K.2.3) of a sample of `b` bits.
fn sign_magnitude(y: f64, b: u8, signed: bool) -> f64 {
    if y < 0.0 && signed {
        (-(2f64.powi(b.clamp(1, 38) as i32 - 1)) - y - 1.0).min(-1.0)
    } else {
        y
    }
}

/// A non-linear point transform applied to one sample (T.801 Annex K).
fn apply_nlt(n: &Nlt, y: f64, by: u8, sy: bool) -> f64 {
    match &n.kind {
        NltKind::None => y,
        NltKind::SignMagnitude => sign_magnitude(y, by, sy),
        NltKind::Gamma { e, s, t, a, b } => {
            let fy = nominal(by, sy);
            let fz = nominal(n.precision, n.signed);
            let ts = fy * t;
            let ss = fy / fz * s;
            let as_ = fy / fz.powf(*e) * a;
            let bs = fy * b;
            let mag = y.abs();
            let z = if mag <= ts {
                if ss == 0.0 { 0.0 } else { mag / ss }
            } else if as_ == 0.0 || *e == 0.0 {
                0.0
            } else {
                ((mag + bs) / as_).max(0.0).powf(1.0 / e)
            };
            if y < 0.0 { -z } else { z }
        }
        NltKind::Lut {
            dmin,
            dmax,
            bits,
            values,
        } => {
            let p = by.clamp(1, 38) as i32;
            let pz = n.precision.clamp(1, 38) as i32;
            // Tnlt 4 scales by powers of two, and its table holds output samples as they are.
            let (full, tmax, zmax) = match n.complement {
                true => (2f64.powi(p), 1.0, 1.0),
                false => (
                    2f64.powi(p) - 1.0,
                    2f64.powi(*bits as i32) - 1.0,
                    2f64.powi(pz) - 1.0,
                ),
            };
            let yn = if sy {
                (y + 2f64.powi(p - 1)) / full
            } else {
                y / full
            };
            let points = values.len();
            if points < 2 || dmax <= dmin {
                return 0.0;
            }
            let yn = yn.clamp(*dmin, *dmax);
            let step = (dmax - dmin) / (points - 1) as f64;
            let pos = (yn - dmin) / step;
            let k = (pos.floor() as usize).min(points - 2);
            let tk = values[k] as f64 / tmax;
            let tk1 = values[k + 1] as f64 / tmax;
            let zn = tk + (pos - k as f64) * (tk1 - tk);
            let z = zn * zmax;
            let z = if n.signed { z - 2f64.powi(pz - 1) } else { z };
            match n.complement {
                true => sign_magnitude(z.round(), n.precision, n.signed),
                false => z,
            }
        }
    }
}

fn mct_arrays<'a>(
    cs: &'a Codestream,
    headers: &[&'a HeaderParams],
) -> (Vec<&'a MctSegment>, Vec<&'a MctSegment>) {
    (
        headers.iter().flat_map(|h| h.part2.mct.iter()).collect(),
        cs.main.part2.mct.iter().collect(),
    )
}

fn array(
    lists: &(Vec<&MctSegment>, Vec<&MctSegment>),
    index: u8,
    kind: MctArray,
) -> Result<Option<Vec<f64>>> {
    if index == 0 {
        return Ok(None);
    }
    match part2::mct_array(&lists.0, index, kind) {
        Ok(v) => Ok(v),
        Err(_) => part2::mct_array(&lists.1, index, kind),
    }
}

fn apply_collection(
    cs: &Codestream,
    tile: u32,
    coll: &Collection,
    inputs: Vec<Samples>,
    lists: &(Vec<&MctSegment>, Vec<&MctSegment>),
) -> Result<Vec<Samples>> {
    let n = inputs.len();
    let m = coll.outputs.len();
    let len = inputs.iter().map(Samples::len).max().unwrap_or(0);
    let t = coll.t;
    let (ai, oi) = ((t & 0xFF) as u8, ((t >> 8) & 0xFF) as u8);
    let offsets = array(lists, oi, MctArray::Offset)?.unwrap_or_default();
    let off = |i: usize| offsets.get(i).copied().unwrap_or(0.0);
    let bad = |what: &str| Error::invalid("MCC", what.to_string());
    match coll.kind {
        1 if (t >> 16) & 1 == 0 => {
            let mat = array(lists, ai, MctArray::Decorrelation)?;
            if mat.as_ref().is_some_and(|v| v.len() < m * n) {
                return Err(bad("decorrelation array is too short"));
            }
            let x: Vec<Vec<f64>> = inputs.iter().map(Samples::floats).collect();
            Ok((0..m)
                .map(|i| {
                    let mut out = vec![off(i); len];
                    for (j, xj) in x.iter().enumerate() {
                        let c = match &mat {
                            Some(v) => v[i * n + j],
                            None => (i == j) as u8 as f64,
                        };
                        if c != 0.0 {
                            for (o, v) in out.iter_mut().zip(xj) {
                                *o += c * v;
                            }
                        }
                    }
                    Samples::Float(out)
                })
                .collect())
        }
        1 => {
            if n != m {
                return Err(bad(
                    "reversible decorrelation needs as many outputs as inputs",
                ));
            }
            let mat = array(lists, ai, MctArray::Decorrelation)?;
            let tm = |l: usize, i: usize| -> i64 {
                match &mat {
                    Some(v) => v.get(l * n + i).map_or(0, |x| x.round() as i64),
                    None => ((l < n && i == n - 1 - l) || (l == n && i == n - 1)) as i64,
                }
            };
            let mut p: Vec<Vec<i64>> = inputs.iter().map(Samples::ints).collect();
            for (s, pos) in (0..n).map(|l| (l, n - 1 - l)).chain([(n, n - 1)]) {
                let d = tm(s, pos);
                if d == 0 {
                    return Err(bad("zero scaling coefficient"));
                }
                let ad = d.abs();
                for k in 0..len {
                    let mut acc: i64 = 0;
                    for (i, pi) in p.iter().enumerate() {
                        if i != pos {
                            acc = acc.wrapping_add(tm(s, i).wrapping_mul(pi[k]));
                        }
                    }
                    let q = (2 * acc + ad).div_euclid(2 * ad);
                    let v = p[pos][k] - q;
                    p[pos][k] = if s == n && d < 0 { -v } else { v };
                }
            }
            Ok(p.into_iter()
                .enumerate()
                .map(|(i, v)| Samples::Long(v.into_iter().map(|x| x + off(i) as i64).collect()))
                .collect())
        }
        0 => {
            if n != m {
                return Err(bad("dependency transform needs as many outputs as inputs"));
            }
            let reversible = (t >> 16) & 1 != 0;
            let tri = array(lists, ai, MctArray::Dependency)?;
            if reversible {
                let coef = |i: usize, j: usize| -> i64 {
                    match &tri {
                        Some(v) => v
                            .get(i * (i + 1) / 2 - 1 + j)
                            .map_or(0, |x| x.round() as i64),
                        None => (i == j) as i64,
                    }
                };
                let mut w: Vec<Vec<i64>> = Vec::with_capacity(n);
                for (i, input) in inputs.iter().enumerate() {
                    let y: Vec<i64> = input
                        .ints()
                        .into_iter()
                        .map(|v| v + off(i) as i64)
                        .collect();
                    if i == 0 {
                        w.push(y);
                        continue;
                    }
                    let d = coef(i, i).max(1);
                    let out = (0..len)
                        .map(|k| {
                            let mut s = d / 2;
                            for (j, wj) in w.iter().enumerate() {
                                s = s.wrapping_add(coef(i, j).wrapping_mul(wj[k]));
                            }
                            s.div_euclid(d) + y[k]
                        })
                        .collect();
                    w.push(out);
                }
                Ok(w.into_iter().map(Samples::Long).collect())
            } else {
                let coef = |i: usize, j: usize| -> f64 {
                    tri.as_ref()
                        .and_then(|v| v.get(i * (i.max(1) - 1) / 2 + j))
                        .copied()
                        .unwrap_or(0.0)
                };
                let mut w: Vec<Vec<f64>> = Vec::with_capacity(n);
                for (i, input) in inputs.iter().enumerate() {
                    let mut out: Vec<f64> =
                        input.floats().into_iter().map(|v| v + off(i)).collect();
                    for (j, wj) in w.iter().enumerate() {
                        let c = coef(i, j);
                        for (o, v) in out.iter_mut().zip(wj) {
                            *o += c * v;
                        }
                    }
                    w.push(out);
                }
                Ok(w.into_iter().map(Samples::Float).collect())
            }
        }
        3 => {
            if n != m {
                return Err(bad("wavelet transform needs as many outputs as inputs"));
            }
            let kernel = atk_kernel(cs, tile, (t & 0xFF) as u8)?;
            let levels = (t >> 16) & 0x3F;
            if kernel.reversible() {
                let x: Vec<Vec<i64>> = inputs.iter().map(Samples::ints).collect();
                let cols: Vec<Vec<i64>> = (0..len)
                    .map(|k| {
                        let line: Vec<i64> =
                            x.iter().map(|v| v.get(k).copied().unwrap_or(0)).collect();
                        dwt::synth_levels(&line, coll.offset, levels, |b: &mut [i64], i0| {
                            kernel.synth_int(b, i0)
                        })
                    })
                    .collect();
                Ok((0..n)
                    .map(|i| {
                        Samples::Long(
                            cols.iter()
                                .map(|c| c.get(i).copied().unwrap_or(0).wrapping_add(off(i) as i64))
                                .collect(),
                        )
                    })
                    .collect())
            } else {
                let x: Vec<Vec<f64>> = inputs.iter().map(Samples::floats).collect();
                let cols: Vec<Vec<f64>> = (0..len)
                    .map(|k| {
                        let line: Vec<f64> =
                            x.iter().map(|v| v.get(k).copied().unwrap_or(0.0)).collect();
                        dwt::synth_levels(&line, coll.offset, levels, |b: &mut [f64], i0| {
                            kernel.synth_float(b, i0)
                        })
                    })
                    .collect();
                Ok((0..n)
                    .map(|i| {
                        Samples::Float(
                            cols.iter()
                                .map(|c| c.get(i).copied().unwrap_or(0.0) + off(i))
                                .collect(),
                        )
                    })
                    .collect())
            }
        }
        k => Err(bad(&format!("transform type {k}"))),
    }
}

/// A component's samples and the rectangle they cover, once it is decoded.
type Plane = Option<(Samples, Rect)>;

fn apply_mct(
    cs: &Codestream,
    tile: u32,
    headers: &[&HeaderParams],
    comps: Vec<(Samples, Rect)>,
    stages: &[u8],
) -> Result<Vec<Plane>> {
    let lists = mct_arrays(cs, headers);
    let mut cur: Vec<Plane> = comps.into_iter().map(Some).collect();
    for &stage in stages {
        let segs = main_mcc(cs, headers, stage);
        if segs.is_empty() {
            return Err(Error::invalid(
                "MCO",
                format!("refers to missing MCC {stage}"),
            ));
        }
        let colls = part2::mcc_collections(&segs)?;
        let fan: usize = colls.iter().map(|c| c.inputs.len() + c.outputs.len()).sum();
        if fan > 4 * 16384 {
            return Err(Error::invalid("MCC", "too many components in one stage"));
        }
        let size = colls
            .iter()
            .flat_map(|c| c.outputs.iter())
            .map(|&o| o as usize + 1)
            .max()
            .unwrap_or(0);
        let mut next: Vec<Plane> = vec![None; size];
        for coll in &colls {
            let rect = coll
                .inputs
                .iter()
                .find_map(|&i| cur.get(i as usize).and_then(|p| p.as_ref()).map(|p| p.1))
                .ok_or_else(|| Error::invalid("MCC", "collection has no input components"))?;
            let area = rect.width() as usize * rect.height() as usize;
            let inputs: Vec<Samples> = coll
                .inputs
                .iter()
                .map(|&i| match cur.get(i as usize).and_then(|p| p.as_ref()) {
                    Some((s, r)) if *r == rect => s.clone(),
                    _ => Samples::Int(vec![0; area]),
                })
                .collect();
            let outs = apply_collection(cs, tile, coll, inputs, &lists)?;
            for (&o, s) in coll.outputs.iter().zip(outs) {
                if let Some(slot) = next.get_mut(o as usize) {
                    *slot = Some((s, rect));
                }
            }
        }
        cur = next;
    }
    Ok(cur)
}

/// Width and height of each decoded component of `area` at `reduce`.
pub fn sizes(cs: &Codestream, reduce: u32, area: Rect) -> Vec<(u32, u32)> {
    output_specs(cs, reduce, area)
        .iter()
        .map(|s| (s.width, s.height))
        .collect()
}

/// The samples of an output, refused where they are more than the decoder makes.
pub(super) fn limit(specs: &[OutputSpec]) -> Result<u64> {
    let total: u64 = specs.iter().map(|s| s.width as u64 * s.height as u64).sum();
    if total > super::MAX_SAMPLES {
        return Err(Error::Unsupported {
            what: "image",
            detail: format!("{total} samples exceed the decoder limit"),
        });
    }
    Ok(total)
}

/// Decodes the reference-grid `area` at `reduce`; only code-blocks that reach it are decoded.
/// Unless `cs.strict`, damaged packets and tiles are skipped and returned as warnings.
pub fn decode(
    cs: &Codestream,
    data: &[u8],
    reduce: u32,
    area: Rect,
) -> Result<(Image, Vec<Error>)> {
    let specs = output_specs(cs, reduce, area);
    crate::reserve(limit(&specs)? * 4)?;
    let mut image = Image {
        components: specs
            .iter()
            .map(|s| s.component(vec![0; s.width as usize * s.height as usize]))
            .collect(),
    };
    let mut planes: Vec<&mut [i32]> = image
        .components
        .iter_mut()
        .map(|c| c.data.as_mut_slice())
        .collect();
    let warnings = crate::parallel(|| stream_planes(cs, data, reduce, area, &specs, &mut planes))?;
    Ok((image, warnings))
}

/// Decodes the reference-grid `area` at `reduce` straight into caller-owned component `planes`
/// matching the component specs returned for `(cs, reduce, area)`, skipping intermediate row
/// buffers and copies.
pub fn decode_planes(
    cs: &Codestream,
    data: &[u8],
    reduce: u32,
    area: Rect,
    planes: &mut [&mut [i32]],
) -> Result<Vec<Error>> {
    let specs = output_specs(cs, reduce, area);
    if planes.len() != specs.len() {
        return Err(Error::invalid(
            "planes",
            format!("expected {} planes, got {}", specs.len(), planes.len()),
        ));
    }
    for (j, (s, p)) in specs.iter().zip(planes.iter()).enumerate() {
        let want = s.width as usize * s.height as usize;
        if p.len() != want {
            return Err(Error::invalid(
                "planes",
                format!("component {j}: expected {want} samples, got {}", p.len()),
            ));
        }
    }
    crate::parallel(|| stream_planes(cs, data, reduce, area, &specs, planes))
}

/// Decodes like [`decode`], handing `sink` bands of whole rows from top to bottom; each band
/// holds the next rows of every component.
pub fn decode_stripes(
    cs: &Codestream,
    data: &[u8],
    reduce: u32,
    area: Rect,
    sink: &mut (dyn FnMut(&mut Image) -> Result<()> + Send),
) -> Result<Vec<Error>> {
    crate::parallel(|| stream(cs, data, reduce, area, None, &mut |o| sink(&mut o.image)))
}

/// Decodes like [`decode_stripes`] straight to interleaved samples, one byte each up to 8 bits
/// of precision, else two, big-endian when `big`; `sink` takes bands of whole rows. Meant for
/// one or three unsigned components of one size and depth that render as they are.
pub fn decode_bytes_stripes(
    cs: &Codestream,
    data: &[u8],
    reduce: u32,
    area: Rect,
    big: bool,
    sink: &mut (dyn FnMut(&[u8]) -> Result<()> + Send),
) -> Result<Vec<Error>> {
    crate::parallel(|| stream(cs, data, reduce, area, Some(big), &mut |o| sink(&o.bytes)))
}

/// A tile ready to decode: each component's coding, the headers that apply, and the transforms
/// across components that follow.
pub(super) struct Prep<'a> {
    pub(super) tile: &'a Tile,
    pub(super) codings: Vec<Coding<'a>>,
    pub(super) headers: Vec<&'a HeaderParams>,
    pub(super) stages: Option<&'a Vec<u8>>,
    pub(super) dco: Option<&'a Vec<f64>>,
    pub(super) mct3: bool,
    pub(super) sinks: Vec<Option<Fuse>>,
}

impl<'a> Prep<'a> {
    pub(super) fn new(
        cs: &'a Codestream,
        data: &'a [u8],
        tile: &'a Tile,
        reduce: u32,
        specs: &[OutputSpec],
    ) -> Result<Self> {
        let siz = &cs.siz;
        let codings: Vec<Coding> = (0..tile.components.len())
            .map(|c| Coding::new(cs, data, tile, c, reduce))
            .collect::<Result<_>>()?;
        let headers = t2::tile_headers(cs, tile.index);
        let mct = headers
            .iter()
            .find_map(|h| h.cod.as_ref())
            .or(cs.main.cod.as_ref())
            .map_or(0, |c| c.mct);
        let stages = mco_stages(cs, &headers).filter(|s| !s.is_empty());
        let dco = headers
            .iter()
            .find_map(|h| h.part2.dco.as_ref())
            .or(cs.main.part2.dco.as_ref())
            .filter(|_| siz.is_part2());
        let mut sinks = Vec::new();
        if stages.is_none() && dco.is_none() {
            sinks = (0..codings.len())
                .map(|j| {
                    let spec = specs.get(j)?;
                    let (by, sy) = depth(cs, j);
                    if find_nlt(cs, &headers, j).is_some_and(|n| n.kind != NltKind::None) {
                        return None;
                    }
                    let (lo, hi) = range(spec.precision, spec.signed);
                    let shift = if sy {
                        0.0
                    } else {
                        2f64.powi(by.clamp(1, 38) as i32 - 1)
                    };
                    Some(Fuse::new(shift, lo, hi))
                })
                .collect();
        }
        Ok(Prep {
            tile,
            mct3: mct == 1 && codings.len() >= 3,
            codings,
            headers,
            stages,
            dco,
            sinks,
        })
    }

    pub(super) fn layout(&self, area: Rect) -> Option<Vec<Window>> {
        let w = self
            .codings
            .iter()
            .map(|k| k.layout(area))
            .collect::<Option<Vec<_>>>()?;
        let same = |a: &Window, b: &Window| {
            a.need == b.need
                && a.res.last().map(|r| r.rect) == b.res.last().map(|r| r.rect)
                && a.plan.levels == b.plan.levels
        };
        (!self.mct3 || same(&w[0], &w[1]) && same(&w[0], &w[2])).then_some(w)
    }

    pub(super) fn finish(
        &self,
        cs: &Codestream,
        area: Rect,
        specs: &[OutputSpec],
        out: &[Rows<i32>],
    ) -> Result<()> {
        let lazy = self.decode(cs, area)?;
        self.put(cs, lazy, specs, out)
    }

    /// [`Prep::finish`] into rows of interleaved 8-bit pixels, which [`fuse_bytes`] must be
    /// able to write: where it is not, the decoded components come back for [`Prep::put`].
    pub(super) fn finish_bytes(
        &self,
        cs: &Codestream,
        area: Rect,
        specs: &[OutputSpec],
        out: &Rows<u8>,
    ) -> Result<Option<Vec<Option<Lazy>>>> {
        let lazy = self.decode(cs, area)?;
        if self.stages.is_none() && fuse_bytes(&lazy, out, specs, &self.sinks, self.mct3) {
            lazy.into_iter()
                .flatten()
                .for_each(|l| keep_samples(l.samples));
            return Ok(None);
        }
        Ok(Some(lazy))
    }

    /// Decodes the tile's components over `area`, each with its last level left to do where
    /// that can be done as the samples are written out.
    fn decode(&self, cs: &Codestream, area: Rect) -> Result<Vec<Option<Lazy>>> {
        // Whole tile-components are decoded into band and level buffers at once: refuse a
        // tile whose buffers would not fit rather than fail inside an allocation.
        let bytes: u64 = self
            .codings
            .iter()
            .filter_map(|k| k.window(area))
            .map(|(_, w)| {
                let area = |x: Rect| x.width() as u64 * x.height() as u64;
                // Bands, then each level's interleaved and lifted copies, in 8-byte samples.
                let one = |r: &Resolution| {
                    (r.bands.iter().map(|b| area(b.rect)).sum::<u64>() + 2 * area(r.rect)) * 8
                };
                w.iter().map(one).sum::<u64>()
            })
            .sum();
        crate::reserve_later(bytes)?;
        let lazy = self
            .codings
            .par_iter()
            .enumerate()
            .with_min_len(super::task(samples(self.tile.rect.intersect(&area))))
            .map(|(j, k)| {
                let sunk = self.sinks.get(j).is_some_and(Option::is_some);
                let mct = self.mct3 && j < 3;
                Some(decode_component(k, area, sunk && fixed_point(cs, k), mct))
            })
            .collect();
        Ok(lazy)
    }

    /// Writes components that [`Prep::decode`] decoded into the planes `out`.
    pub(super) fn put(
        &self,
        cs: &Codestream,
        mut lazy: Vec<Option<Lazy>>,
        specs: &[OutputSpec],
        out: &[Rows<i32>],
    ) -> Result<()> {
        let t = self.tile.index;
        if !self.sinks.is_empty() {
            let done = fuse_output(&lazy, out, specs, &self.sinks, self.mct3);
            for (l, d) in lazy.iter_mut().zip(done) {
                if let Some(l) = l.take_if(|_| d) {
                    keep_samples(l.samples);
                }
            }
        }
        // The colour transform and the Part 2 stages take samples of one width.
        let short = !self.mct3 && self.stages.is_none();
        let mut comps: Vec<Option<(Samples, Rect)>> = lazy
            .into_iter()
            .map(|c| c.map(|c| settle(c, short)))
            .collect();
        if self.mct3
            && let [Some(a), Some(b), Some(c), ..] = &mut comps[..]
        {
            inverse_mct3(a, b, c);
        }
        let outputs = match self.stages {
            Some(stages) => {
                let comps = comps
                    .into_iter()
                    .map(|c| {
                        c.ok_or(Error::Unsupported {
                            what: "tile",
                            detail: "component".into(),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                apply_mct(cs, t, &self.headers, comps, stages)?
            }
            None => comps,
        };
        for (j, o) in outputs.into_iter().enumerate() {
            let (Some((samples, rect)), Some(spec), Some(dst)) = (o, specs.get(j), out.get(j))
            else {
                continue;
            };
            let Some(p) = Place::new(rect, rect, spec) else {
                continue;
            };
            let (by, sy) = depth(cs, j);
            let shift = if self.stages.is_some() {
                0.0
            } else if let Some(d) = self.dco {
                d.get(j).copied().unwrap_or(0.0)
            } else if sy {
                0.0
            } else {
                2f64.powi(by.clamp(1, 38) as i32 - 1)
            };
            let nlt = find_nlt(cs, &self.headers, j).filter(|n| n.kind != NltKind::None);
            let (lo, hi) = range(spec.precision, spec.signed);
            let full = samples.len() == p.w * rect.height() as usize;
            let general = |k: usize| -> i64 {
                match (&samples, nlt) {
                    (Samples::Int(d), None) if shift.fract() == 0.0 => {
                        d.get(k).copied().unwrap_or(0) as i64 + shift as i64
                    }
                    (Samples::Long(d), None) if shift.fract() == 0.0 => {
                        d.get(k).copied().unwrap_or(0).saturating_add(shift as i64)
                    }
                    _ => {
                        let mut v = samples.get(k) + shift;
                        if let Some(n) = nlt {
                            // Tnlt 4 takes its input as synthesis leaves it.
                            let y = if n.complement { v } else { v.round() };
                            v = apply_nlt(n, y, by, sy);
                        }
                        v.round() as i64
                    }
                }
            };
            (0..p.rows)
                .into_par_iter()
                .with_min_len(super::task(p.n))
                .for_each(|y| {
                    let k0 = (p.sy + y) * p.w + p.sx;
                    let row = p.row(dst, y);
                    match (&samples, nlt) {
                        (Samples::Int(d), None) if shift.fract() == 0.0 && full => {
                            let sh = shift as i64;
                            for (o, &v) in row.iter_mut().zip(&d[k0..k0 + p.n]) {
                                *o = (v as i64 + sh).clamp(lo, hi) as i32;
                            }
                        }
                        (Samples::Long(d), None) if shift.fract() == 0.0 && full => {
                            let sh = shift as i64;
                            for (o, &v) in row.iter_mut().zip(&d[k0..k0 + p.n]) {
                                *o = v.saturating_add(sh).clamp(lo, hi) as i32;
                            }
                        }
                        (Samples::Short(d), None) if shift.fract() == 0.0 && full => {
                            let sh = shift as i64;
                            let src = &d[k0..k0 + p.n];
                            // In 32 bits where the range fits them: four lanes, not two.
                            match (i32::try_from(sh), i32::try_from(lo), i32::try_from(hi)) {
                                (Ok(sh), Ok(lo), Ok(hi)) if sh < 1 << 30 => {
                                    for (o, &v) in row.iter_mut().zip(src) {
                                        *o = (v as i32 + sh).clamp(lo, hi);
                                    }
                                }
                                _ => {
                                    for (o, &v) in row.iter_mut().zip(src) {
                                        *o = (v as i64 + sh).clamp(lo, hi) as i32;
                                    }
                                }
                            }
                        }
                        (Samples::Float(d), None) if full => {
                            for (o, &v) in row.iter_mut().zip(&d[k0..k0 + p.n]) {
                                *o = ((v + shift).round() as i64).clamp(lo, hi) as i32;
                            }
                        }
                        (Samples::Single(d), None) if full => {
                            let f = Fuse::new(shift, lo, hi);
                            super::simd::wide(
                                #[inline(always)]
                                || f32::put(row, &d[k0..k0 + p.n], &f),
                            );
                        }
                        _ => {
                            for (k, o) in (k0..).zip(row.iter_mut()) {
                                *o = general(k).clamp(lo, hi) as i32;
                            }
                        }
                    }
                });
        }
        Ok(())
    }
}

/// Depth and sign of output component `j`: from CBD where Part 2 gives it, else from SIZ.
fn depth(cs: &Codestream, j: usize) -> (u8, bool) {
    let siz = &cs.siz;
    match cs.main.part2.cbd.as_ref().filter(|_| siz.is_part2()) {
        Some(c) => c.depth(j),
        None => {
            let c = &siz.components[j.min(siz.components.len() - 1)];
            (c.precision, c.signed)
        }
    }
}

/// The inverse colour transform of the first three components (T.800 G.2.2, G.3.2).
fn inverse_mct3(a: &mut (Samples, Rect), b: &mut (Samples, Rect), c: &mut (Samples, Rect)) {
    fn run<T: Coef>(x: &mut [T], y: &mut [T], z: &mut [T]) {
        x.par_chunks_mut(4096)
            .zip(y.par_chunks_mut(4096))
            .zip(z.par_chunks_mut(4096))
            .with_min_len(super::task(4096))
            .for_each(|((x, y), z)| T::mct(x, y, z));
    }
    match (&mut a.0, &mut b.0, &mut c.0) {
        (Samples::Int(x), Samples::Int(y), Samples::Int(z)) => run(x, y, z),
        (Samples::Long(x), Samples::Long(y), Samples::Long(z)) => run(x, y, z),
        (Samples::Float(x), Samples::Float(y), Samples::Float(z)) => run(x, y, z),
        (Samples::Single(x), Samples::Single(y), Samples::Single(z)) => run(x, y, z),
        _ => {}
    }
}

/// Bits of a component from which reversible coefficients are lifted in 64 bits.
const LONG: u8 = 30;

/// Where in its interval a dequantised sample is put: the middle.
const RECON: f64 = 0.5;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trellis_reconstruction_follows_union_quantizers() {
        let mut s = 0;
        assert_eq!(tcq_value(&mut s, 3, 1.0), 5.0);
        assert_eq!(s, 4);
        assert_eq!(tcq_value(&mut s, 2, 1.0), 3.0 - 0.125);
        assert_eq!(s, 6);
        assert_eq!(tcq_value(&mut s, 1, 1.0), -1.0 + 0.125);
        assert_eq!(s, 3);
    }
}
