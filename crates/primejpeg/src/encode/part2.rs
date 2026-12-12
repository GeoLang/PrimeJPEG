//! Part 2 forward component and point transforms, and their marker segments.

use rayon::prelude::*;

use super::dwt;
use super::write::segment;
use crate::codestream::markers;
use crate::codestream::part2::{Atk, NltKind};
use crate::decode::geom::{self, Tree};
use crate::decode::{Component, Image};
use crate::error::{Error, Result};

/// Part 2 (ISO/IEC 15444-2) coding extensions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Extensions {
    /// Multiple component transform.
    pub mct: Option<Mct>,
    /// Further component transform stages, applied in order after `mct`. Every stage before
    /// the last must be reversible, since the next one takes integers.
    pub mct_stages: Vec<Mct>,
    /// Point transform the decoder applies last, to every component.
    pub nlt: Option<NltKind>,
    /// DC offset per component, in place of the level shift; with a component transform they
    /// go in its offset array.
    pub dco: Vec<i32>,
    /// Wavelet kernel in place of 5/3 or 9/7; its reversibility must match the coding.
    pub kernel: Option<Atk>,
    /// Split of each decomposition level, first level first: 1 both ways, 2 horizontal, 3 vertical.
    pub splits: Vec<u8>,
    /// Further splits of the detail subbands.
    pub detail_splits: Option<DetailSplits>,
    /// Selective bypass from the second (1), third (2) or fourth (3) bit-plane instead of the fifth.
    pub bypass: u8,
    /// Single sample overlap (T.801 I.3): the wavelet runs on cells of `2^x` by `2^y` samples
    /// of each tile-component that share their edge rows and columns, each cell on its own.
    pub sso: Option<(u8, u8)>,
    /// Tiles that overlap their neighbours by one column and one row (T.801 I.4): whether each
    /// reaches right rather than left, and down rather than up. The tile size must be a multiple
    /// of `2^levels` and of the sub-sampling, and the tile origin one more than such a multiple
    /// in a direction that reaches left or up, a multiple in the other.
    pub tile_overlap: Option<(bool, bool)>,
    /// Trellis coded quantisation (T.801 Annex D) of irreversible codings with the classic block
    /// coder.
    pub trellis: bool,
}

/// Further splits of the detail subbands of each decomposition level (arbitrary decomposition).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DetailSplits {
    /// Split depth per decomposition level, first level first, the last repeating: 1 leaves the
    /// detail subbands whole, 2 and 3 split them once or twice more.
    pub depth: Vec<u8>,
    /// Split of each detail subband in turn, depth first: 0 none, 1 both ways, 2 horizontal,
    /// 3 vertical. Empty splits each one both ways down to its depth.
    pub splits: Vec<u8>,
}

/// Multiple component transform on a collection of components.
#[derive(Debug, Clone, PartialEq)]
pub struct Mct {
    /// Transform.
    pub kind: MctKind,
    /// Components it applies to, in order; empty for all.
    pub components: Vec<usize>,
}

/// Multiple component transform type.
#[derive(Debug, Clone, PartialEq)]
pub enum MctKind {
    /// Irreversible decorrelation by the rows of this forward matrix.
    Matrix(Vec<Vec<f64>>),
    /// Reversible decorrelation by n + 1 rows of integer lifting coefficients, as signalled.
    Lifting(Vec<Vec<i32>>),
    /// Prediction of each component from those before it; reversible under lossless coding.
    Dependency,
    /// Wavelet across components with this many levels: 5/3 under lossless coding, else 9/7.
    Wavelet(u8),
}

impl Extensions {
    /// No extension is used.
    pub fn is_empty(&self) -> bool {
        *self == Extensions::default()
    }

    pub(crate) fn rsiz(&self) -> u16 {
        let mut r = 0x8000;
        if !self.dco.is_empty() {
            r |= 0x0001;
        }
        if !self.splits.is_empty() || self.detail_splits.is_some() {
            r |= 0x0020;
        }
        if let Some(k) = &self.kernel {
            r |= if k.whole_sample { 0x00C0 } else { 0x0040 };
        }
        if self.mct.is_some() {
            r |= 0x0100;
        }
        if self.nlt.is_some() {
            r |= 0x0200;
        }
        if self.trellis {
            r |= 0x0004;
        }
        if self.sso.is_some() || self.tile_overlap.is_some() {
            r |= 0x0010;
        }
        r
    }
}

pub(crate) struct Prepared {
    pub(crate) image: Image,
    pub(crate) floats: Vec<bool>,
    pub(crate) segments: Vec<u8>,
}

fn bad(d: impl Into<String>) -> Error {
    Error::invalid("encoder options", d)
}

fn offset(c: &Component) -> i64 {
    if c.signed { 0 } else { 1 << (c.precision - 1) }
}

pub(crate) fn prepare(
    image: &Image,
    ext: &Extensions,
    reversible: bool,
    levels: u8,
) -> Result<Prepared> {
    let n = image.components.len();
    let mut out = Prepared {
        image: image.clone(),
        floats: vec![false; n],
        segments: Vec::new(),
    };
    if !ext.splits.is_empty() {
        if ext.splits.len() > 32 || ext.splits.iter().any(|s| !(1..=3).contains(s)) {
            return Err(bad("splits are 1, 2 or 3, at most 32 levels"));
        }
        let mut body = vec![0, 1, ext.splits.len() as u8];
        body.extend(two_bit_string(&ext.splits));
        segment(&mut out.segments, markers::DFS, &body);
    }
    if let Some(d) = &ext.detail_splits {
        if d.depth.is_empty()
            || d.depth.len() > 32
            || d.splits.len() > 255
            || d.depth.iter().any(|v| !(1..=3).contains(v))
            || d.splits.iter().any(|&v| v > 3)
        {
            return Err(bad(
                "detail split depths are 1 to 3 and splits 0 to 3, at most 32 and 255",
            ));
        }
        let structure = full_structure(levels, &ext.splits, d);
        if structure.len() > 255 {
            return Err(bad("the detail splits need more than 255 split codes"));
        }
        let mut body = vec![1, d.depth.len() as u8];
        body.extend(two_bit_string(&d.depth));
        body.push(structure.len() as u8);
        body.extend(two_bit_string(&structure));
        segment(&mut out.segments, markers::ADS, &body);
    }
    if let Some(k) = &ext.kernel {
        segment(&mut out.segments, markers::ATK, &atk_body(k)?);
    }

    if let Some(kind) = &ext.nlt {
        nlt(&mut out, kind)?;
    }
    if !ext.dco.is_empty() && ext.mct.is_none() {
        dco(&mut out, &ext.dco)?;
    }
    if let Some(first) = &ext.mct {
        let depths: Vec<u8> = out
            .image
            .components
            .iter()
            .map(|c| depth_byte(c.precision, c.signed))
            .collect();
        let stages: Vec<&Mct> = std::iter::once(first).chain(&ext.mct_stages).collect();
        if stages.len() > 255 {
            return Err(bad("at most 255 component transform stages"));
        }
        let mut base = 0u8;
        for (s, m) in stages.iter().enumerate() {
            let last = s + 1 == stages.len();
            let dco = if s == 0 { &ext.dco[..] } else { &[] };
            base = mct(&mut out, m, reversible, (s as u8 + 1, base), last, dco)?;
        }
        let mut mco = vec![stages.len() as u8];
        mco.extend((1..=stages.len() as u8).rev());
        segment(&mut out.segments, markers::MCO, &mco);
        let n = out.image.components.len();
        let mut cbd = (n as u16).to_be_bytes().to_vec();
        cbd.extend(depths);
        segment(&mut out.segments, markers::CBD, &cbd);
    } else if !ext.mct_stages.is_empty() {
        return Err(bad("component transform stages need a first transform"));
    }
    Ok(out)
}

/// Every split code the decomposition reads, level by level, so that no decoder has to extend
/// a short list.
fn full_structure(levels: u8, dfs: &[u8], d: &DetailSplits) -> Vec<u8> {
    fn put(t: &Tree, depth: u8, max: u8, out: &mut Vec<u8>) {
        if depth >= max {
            return;
        }
        match t {
            Tree::Leaf => out.push(0),
            Tree::Split(code, kids) => {
                out.push(*code);
                for k in kids.iter().rev() {
                    put(k, depth + 1, max, out);
                }
            }
        }
    }
    let mut out = Vec::new();
    for (lev, level) in geom::decomposition(levels as u32, dfs, &d.depth, &d.splits)
        .iter()
        .enumerate()
    {
        let max = d
            .depth
            .get(lev)
            .or(d.depth.last())
            .copied()
            .unwrap_or(1)
            .min(3);
        for t in level.details.iter().rev() {
            put(t, 1, max, &mut out);
        }
    }
    out
}

fn two_bit_string(v: &[u8]) -> Vec<u8> {
    v.chunks(4)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0, |b, (i, &x)| b | (x & 3) << (6 - 2 * i))
        })
        .collect()
}

fn atk_body(k: &Atk) -> Result<Vec<u8>> {
    if k.index < 2 || k.steps.is_empty() || k.steps.len() > 255 {
        return Err(bad(
            "a kernel needs an index of 2 or more and 1 to 255 steps",
        ));
    }
    let ints = k.reversible
        && k.steps.iter().all(|s| {
            std::iter::once(&s.beta)
                .chain(&s.coeffs)
                .all(|&c| c.fract() == 0.0 && c.abs() <= i16::MAX as f64)
        });
    let ty: u16 = if ints { 1 } else { 3 };
    let number = |b: &mut Vec<u8>, v: f64| {
        if ints {
            b.extend((v as i16).to_be_bytes());
        } else {
            b.extend(v.to_bits().to_be_bytes());
        }
    };
    let s = k.index as u16
        | ty << 8
        | u16::from(k.whole_sample) << 11
        | u16::from(k.reversible) << 12
        | u16::from(k.odd_first) << 13
        | u16::from(k.symmetric_extension) << 14;
    let mut b = s.to_be_bytes().to_vec();
    if !k.reversible {
        number(&mut b, k.k);
    }
    b.push(k.steps.len() as u8);
    for step in &k.steps {
        match step.offset {
            Some(o) if !k.whole_sample => b.push(o as u8),
            None if k.whole_sample => {}
            _ => {
                return Err(bad(
                    "step offsets are given exactly for non-symmetric kernels",
                ));
            }
        }
        if k.reversible {
            b.push(step.epsilon);
            number(&mut b, step.beta);
        }
        if step.coeffs.is_empty() || step.coeffs.len() > 255 {
            return Err(bad("a kernel step needs 1 to 255 coefficients"));
        }
        b.push(step.coeffs.len() as u8);
        for &c in &step.coeffs {
            number(&mut b, c);
        }
    }
    Ok(b)
}

fn uniform(image: &Image) -> bool {
    let c0 = &image.components[0];
    image
        .components
        .iter()
        .all(|c| (c.precision, c.signed) == (c0.precision, c0.signed))
}

fn depth_byte(precision: u8, signed: bool) -> u8 {
    (precision - 1) | u8::from(signed) << 7
}

fn nlt(out: &mut Prepared, kind: &NltKind) -> Result<()> {
    let image = &mut out.image;
    let scopes: Vec<(u16, usize)> = if uniform(image) {
        vec![(0xFFFF, 0)]
    } else {
        (0..image.components.len()).map(|c| (c as u16, c)).collect()
    };
    for (scope, c) in scopes {
        let comp = &image.components[c];
        let mut body = scope.to_be_bytes().to_vec();
        body.push(depth_byte(comp.precision, comp.signed));
        nlt_params(&mut body, kind)?;
        segment(&mut out.segments, markers::NLT, &body);
    }
    for c in &mut image.components {
        let inverse = inverse_nlt(kind, c.precision, c.signed)?;
        c.data.par_iter_mut().for_each(|v| *v = inverse(*v));
    }
    Ok(())
}

fn fixed_8_16(b: &mut Vec<u8>, v: f64) -> Result<()> {
    if !(0.0..256.0).contains(&v) {
        return Err(bad(format!("gamma parameter {v} is outside 0 to 256")));
    }
    let f = (v * 65536.0).round() as u32;
    b.extend(&f.to_be_bytes()[1..]);
    Ok(())
}

fn nlt_params(b: &mut Vec<u8>, kind: &NltKind) -> Result<()> {
    match kind {
        NltKind::None => b.push(0),
        NltKind::Gamma { e, s, t, a, b: off } => {
            b.push(1);
            for v in [*e, *s, *t, *a, *off] {
                fixed_8_16(b, v)?;
            }
        }
        NltKind::Lut {
            dmin,
            dmax,
            bits,
            values,
        } => {
            if !(2..=65536).contains(&values.len()) || !(1..=32).contains(bits) {
                return Err(bad(
                    "a lookup table needs 2 to 65536 points of 1 to 32 bits",
                ));
            }
            if !(0.0..=1.0).contains(dmin) || !(0.0..=1.0).contains(dmax) || dmin >= dmax {
                return Err(bad("lookup table domain"));
            }
            b.push(2);
            b.extend((values.len() as u16 - 1).to_be_bytes());
            for d in [dmin, dmax] {
                b.extend(((d * u32::MAX as f64).round() as u32).to_be_bytes());
            }
            b.push(*bits);
            for &v in values {
                match bits {
                    1..=8 => b.push(v as u8),
                    9..=16 => b.extend((v as u16).to_be_bytes()),
                    _ => b.extend(v.to_be_bytes()),
                }
            }
        }
        NltKind::SignMagnitude => b.push(3),
    }
    Ok(())
}

fn nominal(precision: u8, signed: bool) -> f64 {
    let p = precision as i32;
    if signed {
        2f64.powi(p - 1) - 1.0
    } else {
        2f64.powi(p) - 1.0
    }
}

type Inverse = Box<dyn Fn(i32) -> i32 + Sync>;

fn inverse_nlt(kind: &NltKind, p: u8, signed: bool) -> Result<Inverse> {
    let (lo, hi) = if signed {
        (-(1i64 << (p - 1)), (1i64 << (p - 1)) - 1)
    } else {
        (0, (1i64 << p) - 1)
    };
    let clamp = move |y: f64| (y.round() as i64).clamp(lo, hi) as i32;
    Ok(match kind.clone() {
        NltKind::None => Box::new(|z| z),
        NltKind::SignMagnitude => {
            if !signed {
                return Err(bad("the sign-magnitude transform needs signed samples"));
            }
            let top = 1i64 << (p - 1);
            Box::new(move |z| {
                if z < 0 {
                    (-top - z as i64 - 1) as i32
                } else {
                    z
                }
            })
        }
        NltKind::Gamma { e, s, t, a, b } => {
            let f = nominal(p, signed);
            let (ts, as_, bs) = (f * t, f / f.powf(e) * a, f * b);
            Box::new(move |z| {
                let m = (z as f64).abs();
                let y = if m * s <= ts {
                    m * s
                } else {
                    as_ * m.powf(e) - bs
                };
                clamp(if z < 0 { -y } else { y })
            })
        }
        NltKind::Lut {
            dmin,
            dmax,
            bits,
            values,
        } => {
            let rising = values.windows(2).all(|w| w[0] <= w[1]);
            if !rising && !values.windows(2).all(|w| w[0] >= w[1]) {
                return Err(bad("a lookup table must be monotonic"));
            }
            let tmax = 2f64.powi(bits as i32) - 1.0;
            let full = 2f64.powi(p as i32) - 1.0;
            let half = if signed { 2f64.powi(p as i32 - 1) } else { 0.0 };
            let step = (dmax - dmin) / (values.len() - 1) as f64;
            let t: Vec<f64> = values.iter().map(|&v| v as f64 / tmax).collect();
            Box::new(move |z| {
                let zn = (z as f64 + half) / full;
                let i = if rising {
                    t.partition_point(|&v| v < zn)
                } else {
                    t.partition_point(|&v| v > zn)
                };
                let k = i.saturating_sub(1).min(t.len() - 2);
                let span = t[k + 1] - t[k];
                let f = if span == 0.0 {
                    0.0
                } else {
                    ((zn - t[k]) / span).clamp(0.0, 1.0)
                };
                clamp((dmin + (k as f64 + f) * step) * full - half)
            })
        }
    })
}

fn dco(out: &mut Prepared, offsets: &[i32]) -> Result<()> {
    let image = &mut out.image;
    if offsets.len() != image.components.len() {
        return Err(bad("give one DC offset per component"));
    }
    for (c, &d) in image.components.iter_mut().zip(offsets) {
        let delta = (d as i64 - offset(c)) as i32;
        c.data.par_iter_mut().for_each(|v| *v -= delta);
    }
    let narrow = offsets.iter().all(|&d| i16::try_from(d).is_ok());
    let mut body = vec![if narrow { 1 } else { 3 }];
    for &d in offsets {
        if narrow {
            body.extend((d as i16).to_be_bytes());
        } else {
            body.extend((d as f64).to_bits().to_be_bytes());
        }
    }
    segment(&mut out.segments, markers::DCO, &body);
    Ok(())
}

enum Planes {
    Int(Vec<Vec<i64>>),
    Float(Vec<Vec<f64>>),
}

struct Forward {
    planes: Planes,
    kind: u8,
    t: u32,
    array: Option<(u16, Vec<u8>)>,
}

/// Applies one forward stage as MCC `stage`, with its arrays from index `base + 1` on, and
/// returns the last array index it used.
fn mct(
    out: &mut Prepared,
    m: &Mct,
    reversible: bool,
    (stage, base): (u8, u8),
    last: bool,
    dco: &[i32],
) -> Result<u8> {
    let n = out.image.components.len();
    let list: Vec<usize> = if m.components.is_empty() {
        (0..n).collect()
    } else {
        m.components.clone()
    };
    let mut seen = vec![false; n];
    for &c in &list {
        if c >= n || std::mem::replace(&mut seen[c], true) {
            return Err(bad(format!(
                "transform component {c} is missing or repeated"
            )));
        }
    }
    let comps = &out.image.components;
    let first = &comps[list[0]];
    if list
        .iter()
        .any(|&c| (comps[c].width, comps[c].height) != (first.width, first.height))
    {
        return Err(bad("transformed components differ in size"));
    }
    if !dco.is_empty() && dco.len() != n {
        return Err(bad("give one DC offset per component"));
    }
    let offset = |c: usize| {
        dco.get(c)
            .map_or_else(|| offset(&comps[c]), |&d| i64::from(d))
    };
    let offsets: Vec<i64> = list.iter().map(|&c| offset(c)).collect();
    let x: Vec<Vec<i64>> = list
        .iter()
        .zip(&offsets)
        .map(|(&c, &o)| comps[c].data.iter().map(|&v| v as i64 - o).collect())
        .collect();
    let fwd = match &m.kind {
        MctKind::Matrix(f) => matrix(f, &x)?,
        MctKind::Lifting(t) => lifting(t, x)?,
        MctKind::Dependency => dependency(x, &offsets, reversible),
        MctKind::Wavelet(levels) => wavelet(x, *levels, reversible),
    };
    if !last && matches!(fwd.planes, Planes::Float(_)) {
        return Err(bad(
            "only the last component transform stage may be irreversible",
        ));
    }
    let index = |k: usize| -> Result<u16> {
        u8::try_from(base as usize + k)
            .map(u16::from)
            .map_err(|_| bad("component transform stages need more than 255 arrays"))
    };
    let mut collections = Vec::new();
    let mut arrays: Vec<(u16, Vec<u8>)> = Vec::new();
    let t = match &fwd.array {
        Some((imct, data)) => {
            arrays.push((imct & 0xFF00 | index(1)?, data.clone()));
            fwd.t & !0xFF | u32::from(index(1)?)
        }
        None => fwd.t,
    };
    arrays.push((2 << 8 | 1 << 10 | index(2)?, i32_bytes(&offsets)));
    collections.push(collection(
        fwd.kind,
        &list,
        t | u32::from(index(2)?) << 8,
        0,
        n,
    ));
    let mut rest: Vec<(u32, u32, i64, Vec<usize>)> = Vec::new();
    for c in (0..n).filter(|&c| !seen[c]) {
        let k = &comps[c];
        let key = (k.width, k.height, offset(c));
        match rest.iter_mut().find(|r| (r.0, r.1, r.2) == key) {
            Some(r) => r.3.push(c),
            None => rest.push((key.0, key.1, key.2, vec![c])),
        }
    }
    if rest.len() > 252 {
        return Err(bad("too many untransformed component groups"));
    }
    for (g, (_, _, o, cs)) in rest.iter().enumerate() {
        let index = index(g + 3)?;
        arrays.push((2 << 8 | 1 << 10 | index, i32_bytes(&vec![*o; cs.len()])));
        collections.push(collection(0, cs, 1 << 16 | u32::from(index) << 8, 0, n));
    }
    let apart: Vec<(usize, i32)> = rest
        .iter()
        .flat_map(|r| r.3.iter().map(|&c| (c, r.2 as i32)))
        .collect();
    let comps = &mut out.image.components;
    for (c, o) in apart {
        let k = &mut comps[c];
        k.data.iter_mut().for_each(|v| *v -= o);
        k.signed = true;
    }
    match fwd.planes {
        Planes::Int(planes) => {
            for (&c, p) in list.iter().zip(planes) {
                let k = &mut comps[c];
                k.precision = int_bits(&p)?;
                k.signed = true;
                k.data = p.into_iter().map(|v| v as i32).collect();
            }
        }
        Planes::Float(planes) => {
            for (&c, p) in list.iter().zip(planes) {
                let k = &mut comps[c];
                let m = p.iter().fold(0f64, |m, v| m.max(v.abs()));
                k.precision = int_bits(&[m.ceil() as i64])?;
                k.signed = true;
                k.data = p.into_iter().map(|v| (v as f32).to_bits() as i32).collect();
                out.floats[c] = true;
            }
        }
    }
    let segs = &mut out.segments;
    for (imct, data) in &arrays {
        fragments(segs, markers::MCT, &imct.to_be_bytes(), data);
    }
    let mut body = (collections.len() as u16).to_be_bytes().to_vec();
    body.extend(collections.concat());
    fragments(segs, markers::MCC, &[stage], &body);
    index(rest.len() + 2).map(|i| i as u8)
}

fn int_bits(p: &[i64]) -> Result<u8> {
    let m = p.iter().fold(0u64, |m, v| m.max(v.unsigned_abs()));
    let bits = 65 - m.leading_zeros();
    if bits > 31 {
        return Err(bad(
            "the component transform output needs more than 31 bits",
        ));
    }
    Ok(bits.max(2) as u8)
}

fn i32_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|&x| (x as i32).to_be_bytes()).collect()
}

fn indices(b: &mut Vec<u8>, list: &[usize], n: usize) {
    let wide = n > 256;
    b.extend((list.len() as u16 | u16::from(wide) << 15).to_be_bytes());
    for &c in list {
        if wide {
            b.extend((c as u16).to_be_bytes());
        } else {
            b.push(c as u8);
        }
    }
}

fn collection(kind: u8, list: &[usize], t: u32, omcc: u32, n: usize) -> Vec<u8> {
    let mut b = vec![kind];
    indices(&mut b, list, n);
    indices(&mut b, list, n);
    b.extend(&t.to_be_bytes()[1..]);
    if kind == 3 {
        b.extend(omcc.to_be_bytes());
    }
    b
}

fn fragments(out: &mut Vec<u8>, marker: u16, head: &[u8], data: &[u8]) {
    let chunks: Vec<&[u8]> = data.chunks(65000).collect();
    let chunks = if chunks.is_empty() {
        vec![&[][..]]
    } else {
        chunks
    };
    for (z, chunk) in chunks.iter().enumerate() {
        let mut body = (z as u16).to_be_bytes().to_vec();
        body.extend(head);
        if z == 0 {
            body.extend((chunks.len() as u16 - 1).to_be_bytes());
        }
        body.extend(*chunk);
        segment(out, marker, &body);
    }
}

fn invert(m: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = m.len();
    let mut a: Vec<Vec<f64>> = m
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut row = r.clone();
            row.extend((0..n).map(|j| f64::from(u8::from(i == j))));
            row
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let d = a[col][col];
        a[col].iter_mut().for_each(|v| *v /= d);
        let row = a[col].clone();
        for (r, other) in a.iter_mut().enumerate() {
            let f = other[col];
            if r != col && f != 0.0 {
                other.iter_mut().zip(&row).for_each(|(v, p)| *v -= f * p);
            }
        }
    }
    Some(a.into_iter().map(|r| r[n..].to_vec()).collect())
}

fn matrix(f: &[Vec<f64>], x: &[Vec<i64>]) -> Result<Forward> {
    let n = x.len();
    if f.len() != n || f.iter().any(|r| r.len() != n) {
        return Err(bad(format!("the matrix must be {n}x{n}")));
    }
    let singular = || bad("the matrix is singular");
    let inv: Vec<Vec<f64>> = invert(f)
        .ok_or_else(singular)?
        .into_iter()
        .map(|r| r.into_iter().map(|v| v as f32 as f64).collect())
        .collect();
    let fwd = invert(&inv).ok_or_else(singular)?;
    let len = x[0].len();
    let planes = fwd
        .par_iter()
        .map(|row| {
            (0..len)
                .map(|k| row.iter().zip(x).map(|(c, xj)| c * xj[k] as f64).sum())
                .collect()
        })
        .collect();
    let data = inv
        .iter()
        .flatten()
        .flat_map(|&v| (v as f32).to_bits().to_be_bytes())
        .collect();
    Ok(Forward {
        planes: Planes::Float(planes),
        kind: 1,
        t: 1,
        array: Some((1 << 8 | 2 << 10 | 1, data)),
    })
}

fn rounded(acc: i64, d: i64) -> i64 {
    let ad = d.abs();
    (2 * acc + ad).div_euclid(2 * ad)
}

fn lifting(t: &[Vec<i32>], mut p: Vec<Vec<i64>>) -> Result<Forward> {
    let n = p.len();
    if t.len() != n + 1 || t.iter().any(|r| r.len() != n) {
        return Err(bad(format!(
            "reversible lifting needs {} rows of {n} integers",
            n + 1
        )));
    }
    let steps: Vec<(usize, usize)> = (0..n).map(|l| (l, n - 1 - l)).chain([(n, n - 1)]).collect();
    if steps.iter().any(|&(s, pos)| t[s][pos] == 0) {
        return Err(bad("a lifting step has a zero scaling coefficient"));
    }
    for &(s, pos) in steps.iter().rev() {
        let d = t[s][pos] as i64;
        let flip = s == n && d < 0;
        let (target, others): (Vec<_>, Vec<_>) =
            p.iter_mut().enumerate().partition(|(i, _)| *i == pos);
        let target = target.into_iter().next().expect("lifting position").1;
        target.par_iter_mut().enumerate().for_each(|(k, v)| {
            let acc = others.iter().fold(0i64, |a, (i, pi)| {
                a.wrapping_add((t[s][*i] as i64).wrapping_mul(pi[k]))
            });
            let base = if flip { -*v } else { *v };
            *v = base + rounded(acc, d);
        });
    }
    let narrow = t.iter().flatten().all(|&v| i16::try_from(v).is_ok());
    let data = t
        .iter()
        .flatten()
        .flat_map(|&v| {
            if narrow {
                (v as i16).to_be_bytes().to_vec()
            } else {
                v.to_be_bytes().to_vec()
            }
        })
        .collect();
    Ok(Forward {
        planes: Planes::Int(p),
        kind: 1,
        t: 1 << 16 | 1,
        array: Some((1 << 8 | u16::from(!narrow) << 10 | 1, data)),
    })
}

fn predictors(x: &[Vec<i64>], i: usize) -> Vec<f64> {
    let len = x[0].len();
    let stride = (len / 65536).max(1);
    let mean =
        |v: &[i64]| v.iter().step_by(stride).sum::<i64>() as f64 / len.div_ceil(stride) as f64;
    let means: Vec<f64> = x[..=i].iter().map(|v| mean(v)).collect();
    let cov = |a: usize, b: usize| {
        (0..len)
            .step_by(stride)
            .map(|k| (x[a][k] as f64 - means[a]) * (x[b][k] as f64 - means[b]))
            .sum::<f64>()
    };
    let gram: Vec<Vec<f64>> = (0..i)
        .map(|a| (0..i).map(|b| cov(a, b)).collect())
        .collect();
    let rhs: Vec<f64> = (0..i).map(|a| cov(a, i)).collect();
    invert(&gram).map_or(vec![0.0; i], |g| {
        g.iter()
            .map(|r| r.iter().zip(&rhs).map(|(a, b)| a * b).sum())
            .collect()
    })
}

const DEPENDENCY_SCALE: i64 = 256;

fn dependency(x: Vec<Vec<i64>>, offsets: &[i64], reversible: bool) -> Forward {
    let n = x.len();
    let w: Vec<Vec<i64>> = x
        .iter()
        .zip(offsets)
        .map(|(v, &o)| v.iter().map(|&s| s + o).collect())
        .collect();
    let weights: Vec<Vec<f64>> = (0..n).map(|i| predictors(&x, i)).collect();
    if reversible {
        let coef: Vec<Vec<i64>> = weights
            .iter()
            .map(|r| {
                r.iter()
                    .map(|&c| {
                        ((c * DEPENDENCY_SCALE as f64).round() as i64).clamp(-(1 << 20), 1 << 20)
                    })
                    .collect()
            })
            .collect();
        let planes = (0..n)
            .map(|i| {
                (0..w[i].len())
                    .map(|k| {
                        let s = (0..i).fold(DEPENDENCY_SCALE / 2, |s, j| s + coef[i][j] * w[j][k]);
                        w[i][k] - offsets[i] - s.div_euclid(DEPENDENCY_SCALE)
                    })
                    .collect()
            })
            .collect();
        let data: Vec<i64> = (1..n)
            .flat_map(|i| coef[i].iter().copied().chain([DEPENDENCY_SCALE]))
            .collect();
        return Forward {
            planes: Planes::Int(planes),
            kind: 0,
            t: 1 << 16 | 1,
            array: Some((1 << 10 | 1, i32_bytes(&data))),
        };
    }
    let coef: Vec<Vec<f64>> = weights
        .iter()
        .map(|r| r.iter().map(|&c| c as f32 as f64).collect())
        .collect();
    let planes = (0..n)
        .map(|i| {
            (0..w[i].len())
                .map(|k| {
                    let p: f64 = (0..i).map(|j| coef[i][j] * w[j][k] as f64).sum();
                    x[i][k] as f64 - p
                })
                .collect()
        })
        .collect();
    let data = coef[1..]
        .iter()
        .flatten()
        .flat_map(|&v| (v as f32).to_bits().to_be_bytes())
        .collect();
    Forward {
        planes: Planes::Float(planes),
        kind: 0,
        t: 1,
        array: Some((2 << 10 | 1, data)),
    }
}

fn levels_of<T: Copy>(line: &mut [T], levels: u8, analyze: impl Fn(&mut [T], u32)) -> Vec<T> {
    let mut low = line.to_vec();
    let mut highs = Vec::with_capacity(levels as usize);
    for _ in 0..levels {
        analyze(&mut low, 0);
        let (l, h): (Vec<_>, Vec<_>) = low.iter().enumerate().partition(|(i, _)| i % 2 == 0);
        highs.push(h.into_iter().map(|(_, &v)| v).collect::<Vec<T>>());
        low = l.into_iter().map(|(_, &v)| v).collect();
    }
    low.into_iter()
        .chain(highs.into_iter().rev().flatten())
        .collect()
}

fn wavelet(x: Vec<Vec<i64>>, levels: u8, reversible: bool) -> Forward {
    let (n, len) = (x.len(), x[0].len());
    let levels = levels.min(63);
    let columns = |k: usize| x.iter().map(move |v| v[k]);
    let transpose = |cols: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| cols.iter().map(|c| c[i]).collect())
            .collect()
    };
    let t = u32::from(reversible) | (levels as u32) << 16;
    if reversible {
        let cols: Vec<Vec<i32>> = (0..len)
            .into_par_iter()
            .map(|k| {
                let mut line: Vec<i32> = columns(k).map(|v| v as i32).collect();
                levels_of(&mut line, levels, dwt::analyze_53)
            })
            .collect();
        let planes = (0..n)
            .map(|i| cols.iter().map(|c| c[i] as i64).collect())
            .collect();
        return Forward {
            planes: Planes::Int(planes),
            kind: 3,
            t,
            array: None,
        };
    }
    let cols: Vec<Vec<f64>> = (0..len)
        .into_par_iter()
        .map(|k| {
            let mut line: Vec<f64> = columns(k).map(|v| v as f64).collect();
            levels_of(&mut line, levels, dwt::analyze_97)
        })
        .collect();
    Forward {
        planes: Planes::Float(transpose(cols)),
        kind: 3,
        t,
        array: None,
    }
}
/// Trellis coded quantisation of a code-block (T.801 D.3): the indices of `block`, in raster
/// order `w` wide, whose reconstruction by D.4.1 at trellis step `delta` comes closest to it.
pub(crate) fn trellis(block: &[f32], w: usize, delta: f64) -> Vec<i32> {
    use crate::decode::image::{scan_order, tcq_value};
    let order = scan_order(w, block.len() / w.max(1));
    let mut cost = [f64::INFINITY; 8];
    cost[0] = 0.0;
    // The state each stage's survivor came from, and the index that led on from it.
    let mut back = vec![[(0u8, 0i32); 8]; order.len()];
    for (k, &at) in order.iter().enumerate() {
        let x = f64::from(block[at]);
        let near = (x / (2.0 * delta)).floor() as i64;
        let mut next = [f64::INFINITY; 8];
        for s in (0..8).filter(|&s| cost[s].is_finite()) {
            for q in near - 2..=near + 3 {
                let mut to = s;
                let d = cost[s] + (x - tcq_value(&mut to, q, delta)).powi(2);
                if d < next[to] {
                    next[to] = d;
                    back[k][to] = (s as u8, q as i32);
                }
            }
        }
        cost = next;
    }
    let mut s = (0..8)
        .min_by(|&a, &b| cost[a].total_cmp(&cost[b]))
        .unwrap_or(0);
    let mut out = vec![0; block.len()];
    for (k, &at) in order.iter().enumerate().rev() {
        let (from, q) = back[k][s];
        out[at] = q;
        s = from as usize;
    }
    out
}

#[cfg(test)]
mod trellis_tests {
    use crate::decode::image::{scan_order, tcq_value};

    #[test]
    fn trellis_indices_reconstruct_close_to_the_block() {
        let (w, h) = (13, 9);
        let block: Vec<f32> = (0..w * h)
            .map(|i| ((i * 7919 % 211) as f32 - 105.0) * 0.37)
            .collect();
        let delta = 1.5;
        let q = super::trellis(&block, w, delta);
        let mut s = 0;
        let mut se = 0.0;
        for at in scan_order(w, h) {
            let e = f64::from(block[at]) - tcq_value(&mut s, i64::from(q[at]), delta);
            assert!(e.abs() < 1.2 * delta, "{at}: off by {e}");
            se += e * e;
        }
        // Better than a scalar quantiser of the unions' spacing, two steps.
        assert!(se / ((w * h) as f64) < 0.3 * delta * delta);
    }
}
