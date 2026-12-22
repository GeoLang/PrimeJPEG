//! Colour rendering of decoded images: palettes, channel definitions and colour spaces.

use crate::Document;
use crate::codestream::{Codestream, ComponentSiz, Siz};
use crate::decode::geom::{Rect, ceil_shift, image_rect};
use crate::decode::{Component, Image, image};
use crate::error::{Error, Result};
use crate::jp2::{ChannelKind, CodestreamHeader, Colour, Layer, Mapping, Opacity};
use rayon::prelude::*;

/// Colour space of rendered samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Space {
    /// sRGB, or the codestream samples taken as sRGB.
    Srgb,
    /// Greyscale.
    Grey,
    /// A colour space that was not converted, by name.
    Unconverted(String),
}

/// A decoded image with palette, channel mapping and colour conversion applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendered {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Colour space of the colour channels.
    pub space: Space,
    /// Number of colour channels, excluding alpha.
    pub colour_channels: usize,
    /// Whether the last component of `image` is alpha.
    pub alpha: bool,
    /// Colour channels, then alpha if present.
    pub image: Image,
    /// Channels that are neither colour nor alpha.
    pub extra: Vec<Component>,
    /// Damage skipped while decoding.
    pub warnings: Vec<Error>,
}

impl Rendered {
    /// Moves the samples out, leaving no channels behind.
    pub fn take(&mut self) -> Rendered {
        std::mem::replace(
            self,
            Rendered {
                width: 0,
                height: 0,
                space: self.space.clone(),
                colour_channels: 0,
                alpha: false,
                image: Image {
                    components: Vec::new(),
                },
                extra: Vec::new(),
                warnings: Vec::new(),
            },
        )
    }
}

/// A 3x3 matrix, a row an output.
pub(crate) type Matrix = [[f64; 3]; 3];
/// The opacity channel, and whether the colours come premultiplied by it.
type Alpha = Option<(usize, bool)>;

/// Linear sRGB to XYZ, adapted to the D50 white of the profile connection space.
pub(crate) const SRGB_D50: Matrix = [
    [0.4360747, 0.3850649, 0.1430804],
    [0.2225045, 0.7168786, 0.0606169],
    [0.0139322, 0.0971045, 0.7141733],
];

/// Linear ROMM-RGB to XYZ at D50.
const ROMM_D50: Matrix = [
    [0.7977, 0.1352, 0.0313],
    [0.2880, 0.7119, 0.0001],
    [0.0, 0.0, 0.8249],
];

#[derive(Debug, Clone)]
/// A tone curve to linear light: a power, a sampled table, an ICC parametric curve of the given
/// kind, or ROMM-RGB's.
enum Curve {
    Gamma(f64),
    Table(Vec<f64>),
    Para(u16, [f64; 7]),
    Romm,
}

impl Curve {
    fn apply(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Curve::Gamma(g) => x.powf(*g),
            Curve::Table(t) => {
                let p = x * (t.len() - 1) as f64;
                let i = (p.floor() as usize).min(t.len() - 2);
                t[i] + (t[i + 1] - t[i]) * (p - i as f64)
            }
            Curve::Para(kind, [g, a, b, c, d, e, f]) => {
                let lin = a * x + b;
                match kind {
                    0 => x.powf(*g),
                    1 if lin >= 0.0 => lin.powf(*g),
                    1 => 0.0,
                    2 if lin >= 0.0 => lin.powf(*g) + c,
                    2 => *c,
                    3 if x >= *d => lin.max(0.0).powf(*g),
                    3 => c * x,
                    _ if x >= *d => lin.max(0.0).powf(*g) + e,
                    _ => c * x + f,
                }
            }
            Curve::Romm if x < 16.0 / 512.0 => x / 16.0,
            Curve::Romm => x.powf(1.8),
        }
    }
}

#[derive(Debug, Clone)]
/// How a file's colour channels become sRGB.
enum Plan {
    Srgb,
    Grey,
    /// Luma and colour differences: the red and blue luma weights, and whether the samples use
    /// the studio range (16 to 235 and 240 at 8 bits) rather than the full one.
    Ycc(f64, f64, bool),
    /// Full-range YCC of inverted CMY, with black apart, printed through the press profile.
    Ycck(Option<Box<crate::icc::Transform>>),
    /// Linear light at 8192 a unit from -0.5 (IEC 61966-2-2), colour or grey.
    ScRgb(bool),
    /// sRGB values of extended range, offset and scaled for 10 or more bits (PIMA 7667).
    ESrgb,
    /// BT.601 luma and colour differences of e-sRGB values, the differences halved
    /// (PIMA 7667, Annex B).
    ESycc,
    /// Photo CD YCC of BT.709 primaries and transfer.
    PhotoYcc,
    Cmy,
    Cmyk,
    BiLevel(bool),
    Lab([f64; 6]),
    /// CIECAM97s lightness and its two chroma axes, the range and offset of each (CIE 131).
    Jab([f64; 6]),
    Rgb(Box<[Curve; 3]>, Matrix),
    GreyCurve(Curve, bool),
    Icc(Box<crate::icc::Transform>),
    Unknown(String, usize),
}

impl Plan {
    /// Colour channels the plan takes, opacity apart.
    fn colours(&self) -> usize {
        match self {
            Plan::Grey | Plan::BiLevel(_) | Plan::GreyCurve(..) | Plan::ScRgb(true) => 1,
            Plan::Cmyk | Plan::Ycck(_) => 4,
            Plan::Unknown(_, n) => *n,
            Plan::Icc(t) => t.inputs,
            _ => 3,
        }
    }
}

fn be_u32(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// An ICC s15Fixed16 number.
fn s15(b: &[u8], at: usize) -> Option<f64> {
    Some(be_u32(b, at)? as i32 as f64 / 65536.0)
}

/// The data of tag `sig` of the profile `p`.
pub(crate) fn icc_tag<'a>(p: &'a [u8], sig: &[u8; 4]) -> Option<&'a [u8]> {
    let n = be_u32(p, 128)?.min(1024) as usize;
    (0..n).find_map(|i| {
        let at = 132 + 12 * i;
        if p.get(at..at + 4)? != sig {
            return None;
        }
        let off = be_u32(p, at + 4)? as usize;
        let len = be_u32(p, at + 8)? as usize;
        p.get(off..off.checked_add(len)?)
    })
}

/// A `curv` or `para` tag as a curve.
fn icc_curve(t: &[u8]) -> Option<Curve> {
    match t.get(0..4)? {
        b"curv" => {
            let n = be_u32(t, 8)? as usize;
            let entry = |i: usize| -> Option<f64> {
                let s = t.get(12 + 2 * i..14 + 2 * i)?;
                Some(u16::from_be_bytes([s[0], s[1]]) as f64)
            };
            match n {
                0 => Some(Curve::Gamma(1.0)),
                1 => Some(Curve::Gamma(entry(0)? / 256.0)),
                _ if n > t.len() => None,
                _ => Some(Curve::Table(
                    (0..n)
                        .map(|i| entry(i).map(|v| v / 65535.0))
                        .collect::<Option<_>>()?,
                )),
            }
        }
        b"para" => {
            let kind = u16::from_be_bytes([*t.get(8)?, *t.get(9)?]);
            let count = [1, 3, 4, 5, 7].get(kind as usize).copied()?;
            let mut params = [0.0; 7];
            for (i, p) in params.iter_mut().enumerate().take(count) {
                *p = s15(t, 12 + 4 * i)?;
            }
            Some(Curve::Para(kind, params))
        }
        _ => None,
    }
}

/// A plan from the matrix and curves of a profile, or from its grey curve: what a restricted ICC
/// profile holds. None where the profile needs the full transform.
fn icc_plan(p: &[u8]) -> Option<Plan> {
    let lab = match p.get(20..24)? {
        b"XYZ " => false,
        b"Lab " => true,
        _ => return None,
    };
    if icc_tag(p, b"A2B0").is_some() {
        return None;
    }
    match p.get(16..20)? {
        b"GRAY" => Some(Plan::GreyCurve(icc_curve(icc_tag(p, b"kTRC")?)?, lab)),
        b"RGB " if !lab => {
            let xyz = |sig: &[u8; 4]| -> Option<[f64; 3]> {
                let t = icc_tag(p, sig)?;
                if t.get(0..4)? != b"XYZ " {
                    return None;
                }
                Some([s15(t, 8)?, s15(t, 12)?, s15(t, 16)?])
            };
            let (r, g, b) = (xyz(b"rXYZ")?, xyz(b"gXYZ")?, xyz(b"bXYZ")?);
            let m = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
            let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            if !det.is_finite() || det.abs() < 1e-6 || m.iter().flatten().any(|v| v.abs() > 16.0) {
                return Some(Plan::Srgb);
            }
            let curves = [
                icc_curve(icc_tag(p, b"rTRC")?)?,
                icc_curve(icc_tag(p, b"gTRC")?)?,
                icc_curve(icc_tag(p, b"bTRC")?)?,
            ];
            Some(Plan::Rgb(Box::new(curves), m))
        }
        _ => None,
    }
}

/// Channels of a profile's device space, from its header.
fn icc_colours(p: &[u8]) -> usize {
    match p.get(16..20) {
        Some(b"GRAY") => 1,
        Some(b"CMYK") => 4,
        _ => 3,
    }
}

/// Colour channels of an enumerated colour space.
fn enumerated_colours(space: u32) -> usize {
    match space {
        0 | 15 | 17 | 26 => 1,
        12 | 13 => 4,
        _ => 3,
    }
}

/// What CMYK means when a file names no profile: SWOP press inks, as most viewers take it.
/// This is the compact public-domain (CC0) profile of the Compact-ICC-Profiles collection,
/// built from the CGATS TR 001 characterisation data.
const PRESS: &[u8] = include_bytes!("CGATS001Compat-v2-micro.icc");

/// The plan for one colour specification; as an error, the note of a space that is not
/// understood.
fn plan(file: &[u8], c: &Colour) -> std::result::Result<Plan, Plan> {
    match c {
        Colour::Enumerated { space, params, .. } => {
            let ep = &file[params.clone()];
            // The range and offset of each channel, where the file states them. A range of
            // zero means nothing and keeps its default: CIEJab files exist that state one for J.
            let stated = |mut p: [f64; 6]| {
                if ep.len() >= 24 {
                    for (i, v) in p.iter_mut().enumerate() {
                        match be_u32(ep, 4 * i).unwrap_or(0) {
                            0 if i % 2 == 0 => {}
                            x => *v = x as f64,
                        }
                    }
                }
                p
            };
            Ok(match space {
                16 => Plan::Srgb,
                17 => Plan::Grey,
                18 | 3 => Plan::Ycc(0.299, 0.114, false),
                4 | 23 => Plan::Ycc(0.299, 0.114, true),
                1 | 22 => Plan::Ycc(0.2126, 0.0722, true),
                13 => Plan::Ycck(crate::icc::Transform::new(PRESS).map(Box::new)),
                25 => Plan::ScRgb(false),
                26 => Plan::ScRgb(true),
                20 => Plan::ESrgb,
                24 => Plan::ESycc,
                9 => Plan::PhotoYcc,
                11 => Plan::Cmy,
                12 => {
                    crate::icc::Transform::new(PRESS).map_or(Plan::Cmyk, |t| Plan::Icc(Box::new(t)))
                }
                0 => Plan::BiLevel(true),
                15 => Plan::BiLevel(false),
                21 => Plan::Rgb(Box::new([Curve::Romm, Curve::Romm, Curve::Romm]), ROMM_D50),
                14 => Plan::Lab(stated([100.0, 0.0, 170.0, f64::NAN, 200.0, f64::NAN])),
                19 => Plan::Jab(stated([100.0, 0.0, 255.0, f64::NAN, 255.0, f64::NAN])),
                s => {
                    return Err(Plan::Unknown(
                        crate::jp2::colour_space_name(*s).to_string(),
                        enumerated_colours(*s),
                    ));
                }
            })
        }
        Colour::Icc { profile, .. } => {
            let p = &file[profile.clone()];
            icc_plan(p)
                .or_else(|| crate::icc::Transform::new(p).map(|t| Plan::Icc(Box::new(t))))
                .ok_or_else(|| Plan::Unknown("ICC profile".into(), icc_colours(p)))
        }
        Colour::Other { method, .. } => Err(Plan::Unknown(format!("colour method {method}"), 3)),
    }
}

/// The plan of the understood colour specification of highest precedence. With none, the
/// first unknown space is noted, or sRGB or grey assumed from the count of channels.
fn choose(file: &[u8], colours: &[Colour], channels: usize) -> Plan {
    let mut best: Option<(i8, Plan)> = None;
    let mut fallback = None;
    for c in colours {
        match plan(file, c) {
            Ok(p) => {
                if best.as_ref().is_none_or(|(pr, _)| c.precedence() > *pr) {
                    best = Some((c.precedence(), p));
                }
            }
            Err(p) => {
                fallback.get_or_insert(p);
            }
        }
    }
    best.map(|(_, p)| p)
        .or(fallback.map(|p| match p {
            Plan::Unknown(name, n) => Plan::Unknown(name, n.min(channels).max(1)),
            p => p,
        }))
        .unwrap_or(if channels >= 3 {
            Plan::Srgb
        } else {
            Plan::Grey
        })
}

/// `area` widened by what sub-sampled components need around it to be brought to full size.
fn sampled_area(s: &Siz, reduce: u32, area: Rect) -> Rect {
    let pad = |d: fn(&ComponentSiz) -> u8| {
        let ds = s.components.iter().map(|c| d(c).max(1) as u32);
        let (lo, hi) = (ds.clone().min().unwrap_or(1), ds.max().unwrap_or(1));
        if lo == hi {
            0
        } else {
            hi.checked_shl(reduce).unwrap_or(u32::MAX)
        }
    };
    let (px, py) = (pad(|c| c.dx), pad(|c| c.dy));
    Rect {
        x0: area.x0.saturating_sub(px),
        y0: area.y0.saturating_sub(py),
        x1: area.x1.saturating_add(px),
        y1: area.y1.saturating_add(py),
    }
    .intersect(&image_rect(s))
}

/// The output grid of an area at a reduced size: the finest sub-sampling each way, the area's first
/// place and its size.
struct Grid {
    mdx: u32,
    mdy: u32,
    tx0: u32,
    ty0: u32,
    w: u32,
    h: u32,
}

fn grid(s: &Siz, reduce: u32, area: Rect) -> Grid {
    let r = |v: u32| ceil_shift(v, reduce);
    let (sx0, sy0, sw, sh) = (r(area.x0), r(area.y0), r(area.x1), r(area.y1));
    let mdx = s
        .components
        .iter()
        .map(|c| c.dx.max(1) as u32)
        .min()
        .unwrap_or(1);
    let mdy = s
        .components
        .iter()
        .map(|c| c.dy.max(1) as u32)
        .min()
        .unwrap_or(1);
    let (tx0, ty0) = (sx0.div_ceil(mdx), sy0.div_ceil(mdy));
    Grid {
        mdx,
        mdy,
        tx0,
        ty0,
        w: sw.div_ceil(mdx).saturating_sub(tx0),
        h: sh.div_ceil(mdy).saturating_sub(ty0),
    }
}

/// Every component of `image` at the size of the output grid, sub-sampled ones enlarged, cut to
/// `area`.
fn full_size(
    cs: &Codestream,
    image: Image,
    reduce: u32,
    data: Rect,
    area: Rect,
) -> Result<Vec<Component>> {
    let s = &cs.siz;
    let r = |v: u32| ceil_shift(v, reduce);
    let (dx0, dy0) = (r(data.x0), r(data.y0));
    let Grid {
        mdx,
        mdy,
        tx0,
        ty0,
        w,
        h,
    } = grid(s, reduce, area);
    crate::reserve(w as u64 * h as u64 * image.components.len() as u64 * 4)?;
    Ok(image
        .components
        .into_iter()
        .zip(&s.components)
        .map(|(c, cz)| {
            if (c.width, c.height) == (w, h) && data == area {
                return c;
            }
            let (dx, dy) = (cz.dx.max(1) as u32, cz.dy.max(1) as u32);
            let (ox, oy) = (dx0.div_ceil(dx), dy0.div_ceil(dy));
            let last_x = c.width.saturating_sub(1);
            let last_y = c.height.saturating_sub(1);
            let ix: Vec<usize> = (0..w)
                .map(|x| {
                    ((tx0 + x) as u64 * mdx as u64 / dx as u64)
                        .saturating_sub(ox as u64)
                        .min(last_x as u64) as usize
                })
                .collect();
            let mut data = Vec::with_capacity(w as usize * h as usize);
            for y in 0..h {
                let iy = ((ty0 + y) as u64 * mdy as u64 / dy as u64)
                    .saturating_sub(oy as u64)
                    .min(last_y as u64) as usize;
                let row = iy * c.width as usize;
                data.extend(
                    ix.iter()
                        .map(|&i| c.data.get(row + i).copied().unwrap_or(0)),
                );
            }
            Component {
                width: w,
                height: h,
                data,
                ..c
            }
        })
        .collect())
}

/// Channels from components through the palette and component mapping boxes.
fn map_channels(
    comps: Vec<Component>,
    h: &CodestreamHeader,
    true_zero: bool,
) -> Result<Vec<Component>> {
    let mapped = match (&h.palette, &h.mapping) {
        (None, None) => comps,
        (pal, map) => {
            let default: Vec<Mapping> = (0..pal.as_ref().map_or(0, |p| p.columns.len()))
                .map(|i| Mapping {
                    component: 0,
                    palette_column: Some(i as u8),
                })
                .collect();
            let map = map.as_deref().unwrap_or(&default);
            let samples = |m: &Mapping| comps.get(m.component as usize).map_or(0, |c| c.data.len());
            crate::reserve_later(map.iter().map(|m| samples(m) as u64 * 4).sum())?;
            map.iter()
                .map(|m| {
                    let c = comps.get(m.component as usize).ok_or_else(|| {
                        Error::invalid("cmap", format!("no component {}", m.component))
                    })?;
                    let Some(col) = m.palette_column else {
                        return Ok(c.clone());
                    };
                    let p = pal
                        .as_ref()
                        .ok_or_else(|| Error::invalid("cmap", "palette column without pclr"))?;
                    let values = p.values.get(col as usize).ok_or_else(|| {
                        Error::invalid("cmap", format!("no palette column {col}"))
                    })?;
                    let depth = p.columns[col as usize];
                    let last = values.len() as i64 - 1;
                    Ok(Component {
                        precision: depth.bits,
                        signed: depth.signed,
                        data: c
                            .data
                            .iter()
                            .map(|&v| values[(v as i64).clamp(0, last) as usize])
                            .collect(),
                        ..*c
                    })
                })
                .collect::<Result<_>>()?
        }
    };
    Ok(mapped
        .into_iter()
        .map(|mut c| {
            if c.signed {
                let half = 1i64 << (c.precision.clamp(1, 32) - 1);
                let top = 2 * half - 1;
                for v in &mut c.data {
                    *v = match true_zero {
                        true => ((*v as i64).max(0) * top + (half - 1) / 2) / (half - 1).max(1),
                        false => *v as i64 + half,
                    } as i32;
                }
                c.signed = false;
            }
            c
        })
        .collect())
}

fn max_value(c: &Component) -> f64 {
    ((1u64 << c.precision.clamp(1, 32)) - 1) as f64
}

pub(crate) fn inv3(m: &Matrix) -> Matrix {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, d) = ((i + 1) % 3, (i + 2) % 3);
            *v = (m[a][c] * m[b][d] - m[a][d] * m[b][c]) / det;
        }
    }
    out
}

pub(crate) fn mul(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub(crate) fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// The sRGB transfer curve, from linear light.
pub(crate) fn encode_srgb(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// The colour channels converted as `plan` says, at `precision` bits.
fn convert(plan: &Plan, colours: &[Component], precision: u8) -> (Space, Vec<Vec<i32>>) {
    let n = colours[0].data.len();
    let scale: Vec<(f64, f64)> = colours
        .iter()
        .map(|c| {
            (
                max_value(c),
                (1u64 << (c.precision.clamp(1, 32) - 1)) as f64,
            )
        })
        .collect();
    let raw = |k: usize, i: usize| colours[k].data[i] as f64;
    let at = |k: usize, i: usize| raw(k, i) / scale[k].0;
    let centred = |k: usize, i: usize| (raw(k, i) - scale[k].1) / scale[k].0;
    let to_srgb = inv3(&SRGB_D50);
    let m = ((1u64 << precision) - 1) as f64;
    let q = |x: f64| (x.clamp(0.0, 1.0) * m).round() as i32;
    let planes = |count: usize, f: &(dyn Fn(usize) -> [f64; 3] + Sync)| -> Vec<Vec<i32>> {
        let mut px = vec![[0i32; 3]; n];
        px.par_chunks_mut(4096).enumerate().for_each(|(c, chunk)| {
            for (i, o) in (c * 4096..).zip(chunk) {
                *o = f(i).map(q);
            }
        });
        (0..count)
            .into_par_iter()
            .map(|k| px.iter().map(|p| p[k]).collect())
            .collect()
    };
    match plan {
        Plan::Srgb => (Space::Srgb, planes(3, &|i| [0, 1, 2].map(|k| at(k, i)))),
        Plan::Grey => (Space::Grey, planes(1, &|i| [at(0, i); 3])),
        Plan::BiLevel(invert) => (
            Space::Grey,
            planes(1, &|i| [if *invert { 1.0 - at(0, i) } else { at(0, i) }; 3]),
        ),
        Plan::GreyCurve(c, lab) => (
            Space::Grey,
            planes(1, &|i| {
                let v = c.apply(at(0, i));
                let f = (v * 100.0 + 16.0) / 116.0;
                let y = match lab {
                    false => v,
                    true if f > 6.0 / 29.0 => f * f * f,
                    true => 3.0 * (6.0f64 / 29.0).powi(2) * (f - 4.0 / 29.0),
                };
                [encode_srgb(y); 3]
            }),
        ),
        Plan::Ycc(kr, kb, studio) => {
            // Samples of `bits` as 8-bit levels.
            let level = |k: usize, i: usize| raw(k, i) * 255.0 / scale[k].0;
            let ycc = |i: usize| match studio {
                false => [at(0, i), centred(1, i), centred(2, i)],
                true => [
                    (level(0, i) - 16.0) / 219.0,
                    (level(1, i) - 128.0) / 224.0,
                    (level(2, i) - 128.0) / 224.0,
                ],
            };
            (Space::Srgb, planes(3, &|i| ycc_to_rgb(ycc(i), *kr, *kb)))
        }
        Plan::Ycck(press) => {
            let cmyk = |k: usize, i: usize| match k {
                3 => at(3, i),
                _ => 1.0 - ycc_to_rgb([at(0, i), centred(1, i), centred(2, i)], 0.299, 0.114)[k],
            };
            match press {
                Some(t) => (Space::Srgb, t.srgb(n, &cmyk, &q)),
                None => (
                    Space::Srgb,
                    planes(3, &|i| {
                        [0, 1, 2].map(|k| (1.0 - cmyk(k, i)) * (1.0 - cmyk(3, i)))
                    }),
                ),
            }
        }
        Plan::ScRgb(grey) => {
            let light = |k: usize, i: usize| {
                encode_srgb(raw(k, i) * 2f64.powi(16 - colours[k].precision as i32) / 8192.0 - 0.5)
            };
            match grey {
                true => (Space::Grey, planes(1, &|i| [light(0, i); 3])),
                false => (Space::Srgb, planes(3, &|i| [0, 1, 2].map(|k| light(k, i)))),
            }
        }
        Plan::ESrgb => (
            Space::Srgb,
            planes(3, &|i| {
                [0, 1, 2].map(|k| {
                    let p = colours[k].precision.max(10) as i32;
                    (raw(k, i) - 3.0 * 2f64.powi(p - 3)) / (255.0 * 2f64.powi(p - 9))
                })
            }),
        ),
        Plan::ESycc => (
            Space::Srgb,
            planes(3, &|i| {
                let ycc = [at(0, i), 2.0 * centred(1, i), 2.0 * centred(2, i)];
                ycc_to_rgb(ycc, 0.299, 0.114)
            }),
        ),
        Plan::PhotoYcc => (
            Space::Srgb,
            planes(3, &|i| {
                let level = |k: usize| raw(k, i) * 255.0 / scale[k].0;
                let y = 1.402 * level(0) / 255.0;
                let (c1, c2) = ((level(1) - 156.0) / 111.40, (level(2) - 137.0) / 135.64);
                let (r, b) = (y + c2, y + c1);
                let g = (y - 0.299 * r - 0.114 * b) / 0.587;
                // BT.709 transfer undone, then sRGB's applied.
                let linear = |v: f64| match v < 0.081 {
                    true => v / 4.5,
                    false => ((v + 0.099) / 1.099).powf(1.0 / 0.45),
                };
                [r, g, b].map(|v| encode_srgb(linear(v)))
            }),
        ),
        Plan::Cmy => (
            Space::Srgb,
            planes(3, &|i| [0, 1, 2].map(|k| 1.0 - at(k, i))),
        ),
        Plan::Cmyk => (
            Space::Srgb,
            planes(3, &|i| {
                [0, 1, 2].map(|k| (1.0 - at(k, i)) * (1.0 - at(3, i)))
            }),
        ),
        Plan::Rgb(curves, m) => {
            let full = matmul(&to_srgb, m);
            (
                Space::Srgb,
                planes(3, &|i| {
                    let lin = [0, 1, 2].map(|k| curves[k].apply(at(k, i)));
                    mul(&full, lin).map(encode_srgb)
                }),
            )
        }
        Plan::Lab(p) => {
            let oa = if p[3].is_nan() { scale[1].1 } else { p[3] };
            let ob = if p[5].is_nan() {
                scale[2].1 * 0.75
            } else {
                p[5]
            };
            let finv = |t: f64| {
                if t > 6.0 / 29.0 {
                    t * t * t
                } else {
                    3.0 * (6.0f64 / 29.0).powi(2) * (t - 4.0 / 29.0)
                }
            };
            (
                Space::Srgb,
                planes(3, &|i| {
                    let l = p[1] + raw(0, i) * p[0] / scale[0].0;
                    let a = (raw(1, i) - oa) * p[2] / scale[1].0;
                    let b = (raw(2, i) - ob) * p[4] / scale[2].0;
                    let fy = (l + 16.0) / 116.0;
                    let xyz = [
                        0.9642 * finv(fy + a / 500.0),
                        finv(fy),
                        0.8249 * finv(fy - b / 200.0),
                    ];
                    mul(&to_srgb, xyz).map(encode_srgb)
                }),
            )
        }
        Plan::Jab(p) => {
            // T.801 names no viewing conditions for CIEJab. These are the profile connection
            // space's: a D50 white under 500 lux, a fifth of its luminance as the adapting
            // field, and the illuminant discounted.
            let cam = Cam97::new([96.42, 100.0, 82.49], 100.0 / std::f64::consts::PI, 1.0);
            let value = |k: usize, i: usize| {
                let offset = match p[2 * k + 1] {
                    o if o.is_nan() && colours[k].signed => 0.0,
                    o if o.is_nan() => scale[k].1,
                    o => o,
                };
                (raw(k, i) - offset) * p[2 * k] / scale[k].0
            };
            (
                Space::Srgb,
                planes(3, &|i| {
                    let xyz = cam.xyz(value(0, i), value(1, i), value(2, i));
                    mul(&to_srgb, xyz.map(|v| v / 100.0)).map(encode_srgb)
                }),
            )
        }
        Plan::Icc(t) => (Space::Srgb, t.srgb(n, &at, &q)),
        Plan::Unknown(name, _) => (
            Space::Unconverted(name.clone()),
            (0..colours.len())
                .into_par_iter()
                .map(|k| (0..n).map(|i| q(at(k, i))).collect())
                .collect(),
        ),
    }
}

/// R'G'B' from luma and colour differences centred on zero, by luma weights `kr` and `kb`.
fn ycc_to_rgb([y, cb, cr]: [f64; 3], kr: f64, kb: f64) -> [f64; 3] {
    let r = y + 2.0 * (1.0 - kr) * cr;
    let b = y + 2.0 * (1.0 - kb) * cb;
    [r, (y - kr * r - kb * b) / (1.0 - kr - kb), b]
}

/// Sharpened cone responses from XYZ (CIE 131, equation 2.2).
const BRADFORD: Matrix = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// Hunt-Pointer-Estevez cone responses from XYZ (CIE 131, equation 2.14).
const HPE: Matrix = [
    [0.38971, 0.68898, -0.07868],
    [-0.22981, 1.18340, 0.04641],
    [0.0, 0.0, 1.0],
];

/// The CIECAM97s colour appearance model run backwards (CIE 131, clause 4.2), for an average
/// surround and a background a fifth as bright as the white.
struct Cam97 {
    /// The luminance level adaptation factor.
    fl: f64,
    /// Background over white.
    n: f64,
    nbb: f64,
    /// The surround's exponent times the base exponent.
    cz: f64,
    /// The exponent on the short-wavelength response.
    p: f64,
    /// What adaptation scales each sharpened response by.
    gain: [f64; 3],
    /// The white's achromatic response.
    aw: f64,
    /// Sharpened responses from Hunt-Pointer-Estevez ones.
    sharpen: Matrix,
    /// XYZ from sharpened responses.
    xyz: Matrix,
}

impl Cam97 {
    /// The model for a `white` of Y 100, an adapting field of `la` cd/m2 and a degree `d` of
    /// adaptation to the white.
    fn new(white: [f64; 3], la: f64, d: f64) -> Self {
        let k = 1.0 / (5.0 * la + 1.0);
        let fl = 0.2 * k.powi(4) * 5.0 * la + 0.1 * (1.0 - k.powi(4)).powi(2) * (5.0 * la).cbrt();
        let n = 20.0 / white[1];
        let nbb = 0.725 * n.powf(-0.2);
        let xyz = inv3(&BRADFORD);
        let w = mul(&BRADFORD, white.map(|v| v / white[1]));
        let p = w[2].powf(0.0834);
        let gain = [
            d / w[0] + 1.0 - d,
            d / w[1] + 1.0 - d,
            d / w[2].powf(p) + 1.0 - d,
        ];
        let adapted = [gain[0] * w[0], gain[1] * w[1], gain[2] * w[2].powf(p)];
        let [r, g, b] = mul(&matmul(&HPE, &xyz), adapted.map(|v| v * white[1])).map(|v| {
            let t = (fl * v / 100.0).powf(0.73);
            40.0 * t / (t + 2.0) + 1.0
        });
        Self {
            fl,
            n,
            nbb,
            cz: 0.69 * (1.0 + n.sqrt()),
            p,
            gain,
            aw: (2.0 * r + g + b / 20.0 - 2.05) * nbb,
            sharpen: matmul(&BRADFORD, &inv3(&HPE)),
            xyz,
        }
    }

    /// XYZ, the white's Y at 100, of lightness `j` and the chroma axes C cos h and C sin h.
    fn xyz(&self, j: f64, a: f64, b: f64) -> [f64; 3] {
        if j <= 0.0 {
            return [0.0; 3];
        }
        let (c, h) = (a.hypot(b), b.atan2(a));
        let base = (j / 100.0).powf(1.0 / self.cz) * self.aw / self.nbb + 2.05;
        let s = (c / (2.44 * (j / 100.0).powf(0.67 * self.n) * (1.64 - 0.29f64.powf(self.n))))
            .powf(1.0 / 0.69);
        // Equations 4.7 and 4.8 with cos h multiplied through, which leaves no tangent.
        let k = 50000.0 * eccentricity(h.to_degrees()) * self.nbb / 13.0;
        let m = s * base / (k + s * (11.0 / 23.0 * h.cos() + 108.0 / 23.0 * h.sin()));
        let (a, b) = (m * h.cos(), m * h.sin());
        let cone = [
            20.0 / 61.0 * base + 41.0 / 61.0 * 11.0 / 23.0 * a + 288.0 / 61.0 / 23.0 * b,
            20.0 / 61.0 * base - 81.0 / 61.0 * 11.0 / 23.0 * a - 261.0 / 61.0 / 23.0 * b,
            20.0 / 61.0 * base - 20.0 / 61.0 * 11.0 / 23.0 * a - 20.0 / 61.0 * 315.0 / 23.0 * b,
        ]
        .map(|v| {
            let t = match v < 1.0 {
                true => (2.0 * v - 2.0) / (39.0 + v),
                false => (2.0 * v - 2.0) / (41.0 - v),
            };
            100.0 * t.abs().powf(1.0 / 0.73).copysign(t) / self.fl
        });
        let rgb = mul(&self.sharpen, cone);
        let luma =
            |v: [f64; 3]| self.xyz[1][0] * v[0] + self.xyz[1][1] * v[1] + self.xyz[1][2] * v[2];
        let yc = luma(rgb);
        if yc <= 0.0 {
            return [0.0; 3];
        }
        let blue = rgb[2] / yc / self.gain[2];
        let rgb = [
            rgb[0] / self.gain[0],
            rgb[1] / self.gain[1],
            yc * blue.abs().powf(1.0 / self.p).copysign(blue),
        ];
        let y = luma(rgb);
        mul(
            &self.xyz,
            [rgb[0], rgb[1], rgb[2] / (y / yc).powf(1.0 / self.p - 1.0)],
        )
    }
}

/// The eccentricity factor at a hue angle in degrees, between the unique hues on either side
/// (CIE 131, equation 2.21).
fn eccentricity(h: f64) -> f64 {
    const HUES: [(f64, f64); 5] = [
        (20.14, 0.8),
        (90.0, 0.7),
        (164.25, 1.0),
        (237.53, 1.2),
        (380.14, 0.8),
    ];
    let h = (h - 20.14).rem_euclid(360.0) + 20.14;
    let below = HUES[1..4].iter().filter(|u| h >= u.0).count();
    let ((h1, e1), (h2, e2)) = (HUES[below], HUES[below + 1]);
    e1 + (e2 - e1) * (h - h1) / (h2 - h1)
}

fn quantize(v: impl Iterator<Item = f64>, precision: u8) -> Vec<i32> {
    let m = ((1u64 << precision) - 1) as f64;
    v.map(|x| (x.clamp(0.0, 1.0) * m).round() as i32).collect()
}

/// Which channel is which colour, and which the opacity, from the channel definitions.
fn channel_order(
    defs: Option<&[crate::jp2::ChannelDef]>,
    opacity: Option<Opacity>,
    n: usize,
    count: usize,
) -> Result<(Vec<usize>, Alpha)> {
    let mut colours: Vec<Option<usize>> = vec![None; n];
    let mut alpha = None;
    match defs {
        Some(defs) => {
            for d in defs.iter().filter(|d| (d.channel as usize) < count) {
                let ch = d.channel as usize;
                let a = d.association as usize;
                match d.kind {
                    ChannelKind::Colour if (1..=n).contains(&a) || n == 1 && a == 0 => {
                        colours[a.max(1) - 1].get_or_insert(ch);
                    }
                    ChannelKind::Opacity | ChannelKind::PremultipliedOpacity if a == 0 => {
                        alpha.get_or_insert((ch, d.kind == ChannelKind::PremultipliedOpacity));
                    }
                    _ => {}
                }
            }
        }
        None => {
            for (i, c) in colours.iter_mut().enumerate() {
                *c = (i < count).then_some(i);
            }
            if let Some(o @ (Opacity::LastChannel | Opacity::Premultiplied)) = opacity
                && count > n
            {
                alpha = Some((count - 1, o == Opacity::Premultiplied));
            }
        }
    }
    let used: Vec<usize> = colours.iter().flatten().copied().collect();
    let mut spare =
        (0..count).filter(|ch| !used.contains(ch) && alpha.is_none_or(|(a, _)| a != *ch));
    for c in colours.iter_mut().filter(|c| c.is_none()) {
        *c = spare.next();
    }
    let colours = colours
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            c.ok_or_else(|| Error::invalid("channel definitions", format!("no colour {}", i + 1)))
        })
        .collect::<Result<_>>()?;
    Ok((colours, alpha))
}

/// A rendered image from a plan and the channels: colours converted unless `native`, opacity kept
/// beside them.
fn assemble(
    plan: Plan,
    chans: Vec<Component>,
    layer: Option<&Layer>,
    native: bool,
) -> Result<Rendered> {
    let first = chans
        .first()
        .ok_or_else(|| Error::invalid("image", "no channels"))?;
    let (width, height) = (first.width, first.height);
    let (order, alpha) = channel_order(
        layer.and_then(|l| l.channels.as_deref()),
        layer.and_then(|l| l.opacity),
        plan.colours(),
        chans.len(),
    )?;
    let n = chans.len();
    let mut uses = vec![0usize; n];
    for &i in order.iter().chain(alpha.as_ref().map(|a| &a.0)) {
        uses[i] += 1;
    }
    let mut slots: Vec<Option<Component>> = chans.into_iter().map(Some).collect();
    let mut take = |i: usize| -> Component {
        uses[i] -= 1;
        if uses[i] > 0 {
            slots[i].clone().expect("channel present")
        } else {
            slots[i].take().expect("channel present")
        }
    };
    let mut colours: Vec<Component> = order.iter().map(|&i| take(i)).collect();
    let alpha_comp = alpha.map(|(a, _)| take(a));
    if let (Some(a), Some((_, true))) = (&alpha_comp, alpha) {
        let am = max_value(a);
        for c in &mut colours {
            let cm = max_value(c);
            for (v, &av) in c.data.iter_mut().zip(&a.data) {
                if av > 0 {
                    *v = (*v as f64 * am / av as f64).min(cm).round() as i32;
                }
            }
        }
    }
    let exact = matches!(plan, Plan::Srgb | Plan::Grey) && native
        || matches!(plan, Plan::Srgb | Plan::Grey)
            && colours
                .iter()
                .chain(alpha_comp.as_ref())
                .all(|c| c.precision == colours[0].precision && c.precision <= 16);
    let (space, mut comps) = if exact {
        let space = if colours.len() == 1 {
            Space::Grey
        } else {
            Space::Srgb
        };
        (space, colours)
    } else {
        let precision = colours
            .iter()
            .map(|c| c.precision)
            .max()
            .unwrap_or(8)
            .clamp(1, 16);
        crate::reserve(width as u64 * height as u64 * colours.len() as u64 * 12)?;
        let (space, planes) = crate::parallel(|| convert(&plan, &colours, precision));
        let comp = |data| Component {
            width,
            height,
            precision,
            signed: false,
            data,
        };
        let mut v: Vec<Component> = planes.into_iter().map(comp).collect();
        if let Some(a) = &alpha_comp {
            let m = max_value(a);
            v.push(comp(quantize(
                a.data.iter().map(|&x| x as f64 / m),
                precision,
            )));
        }
        (space, v)
    };
    if exact {
        comps.extend(alpha_comp.iter().cloned());
    }
    let extra = (0..n)
        .filter(|i| !order.contains(i) && alpha.map(|a| a.0) != Some(*i))
        .filter_map(|i| slots[i].take())
        .collect();
    let alpha = alpha_comp.is_some();
    Ok(Rendered {
        extra,
        width,
        height,
        space,
        colour_channels: comps.len() - alpha as usize,
        alpha,
        image: Image { components: comps },
        warnings: Vec::new(),
    })
}

impl Document {
    /// Width, height, channels and precision of `area` at `reduce` when it renders as its
    /// decoded samples: one grey or three RGB unsigned components of one size and depth of up
    /// to 16 bits, with no palette, channel definitions or colour conversion.
    pub(crate) fn plain(
        &self,
        file: &[u8],
        reduce: u32,
        area: Rect,
    ) -> Option<(u32, u32, usize, u8)> {
        let cs = &self.codestream;
        let comps = &cs.siz.components;
        let n = comps.len();
        let c0 = comps.first()?;
        let same = comps.iter().all(|c| {
            (c.dx, c.dy, c.precision, c.signed) == (1, 1, c0.precision, false)
                && (1..=16).contains(&c.precision)
        });
        // Part 2 splits and kernels are done with by the time samples come out; component
        // transforms, non-linearities, offsets and depths are not.
        let shaped = std::iter::once(&cs.main)
            .chain(cs.tile_parts.iter().map(|t| &t.header))
            .any(|h| {
                let p = &h.part2;
                !p.mct.is_empty()
                    || !p.mcc.is_empty()
                    || !p.nlt.is_empty()
                    || p.mco.is_some()
                    || p.dco.is_some()
                    || p.cbd.is_some()
            });
        if !same
            || !matches!(n, 1 | 3)
            || cs.siz.is_part2() && shaped
            || sampled_area(&cs.siz, reduce, area) != area
        {
            return None;
        }
        let plan = match &self.jp2 {
            None => None,
            Some(jp2) => {
                let layer = &jp2.layers[0];
                let streams = layer.codestreams(0);
                let header = jp2.codestream_headers.get(*streams.first()? as usize);
                if streams.len() != 1
                    || header.is_some_and(|h| h.palette.is_some() || h.mapping.is_some())
                    || layer.channels.is_some()
                    || layer.opacity.is_some()
                {
                    return None;
                }
                Some(choose(file, &layer.colours, n))
            }
        };
        let ok = matches!(
            (plan, n),
            (None, _) | (Some(Plan::Srgb), 3) | (Some(Plan::Grey), 1)
        );
        let g = grid(&cs.siz, reduce, area);
        let fits = image::sizes(cs, reduce, area)
            .iter()
            .all(|&s| s == (g.w, g.h));
        (ok && fits).then_some((g.w, g.h, n, c0.precision))
    }

    /// Renders the first compositing layer to sRGB or grey.
    pub fn render(&self, file: &[u8]) -> Result<Rendered> {
        self.render_with(file, false, 0, None)
    }

    /// Renders with the `reduce` highest resolution levels discarded.
    pub fn render_reduced(&self, file: &[u8], reduce: u32) -> Result<Rendered> {
        self.render_with(file, false, reduce, None)
    }

    /// Renders, keeping sRGB and grey samples at their coded precision.
    pub fn render_native(&self, file: &[u8]) -> Result<Rendered> {
        self.render_with(file, true, 0, None)
    }

    /// Renders like [`Document::render_reduced`], or [`Document::render_native`] when `native`,
    /// handing `sink` bands of whole rows from top to bottom with the full height; returns the
    /// damage skipped.
    pub fn render_stripes(
        &self,
        file: &[u8],
        native: bool,
        reduce: u32,
        sink: &mut (dyn FnMut(Rendered, u32) -> Result<()> + Send),
    ) -> Result<Vec<Error>> {
        self.render_area(file, native, reduce, None, &mut |r, h| sink(r.take(), h))
    }

    /// Renders the file, or an `area` of it, at a size reduced `reduce` times.
    pub(crate) fn render_with(
        &self,
        file: &[u8],
        native: bool,
        reduce: u32,
        area: Option<Rect>,
    ) -> Result<Rendered> {
        let mut whole: Option<Rendered> = None;
        let warnings = self.render_area(file, native, reduce, area, &mut |s, height| {
            let mut s = s.take();
            match &mut whole {
                None => {
                    let samples = |c: &Component| c.width as u64 * height as u64 * 4;
                    let all = s.image.components.iter().chain(&s.extra);
                    crate::reserve_later(all.map(samples).sum())?;
                    let more = (height - s.height) as usize;
                    for c in s.image.components.iter_mut().chain(&mut s.extra) {
                        c.data.reserve_exact(more * c.width as usize);
                    }
                    whole = Some(s);
                }
                Some(w) => {
                    w.height += s.height;
                    for (a, b) in w.image.components.iter_mut().zip(s.image.components) {
                        a.height += b.height;
                        a.data.extend(b.data);
                    }
                    for (a, b) in w.extra.iter_mut().zip(s.extra) {
                        a.height += b.height;
                        a.data.extend(b.data);
                    }
                }
            }
            Ok(())
        })?;
        let whole = whole.ok_or_else(|| Error::invalid("image", "no channels"))?;
        Ok(Rendered { warnings, ..whole })
    }

    /// Renders an area and hands it to `sink`, in bands where the picture is decoded in bands;
    /// returns what the decoder had to pass over.
    pub(crate) fn render_area(
        &self,
        file: &[u8],
        native: bool,
        reduce: u32,
        area: Option<Rect>,
        sink: &mut (dyn FnMut(&mut Rendered, u32) -> Result<()> + Send),
    ) -> Result<Vec<Error>> {
        let cs = &self.codestream;
        let area = area.unwrap_or_else(|| image_rect(&cs.siz));
        let g = grid(&cs.siz, reduce, area);
        let streams = self
            .jp2
            .as_ref()
            .map_or(1, |j| j.layers[0].codestreams(0).len());
        if streams != 1
            || sampled_area(&cs.siz, reduce, area) != area
            || image::sizes(cs, reduce, area)
                .iter()
                .any(|&s| s != (g.w, g.h))
        {
            let mut r = self.render_whole(file, native, reduce, area)?;
            let warnings = std::mem::take(&mut r.warnings);
            let height = r.height;
            sink(&mut r, height)?;
            return Ok(warnings);
        }
        let none = CodestreamHeader::default();
        let (header, layer) = match &self.jp2 {
            Some(jp2) => {
                let idx = jp2.layers[0].codestreams(0)[0] as usize;
                (
                    jp2.codestream_headers.get(idx).unwrap_or(&none),
                    Some(&jp2.layers[0]),
                )
            }
            None => (&none, None),
        };
        let mut plan = None;
        let bytes = self.codestream_bytes(file);
        let damage = image::decode_stripes(cs, bytes, reduce, area, &mut |s: &mut Image| {
            let chans = map_channels(std::mem::take(&mut s.components), header, cs.true_zero)?;
            let plan = plan.get_or_insert_with(|| match layer {
                Some(l) => choose(file, &l.colours, chans.len()),
                None if chans.len() >= 3 => Plan::Srgb,
                None => Plan::Grey,
            });
            let mut r = assemble(plan.clone(), chans, layer, native)?;
            sink(&mut r, g.h)?;
            s.components = r.image.components;
            s.components.append(&mut r.extra);
            Ok(())
        })?;
        Ok(cs.warnings.iter().cloned().chain(damage).collect())
    }

    /// Renders an area in one piece, with everything a JP2 or JPX file can ask for.
    fn render_whole(&self, file: &[u8], native: bool, reduce: u32, area: Rect) -> Result<Rendered> {
        let mut warnings = Vec::new();
        let mut decode = |cs: &Codestream, bytes: &[u8]| -> Result<Vec<Component>> {
            let data = sampled_area(&cs.siz, reduce, area);
            let (image, damage) = image::decode(cs, bytes, reduce, data)?;
            warnings.extend(cs.warnings.iter().cloned().chain(damage));
            full_size(cs, image, reduce, data, area)
        };
        let Some(jp2) = &self.jp2 else {
            let comps = decode(&self.codestream, self.codestream_bytes(file))?;
            let chans = map_channels(comps, &Default::default(), self.codestream.true_zero)?;
            let plan = if chans.len() >= 3 {
                Plan::Srgb
            } else {
                Plan::Grey
            };
            return assemble(plan, chans, None, native).map(|r| Rendered { warnings, ..r });
        };
        let layer = &jp2.layers[0];
        let streams = layer.codestreams(0);
        let none = CodestreamHeader::default();
        let mut chans: Vec<Component> = Vec::new();
        for (k, &idx) in streams.iter().enumerate() {
            let idx = idx as usize;
            let comps = if k == 0 {
                decode(&self.codestream, self.codestream_bytes(file))?
            } else {
                let bytes = crate::stream_bytes(file, jp2, idx)?;
                let mut cs = Codestream::parse_with(&bytes, self.codestream.strict)?;
                cs.exact = self.codestream.exact;
                cs.precise = self.codestream.precise;
                decode(&cs, &bytes)?
            };
            let header = jp2.codestream_headers.get(idx).unwrap_or(&none);
            let mapped = map_channels(comps, header, self.codestream.true_zero)?;
            let samples = |c: &Component| c.data.len() as u64 * 4;
            crate::reserve_later(chans.iter().chain(&mapped).map(samples).sum())?;
            if let (Some(a), Some(b)) = (chans.first(), mapped.first())
                && (a.width, a.height) != (b.width, b.height)
            {
                return Err(Error::Unsupported {
                    what: "compositing layer",
                    detail: "codestreams of different sizes".into(),
                });
            }
            chans.extend(mapped);
        }
        let plan = choose(file, &layer.colours, chans.len());
        assemble(plan, chans, Some(layer), native).map(|r| Rendered { warnings, ..r })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_ciecam97s_returns_the_samples_of_the_report() {
        // CIE 131, Table 4.1: white, adapting luminance, then J, C, h and the sample they describe.
        let (d65, a) = ([95.05, 100.0, 108.88], [109.85, 100.0, 35.58]);
        for (white, la, jch, want) in [
            (d65, 318.31, [42.44, 0.47, 219.4], [19.01, 20.00, 21.78]),
            (d65, 31.83, [65.27, 61.97, 19.35], [57.06, 43.06, 31.96]),
            (a, 318.31, [21.04, 72.99, 175.4], [3.53, 6.56, 2.14]),
            (a, 31.83, [39.88, 66.85, 250.8], [19.01, 20.00, 21.78]),
        ] {
            let d = 1.0 - 1.0 / (1.0 + 2.0 * f64::powf(la, 0.25) + la * la / 300.0);
            let (c, h) = (jch[1], f64::to_radians(jch[2]));
            let got = Cam97::new(white, la, d).xyz(jch[0], c * h.cos(), c * h.sin());
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() < 0.03, "{jch:?}: {got:?}");
            }
        }
    }
}
