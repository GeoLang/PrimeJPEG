//! Image file readers and writers: TIFF, PNG, JPEG, BMP, TGA, PNM, PAM, PFM, PGX and raw.

pub mod bmp;
pub mod jpeg;
pub mod pfm;
pub mod pgx;
pub mod png;
pub mod pnm;
pub mod raw;
pub mod rows;
pub mod scale;
pub(crate) mod source;
pub mod tga;
pub mod tiff;
pub mod vix;
pub mod yuv;

pub use source::Source;

use crate::decode::{Component, Image, MAX_SAMPLES};
use crate::encode::Options;
use crate::error::{Error, Result};
use crate::jp2::{Colour, Meta, PixelFormat, Resolution};
use crate::{Document, Rendered, Space};

/// How raster sample values are stored in `Component::data`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Samples {
    /// Integers at the component precision.
    Int,
    /// IEEE half floats, as bit patterns.
    Half,
    /// IEEE single floats, as bit patterns.
    Float,
}

/// A TIFF tag carried through as raw bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tag {
    /// Tag number.
    pub tag: u16,
    /// Field type.
    pub kind: u16,
    /// Value count.
    pub count: u64,
    /// Value bytes in file byte order.
    pub data: Vec<u8>,
}

/// Colour profile, resolution and descriptive metadata carried between files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Metadata {
    /// ICC profile.
    pub icc: Option<Vec<u8>>,
    /// Capture resolution.
    pub resolution: Option<Resolution>,
    /// XMP packet.
    pub xmp: Option<Vec<u8>>,
    /// EXIF data as a TIFF-structured block.
    pub exif: Option<Vec<u8>>,
    /// IPTC-IIM records.
    pub iptc: Option<Vec<u8>>,
    /// XML documents.
    pub xml: Vec<String>,
    /// The palette of an indexed picture, whose colours the channels already hold.
    pub palette: Option<Palette>,
}

/// The indices and colours of an indexed picture, so that saving can code the indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Palette {
    /// Each sample's entry.
    pub indices: Component,
    /// Each channel's value for every entry: grey or red, green and blue, then any alpha.
    pub columns: Vec<Vec<i32>>,
    /// Bits of every value.
    pub bits: u8,
}

impl Palette {
    /// The palette of `indices`, refused where JP2 cannot hold it: over 1024 entries or an index
    /// past the last.
    pub fn new(indices: Component, columns: Vec<Vec<i32>>, bits: u8) -> Option<Palette> {
        let n = columns.first()?.len();
        let fits = (1..=1024).contains(&n)
            && columns.iter().all(|c| c.len() == n)
            && indices.data.iter().all(|&i| (0..n as i32).contains(&i));
        fits.then_some(Palette {
            indices,
            columns,
            bits,
        })
    }
}

/// An image read from or written to an image file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Raster {
    /// Channels.
    pub image: Image,
    /// Number of colour channels.
    pub colours: usize,
    /// The channel after the colour channels is alpha.
    pub alpha: bool,
    /// Sample storage.
    pub samples: Samples,
    /// GeoTIFF tags.
    pub geo: Vec<Tag>,
    /// Chroma sub-sampling per channel; empty for none.
    pub subsampling: Vec<(u8, u8)>,
    /// Profile, resolution and descriptive metadata.
    pub meta: Metadata,
}

/// Mapping of float samples to integers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scale {
    /// Float value mapped to 0.
    pub min: f32,
    /// Float value mapped to the largest integer.
    pub max: f32,
    /// Integer precision.
    pub bits: u8,
}

/// UUID box that records float sample storage and scaling.
pub const SAMPLES_UUID: [u8; 16] = [
    0x7d, 0x2c, 0x5e, 0x91, 0x3a, 0x48, 0x4f, 0x06, 0x9b, 0x1e, 0x61, 0xd4, 0x05, 0xa7, 0xc3, 0x2f,
];

/// UUID box carrying an XMP packet.
pub const XMP_UUID: [u8; 16] = [
    0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94, 0x91, 0xe3, 0xaf, 0xac,
];

/// UUID box carrying EXIF data after an `Exif\0\0` header ("JpgTiffExif->JP2").
pub const EXIF_UUID: [u8; 16] = *b"JpgTiffExif->JP2";

/// UUID box carrying IPTC-IIM records.
pub const IPTC_UUID: [u8; 16] = [
    0x33, 0xc7, 0xa4, 0xd2, 0xb8, 0x1d, 0x47, 0x23, 0xa0, 0xba, 0xf1, 0xa3, 0xe0, 0x97, 0xad, 0x38,
];

/// GeoJP2 UUID box carrying GeoTIFF tags.
pub const GEOJP2_UUID: [u8; 16] = [
    0xb1, 0x4b, 0xf8, 0xbd, 0x08, 0x3d, 0x4b, 0x43, 0xa5, 0xae, 0x8c, 0xd7, 0xd5, 0xa6, 0xce, 0x03,
];

impl Raster {
    /// A raster without geo tags or sub-sampling.
    pub fn new(image: Image, colours: usize, alpha: bool, samples: Samples) -> Raster {
        Raster {
            image,
            colours,
            alpha,
            samples,
            geo: Vec::new(),
            subsampling: Vec::new(),
            meta: Metadata::default(),
        }
    }

    pub(crate) fn reserve(&self) -> Result<()> {
        let n: u64 = self
            .image
            .components
            .iter()
            .map(|c| c.width as u64 * c.height as u64)
            .sum();
        crate::reserve(n * 4)
    }

    /// Width of the first channel.
    pub fn width(&self) -> u32 {
        self.image.components.first().map_or(0, |c| c.width)
    }

    /// Height of the first channel.
    pub fn height(&self) -> u32 {
        self.image.components.first().map_or(0, |c| c.height)
    }

    pub(crate) fn uniform(&self, what: &'static str) -> Result<&Component> {
        let first = self
            .image
            .components
            .first()
            .ok_or_else(|| Error::invalid(what, "no channels"))?;
        if self.image.components.iter().any(|c| {
            (c.width, c.height, c.precision, c.signed)
                != (first.width, first.height, first.precision, first.signed)
        }) {
            return Err(Error::Unsupported {
                what,
                detail: "channels differ in size, depth or sign".into(),
            });
        }
        Ok(first)
    }

    /// Channel `c` as floats; integers are normalized to 0..1.
    pub fn floats(&self, c: usize) -> Vec<f32> {
        let comp = &self.image.components[c];
        match self.samples {
            Samples::Float => comp
                .data
                .iter()
                .map(|&v| f32::from_bits(v as u32))
                .collect(),
            Samples::Half => comp.data.iter().map(|&v| half_to_f32(v as u16)).collect(),
            Samples::Int => {
                let max = ((1u64 << comp.precision) - 1) as f32;
                comp.data.iter().map(|&v| v as f32 / max).collect()
            }
        }
    }
}

/// Converts an IEEE half float bit pattern.
pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            let shift = man.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((man << shift) & 0x3FF) << 13
        }
        (31, _) => sign | 0x7F80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// Converts to an IEEE half float bit pattern.
pub fn f32_to_half(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let man = x & 0x7F_FFFF;
    if exp == 255 {
        return sign
            | 0x7C00
            | if man != 0 {
                0x200 | (man >> 13) as u16
            } else {
                0
            };
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1 << shift) - 1);
        let mut v = m >> shift;
        if rem > half || (rem == half && v & 1 == 1) {
            v += 1;
        }
        return sign | v as u16;
    }
    let mut v = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && v & 1 == 1) {
        v += 1;
    }
    sign | v as u16
}

fn stored(need: u64, data: &[u8], ratio: u64, what: &'static str) -> Result<()> {
    if need > (data.len() as u64).saturating_mul(ratio) {
        return Err(Error::Truncated {
            what,
            offset: data.len(),
        });
    }
    Ok(())
}

fn budget(n: u64, data: &[u8], ratio: u64, what: &'static str) -> Result<()> {
    if n == 0 || n > MAX_SAMPLES {
        return Err(Error::invalid(what, "bad size"));
    }
    stored(n, data, ratio, what)?;
    crate::reserve(n * 4)
}

fn samples(dims: &[usize]) -> u64 {
    dims.iter().fold(1u64, |n, &d| n.saturating_mul(d as u64))
}

fn scale_of(r: &Raster, wanted: Option<Scale>) -> Option<Scale> {
    if let Some(s) = wanted {
        return Some(s);
    }
    if r.samples != Samples::Float {
        return None;
    }
    let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
    for c in 0..r.image.components.len() {
        for v in r.floats(c).into_iter().filter(|v| v.is_finite()) {
            min = min.min(v);
            max = max.max(v);
        }
    }
    if min > max {
        (min, max) = (0.0, 1.0);
    }
    Some(Scale { min, max, bits: 16 })
}

/// Converts a raster to an encoder image and sets the matching JP2 options in `o`.
pub fn prepare(r: &Raster, scale: Option<Scale>, o: &mut Options) -> Result<Image> {
    let mut image = r.image.clone();
    let mut note = None;
    if r.samples != Samples::Int {
        let kind = if r.samples == Samples::Half {
            "half"
        } else {
            "float"
        };
        let sign = o.part2.nlt == Some(crate::codestream::part2::NltKind::SignMagnitude);
        match o.float_format.filter(|_| scale.is_none()) {
            Some((bits, e)) => {
                let (bits, e) = (bits as u32, e as u32);
                if !(2..=31).contains(&bits) || !(1..=11).contains(&e) || e + 1 >= bits {
                    return Err(Error::invalid(
                        "float format",
                        "needs 2 to 31 bits and 1 to 11 exponent bits with a mantissa bit left",
                    ));
                }
                for (i, c) in image.components.iter_mut().enumerate() {
                    c.precision = bits as u8;
                    c.signed = true;
                    c.data = r
                        .floats(i)
                        .into_iter()
                        .map(|f| ((float_pattern(f, bits, e) << (32 - bits)) as i32) >> (32 - bits))
                        .collect();
                }
                // Coded through the sign-magnitude transform, which orders negative floats.
                o.part2.nlt = Some(crate::codestream::part2::NltKind::SignMagnitude);
                let m = (bits - 1 - e) as u16;
                o.pixel_formats = (0..image.components.len() as u16)
                    .map(|i| (i, 0x4000 | m))
                    .collect();
            }
            None => match scale_of(r, scale) {
                None if sign => {
                    for c in &mut image.components {
                        c.signed = true;
                        c.data.iter_mut().for_each(|v| *v = *v as u16 as i16 as i32);
                    }
                    note = Some(format!("{kind} raw\n"));
                }
                None => {
                    for c in &mut image.components {
                        c.signed = true;
                        for v in &mut c.data {
                            let h = *v as u16;
                            *v = if h & 0x8000 != 0 {
                                -1 - (h & 0x7FFF) as i32
                            } else {
                                h as i32
                            };
                        }
                    }
                    note = Some(format!("{kind} ordered\n"));
                }
                Some(s) => {
                    if !(1..=24).contains(&s.bits)
                        || s.max.partial_cmp(&s.min) != Some(std::cmp::Ordering::Greater)
                    {
                        return Err(Error::invalid(
                            "float scaling",
                            "needs 1 to 24 bits and a range with max above min",
                        ));
                    }
                    let top = ((1u32 << s.bits) - 1) as f64;
                    let span = s.max as f64 - s.min as f64;
                    for (i, c) in image.components.iter_mut().enumerate() {
                        c.precision = s.bits;
                        c.signed = false;
                        c.data = r
                            .floats(i)
                            .into_iter()
                            .map(|f| {
                                let v = (f as f64 - s.min as f64) / span * top;
                                if v.is_nan() {
                                    0
                                } else {
                                    v.round().clamp(0.0, top) as i32
                                }
                            })
                            .collect();
                    }
                    note = Some(format!(
                        "{kind} linear {:08x} {:08x} {}\n",
                        s.min.to_bits(),
                        s.max.to_bits(),
                        s.bits
                    ));
                }
            },
        }
    }
    let mut boxes = Vec::new();
    if let Some(n) = note {
        uuid_box(&mut boxes, &SAMPLES_UUID, n.as_bytes());
    }
    if !r.geo.is_empty() {
        let mut one = Raster::new(
            Image {
                components: vec![Component {
                    width: 1,
                    height: 1,
                    precision: 8,
                    signed: false,
                    data: vec![0],
                }],
            },
            1,
            false,
            Samples::Int,
        );
        one.geo = r.geo.clone();
        uuid_box(
            &mut boxes,
            &GEOJP2_UUID,
            &tiff::write(&one, false, false, false)?,
        );
    }
    let m = &r.meta;
    for x in &m.xml {
        boxes.extend_from_slice(&(x.len() as u32 + 8).to_be_bytes());
        boxes.extend_from_slice(b"xml ");
        boxes.extend_from_slice(x.as_bytes());
    }
    if let Some(x) = &m.xmp {
        uuid_box(&mut boxes, &XMP_UUID, x);
    }
    if let Some(x) = &m.exif {
        uuid_box(
            &mut boxes,
            &EXIF_UUID,
            &[b"Exif\0\0".as_slice(), x].concat(),
        );
    }
    if let Some(x) = &m.iptc {
        uuid_box(&mut boxes, &IPTC_UUID, x);
    }
    o.boxes = boxes;
    o.icc = m.icc.clone();
    o.resolution = m.resolution;
    o.alpha = r.alpha;
    if !r.subsampling.is_empty() {
        o.subsampling = r.subsampling.clone();
        o.colour_space = Some(18);
        o.mct = Some(false);
    } else if r.colours == 1 {
        o.colour_space = Some(17);
    } else if r.colours == 4 {
        o.colour_space = Some(12);
        o.mct.get_or_insert(false);
    } else {
        o.colour_space = Some(16);
    }
    Ok(image)
}

fn uuid_box(out: &mut Vec<u8>, id: &[u8; 16], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32 + 24).to_be_bytes());
    out.extend_from_slice(b"uuid");
    out.extend_from_slice(id);
    out.extend_from_slice(body);
}

/// Converts a rendered document back to a raster, restoring float samples and geo tags from its boxes.
pub fn from_rendered(doc: &Document, file: &[u8], rendered: Rendered) -> Result<Raster> {
    let space = rendered.space.clone();
    let mut image = rendered.image;
    image.components.extend(rendered.extra);
    let siz = &doc.codestream.siz.components;
    let palette = doc
        .jp2
        .as_ref()
        .is_some_and(|j| j.codestream_headers.iter().any(|h| h.palette.is_some()));
    let shifted = !doc.codestream.true_zero;
    if shifted && !palette && siz.iter().all(|c| c.signed) && siz.len() == image.components.len() {
        for c in &mut image.components {
            let half = 1i64 << (c.precision.clamp(1, 32) - 1);
            for v in &mut c.data {
                *v = (*v as i64 - half) as i32;
            }
            c.signed = true;
        }
    }
    let formats = doc
        .jp2
        .as_ref()
        .and_then(|j| j.layers.first()?.formats.clone());
    let samples = match formats {
        Some(f) if !palette => reinterpret(&mut image, &f),
        _ => Samples::Int,
    };
    let mut r = Raster::new(image, rendered.colour_channels, rendered.alpha, samples);
    r.meta = metadata(doc, file, &space);
    let Some(jp2) = &doc.jp2 else {
        return Ok(r);
    };
    for m in &jp2.metadata {
        let Meta::Uuid { id, data } = m else {
            continue;
        };
        let body = file.get(data.clone()).unwrap_or_default();
        match *id {
            GEOJP2_UUID => r.geo = tiff::read(body)?.geo,
            SAMPLES_UUID => restore(&mut r, &String::from_utf8_lossy(body))?,
            _ => {}
        }
    }
    Ok(r)
}

/// Reads the integers of `image` as the numbers a JPX pixel format box says they are, by channel
/// in order: 16-bit floats with 10 mantissa bits are kept as half floats, every other float or fixed
/// point format becomes single floats. Integer, mantissa and exponent channels are left as they are.
fn reinterpret(image: &mut Image, formats: &[(u16, PixelFormat)]) -> Samples {
    let format = |i: usize| formats.iter().find(|f| f.0 as usize == i).map(|f| f.1);
    let real =
        |f: Option<PixelFormat>| matches!(f, Some(PixelFormat::Float(_) | PixelFormat::Fixed(_)));
    let n = image.components.len();
    if n == 0 || !(0..n).all(|i| real(format(i))) {
        return Samples::Int;
    }
    let half = (0..n)
        .all(|i| format(i) == Some(PixelFormat::Float(10)) && image.components[i].precision == 16);
    for (i, c) in image.components.iter_mut().enumerate() {
        let bits = c.precision.clamp(1, 32) as u32;
        let mask = if bits == 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        let value = |v: i32| -> f32 {
            match format(i) {
                Some(PixelFormat::Fixed(f)) => (v as f64 / 2f64.powi(f as i32)) as f32,
                Some(PixelFormat::Float(m)) => float(v as u32 & mask, bits, m as u32),
                _ => v as f32,
            }
        };
        for v in &mut c.data {
            *v = if half {
                (*v as u32 & mask) as i32
            } else {
                value(*v).to_bits() as i32
            };
        }
        c.precision = if half { 16 } else { 32 };
        c.signed = false;
    }
    if half { Samples::Half } else { Samples::Float }
}

/// Reads every component's integers as floats of its precision with `exponent` exponent bits,
/// for files that hold float bit patterns without saying so.
pub fn as_floats(r: &mut Raster, exponent: u8) {
    let formats: Vec<(u16, PixelFormat)> = r
        .image
        .components
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let m = (c.precision as u16).saturating_sub(1 + exponent as u16);
            (i as u16, PixelFormat::Float(m))
        })
        .collect();
    r.samples = reinterpret(&mut r.image, &formats);
}

/// The bit pattern of `f` as a float of `bits` bits with `e` exponent bits (bias 2^(e-1) - 1),
/// rounded to the nearest, ties to even; too large goes to infinity.
pub fn float_pattern(f: f32, bits: u32, e: u32) -> u32 {
    let m = bits - 1 - e;
    let sign = (f.is_sign_negative() as u32) << (bits - 1);
    let top = (1u32 << e) - 1;
    if f.is_nan() {
        return sign | top << m | 1 << m.saturating_sub(1);
    }
    let a = f.abs() as f64;
    if a.is_infinite() {
        return sign | top << m;
    }
    let bias = (1i32 << (e - 1)) - 1;
    // Units of the smallest step: 2^(1 - bias - m).
    let round = |x: f64| {
        let r = x.round();
        if (x - x.trunc() - 0.5).abs() < f64::EPSILON && r as u64 % 2 == 1 {
            r - 1.0
        } else {
            r
        }
    };
    let ex = if a == 0.0 {
        1 - bias
    } else {
        (a.log2().floor() as i32).max(1 - bias)
    };
    let unit = 2f64.powi(ex - m as i32);
    let mut q = round(a / unit) as u64;
    let mut ex = ex;
    if q >= 2u64 << m {
        q >>= 1;
        ex += 1;
    }
    let field = if q < 1u64 << m { 0 } else { ex + bias };
    if field >= top as i32 {
        return sign | top << m;
    }
    sign | (field as u32) << m | (q as u32 & ((1u32 << m) - 1))
}

/// The value of an IEEE-style float of `bits` bits with `m` mantissa bits, exponent bias 2^(e-1) - 1.
fn float(v: u32, bits: u32, m: u32) -> f32 {
    let Some(e) = bits
        .checked_sub(1 + m)
        .filter(|&e| (1..=11).contains(&e) && m < 53)
    else {
        return f32::NAN;
    };
    let sign = if v >> (bits - 1) & 1 == 1 { -1.0 } else { 1.0 };
    let exp = (v >> m) & ((1 << e) - 1);
    let man = (v & ((1u32 << m) - 1)) as f64 / 2f64.powi(m as i32);
    let bias = (1i32 << (e - 1)) - 1;
    let x = match exp {
        0 => man * 2f64.powi(1 - bias),
        x if x == (1 << e) - 1 => {
            if man == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        x => (1.0 + man) * 2f64.powi(x as i32 - bias),
    };
    (sign * x) as f32
}

/// Resolution, XML, XMP, EXIF and IPTC of a JP2 file, and its ICC profile when samples rendered
/// in `space` were left unconverted.
pub fn metadata(doc: &Document, file: &[u8], space: &Space) -> Metadata {
    let mut m = Metadata::default();
    let Some(jp2) = &doc.jp2 else {
        return m;
    };
    if let Some(l) = jp2.layers.first() {
        m.resolution = l.capture.or(l.display);
        if matches!(space, Space::Unconverted(_)) {
            m.icc = l
                .colours
                .iter()
                .chain(jp2.colours.iter())
                .find_map(|c| match c {
                    Colour::Icc { profile, .. } => file.get(profile.clone()).map(<[u8]>::to_vec),
                    _ => None,
                });
        }
    }
    for b in &jp2.metadata {
        let (id, body) = match b {
            Meta::Xml(x) => {
                m.xml.push(x.clone());
                continue;
            }
            Meta::Uuid { id, data } => (*id, file.get(data.clone()).unwrap_or_default()),
            _ => continue,
        };
        match id {
            XMP_UUID => m.xmp = Some(body.to_vec()),
            EXIF_UUID => m.exif = Some(body.strip_prefix(b"Exif\0\0").unwrap_or(body).to_vec()),
            IPTC_UUID => m.iptc = Some(body.to_vec()),
            _ => {}
        }
    }
    m
}

fn restore(r: &mut Raster, note: &str) -> Result<()> {
    let bad = || Error::invalid("sample format box", note.trim().to_string());
    let t: Vec<&str> = note.split_whitespace().collect();
    let half = match t.first() {
        Some(&"half") => true,
        Some(&"float") => false,
        _ => return Err(bad()),
    };
    r.samples = if half { Samples::Half } else { Samples::Float };
    let store = |f: f32| {
        if half {
            f32_to_half(f) as i32
        } else {
            f.to_bits() as i32
        }
    };
    for c in &mut r.image.components {
        match t.get(1..) {
            Some(["raw"]) => c.data.iter_mut().for_each(|v| *v &= 0xFFFF),
            Some(["ordered"]) => {
                for v in &mut c.data {
                    *v = if *v < 0 {
                        ((-1 - *v) as u16 | 0x8000) as i32
                    } else {
                        *v
                    };
                }
            }
            Some(["linear", min, max, bits]) => {
                let hex = |s: &str| u32::from_str_radix(s, 16).map(f32::from_bits);
                let (min, max) = (hex(min).map_err(|_| bad())?, hex(max).map_err(|_| bad())?);
                let bits: u32 = bits.parse().map_err(|_| bad())?;
                let top = ((1u64 << bits.min(31)) - 1) as f64;
                let span = max as f64 - min as f64;
                for v in &mut c.data {
                    *v = store((min as f64 + *v as f64 / top * span) as f32);
                }
            }
            _ => return Err(bad()),
        }
        c.precision = if half { 16 } else { 32 };
        c.signed = false;
    }
    Ok(())
}

/// Output file options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WriteOptions {
    /// Deflate-compress TIFF strips.
    pub deflate: bool,
    /// Write BigTIFF.
    pub bigtiff: bool,
    /// Store TIFF integers of other than 8 or 16 bits packed at their own depth.
    pub packed: bool,
}

/// Lowercase extension of `path`; empty when there is none.
pub fn extension(path: &str) -> String {
    path.rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default()
}

/// Reads an image file, choosing the reader by extension; `raw` describes YUV input.
pub fn read(path: &str, data: &[u8], raw: Option<yuv::Layout>) -> Result<Raster> {
    let ext = extension(path);
    let unsupported = || Error::Unsupported {
        what: "input format",
        detail: format!("'.{ext}'"),
    };
    let ints = |image: Image| {
        let colours = if image.components.len() >= 3 { 3 } else { 1 };
        Raster::new(image, colours, false, Samples::Int)
    };
    Ok(match ext.as_str() {
        "pgx" => ints(Image {
            components: vec![pgx::read(data)?],
        }),
        "pbm" | "pgm" | "ppm" | "pnm" => ints(pnm::read(data)?),
        "png" => png::read(data)?,
        "jpg" | "jpeg" | "jfif" => jpeg::read(data)?,
        "tif" | "tiff" | "btf" | "tf8" => tiff::read(data)?,
        "bmp" | "dib" => bmp::read(data)?,
        "tga" => tga::read(data)?,
        "pfm" => pfm::read(data)?,
        "pam" => pnm::read_pam(data)?,
        "vix" => vix::read_frame(data, &vix::header(data)?, 0)?,
        "yuv" | "raw" => yuv::read(
            data,
            raw.or_else(|| yuv::Layout::from_name(path).map(|l| l.0))
                .ok_or_else(|| Error::invalid("raw input", "needs --size and --pix"))?,
        )?,
        _ => return Err(unsupported()),
    })
}

/// Writes a picture file, choosing the format by extension.
pub fn write(path: &str, r: &Raster, o: WriteOptions) -> Result<Vec<u8>> {
    r.reserve()?;
    let ext = extension(path);
    match ext.as_str() {
        "tif" | "tiff" => tiff::write(r, o.deflate, o.bigtiff, o.packed),
        "btf" | "tf8" => tiff::write(r, o.deflate, true, o.packed),
        "png" => png::write_raster(r),
        "bmp" | "dib" => bmp::write(r),
        "tga" => tga::write(r),
        "pfm" => pfm::write(r),
        "pam" => pnm::write_pam(r),
        "yuv" | "raw" => yuv::write(r).map(|(b, _)| b),
        _ => Err(Error::Unsupported {
            what: "output format",
            detail: format!("'.{ext}'"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_format_floats_decode_by_their_bit_layout() {
        let cases: [(u32, u32, u32, f32); 7] = [
            (0x3C00, 16, 10, 1.0),
            (0xC000, 16, 10, -2.0),
            (0x0001, 16, 10, 2f32.powi(-24)),
            (0x7BFF, 16, 10, 65504.0),
            (0x3FC0_0000, 32, 23, 1.5),
            (0x4049_0FDB, 32, 23, std::f32::consts::PI),
            (0x0000, 16, 10, 0.0),
        ];
        for (v, bits, m, want) in cases {
            assert_eq!(
                float(v, bits, m),
                want,
                "{v:#x} with {bits} bits, {m} mantissa"
            );
        }
        assert_eq!(float(0x7C00, 16, 10), f32::INFINITY);
        assert!(float(0x7C01, 16, 10).is_nan());
    }

    #[test]
    fn half_floats_stay_bit_patterns_and_fixed_point_becomes_floats() {
        let comp = |data: Vec<i32>, precision| Component {
            width: data.len() as u32,
            height: 1,
            precision,
            signed: true,
            data,
        };
        let mut halves = Image {
            components: vec![comp(vec![0x3C00, -0x4000], 16)],
        };
        let f = [(0, PixelFormat::Float(10))];
        assert_eq!(reinterpret(&mut halves, &f), Samples::Half);
        assert_eq!(halves.components[0].data, [0x3C00, 0xC000]);

        let mut fixed = Image {
            components: vec![comp(vec![384, -128], 12)],
        };
        assert_eq!(
            reinterpret(&mut fixed, &[(0, PixelFormat::Fixed(8))]),
            Samples::Float
        );
        let got: Vec<f32> = fixed.components[0]
            .data
            .iter()
            .map(|&v| f32::from_bits(v as u32))
            .collect();
        assert_eq!(got, [1.5, -0.5]);

        let mut ints = Image {
            components: vec![comp(vec![7], 8)],
        };
        assert_eq!(
            reinterpret(&mut ints, &[(0, PixelFormat::Integer)]),
            Samples::Int
        );
        assert_eq!(ints.components[0].data, [7]);
    }
}
