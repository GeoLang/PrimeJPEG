//! TIFF and BigTIFF reader and writer.

use super::rows::RowSource;
use super::{Metadata, Palette, Raster, Samples, Source, Tag, samples, stored};
use crate::decode::simd::wide;
use crate::decode::{Component, Image, MAX_SAMPLES};
use crate::error::{Error, Result};
use crate::jp2::Resolution;
use rayon::prelude::*;

/// GeoTIFF tag numbers carried through encoding.
pub const GEO_TAGS: [u16; 8] = [33550, 33922, 34264, 34735, 34736, 34737, 42112, 42113];

/// A directory entry: its tag, field type and count, and the bytes of its values wherever they lie.
struct Entry<'a> {
    tag: u16,
    kind: u16,
    count: u64,
    bytes: &'a [u8],
}

#[derive(Clone, Copy)]
/// The file's byte order.
struct Order {
    le: bool,
}

impl Order {
    fn get(self, b: &[u8], at: usize, n: usize) -> Result<u64> {
        let s = at
            .checked_add(n)
            .and_then(|e| b.get(at..e))
            .ok_or(Error::Truncated {
                what: "TIFF",
                offset: at,
            })?;
        Ok(if self.le {
            s.iter().rev().fold(0, |v, &x| (v << 8) | x as u64)
        } else {
            s.iter().fold(0, |v, &x| (v << 8) | x as u64)
        })
    }
}

/// Bytes of one value of a field type; zero for a type that is not known.
fn type_size(kind: u16) -> usize {
    match kind {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16..=18 => 8,
        _ => 0,
    }
}

/// Bytes of the numbers a value is made of: a rational is two of four.
fn element_size(kind: u16) -> usize {
    match kind {
        5 | 10 => 4,
        k => type_size(k),
    }
}

fn bad(detail: impl Into<String>) -> Error {
    Error::invalid("TIFF", detail)
}

fn unsupported(detail: impl Into<String>) -> Error {
    Error::Unsupported {
        what: "TIFF",
        detail: detail.into(),
    }
}

/// The first directory of a TIFF or BigTIFF file.
fn entries(data: &[u8]) -> Result<(Order, Vec<Entry<'_>>)> {
    let o = match data.get(0..2) {
        Some(b"II") => Order { le: true },
        Some(b"MM") => Order { le: false },
        _ => return Err(bad("no byte-order mark")),
    };
    let big = match o.get(data, 2, 2)? {
        42 => false,
        43 => true,
        v => return Err(bad(format!("version {v}"))),
    };
    let (word, at) = if big { (8, 8) } else { (4, 4) };
    let ifd = o.get(data, at, word)? as usize;
    let count = o.get(data, ifd, if big { 8 } else { 2 })?;
    let (start, size) = if big { (ifd + 8, 20) } else { (ifd + 2, 12) };
    if count > (data.len() / size) as u64 {
        return Err(bad("IFD runs past the end"));
    }
    let mut out = Vec::new();
    for i in 0..count as usize {
        let e = start + i * size;
        let tag = o.get(data, e, 2)? as u16;
        let kind = o.get(data, e + 2, 2)? as u16;
        let n = o.get(data, e + 4, word)?;
        let len = n
            .checked_mul(type_size(kind) as u64)
            .filter(|&l| l <= data.len() as u64)
            .ok_or_else(|| bad(format!("tag {tag} is too long")))? as usize;
        let field = e + 4 + word;
        let at = if len <= word {
            field
        } else {
            o.get(data, field, word)? as usize
        };
        let bytes = at
            .checked_add(len)
            .and_then(|end| data.get(at..end))
            .ok_or(Error::Truncated {
                what: "TIFF tag",
                offset: at,
            })?;
        out.push(Entry {
            tag,
            kind,
            count: n,
            bytes,
        });
    }
    Ok((o, out))
}

/// An entry's values as whole numbers.
fn values(o: Order, e: &Entry) -> Result<Vec<u64>> {
    let size = type_size(e.kind);
    if !matches!(e.kind, 1 | 3 | 4 | 16) {
        return Err(bad(format!("tag {} has type {}", e.tag, e.kind)));
    }
    (0..e.count as usize)
        .map(|i| o.get(e.bytes, i * size, size))
        .collect()
}

/// Undoes TIFF's LZW, up to `limit` bytes.
fn lzw(src: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(limit);
    let mut table: Vec<(usize, usize)> = Vec::new();
    let mut prev: Option<(usize, usize)> = None;
    let (mut pos, mut width) = (0usize, 9u32);
    while pos + width as usize <= src.len() * 8 && out.len() < limit {
        let mut code = 0usize;
        for _ in 0..width {
            code = (code << 1) | ((src[pos / 8] >> (7 - pos % 8)) & 1) as usize;
            pos += 1;
        }
        match code {
            256 => {
                table.clear();
                width = 9;
                prev = None;
                continue;
            }
            257 => break,
            _ => {}
        }
        let start = out.len();
        let entry = if code < 256 {
            out.push(code as u8);
            (start, 1)
        } else if let Some(&(o, l)) = table.get(code - 258) {
            out.extend_from_within(o..o + l);
            (start, l)
        } else if code - 258 == table.len() {
            let (o, l) = prev.ok_or_else(|| bad("LZW code before any string"))?;
            out.extend_from_within(o..o + l);
            out.push(out[o]);
            (start, l + 1)
        } else {
            return Err(bad("bad LZW code"));
        };
        if let Some((o, l)) = prev {
            table.push((o, l + 1));
        }
        prev = Some(entry);
        if table.len() + 259 >= 1 << width && width < 12 {
            width += 1;
        }
    }
    out.truncate(limit);
    Ok(out)
}

/// Undoes PackBits, up to `limit` bytes.
fn packbits(src: &[u8], limit: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(limit);
    let mut i = 0;
    while i < src.len() && out.len() < limit {
        let n = src[i] as i8;
        i += 1;
        if n >= 0 {
            let end = (i + n as usize + 1).min(src.len());
            out.extend_from_slice(&src[i..end]);
            i = end;
        } else if n != -128 {
            if let Some(&b) = src.get(i) {
                out.resize(out.len() + (1 - n as isize) as usize, b);
            }
            i += 1;
        }
    }
    out.truncate(limit);
    out
}

pub(crate) fn inflate(src: &[u8], limit: usize) -> Result<Vec<u8>> {
    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(src, limit)
        .map_err(|e| Error::invalid("Deflate data", format!("{:?}", e.status)))
}

pub(crate) fn deflate(src: &[u8]) -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec_zlib(src, 6)
}

/// How a sample is stored: its bits, the bytes they take, and whether it is a float or signed.
struct Layout {
    bits: u8,
    bytes: usize,
    float: bool,
    signed: bool,
}

/// What the directory says of the picture's data: its size and samples, how they are compressed and
/// predicted, and where the strips or tiles lie. `per` is the samples a pixel has in one plane,
/// `planes` how many planes there are.
struct Plan {
    o: Order,
    width: usize,
    height: usize,
    spp: usize,
    bps: u64,
    layout: Layout,
    photometric: u64,
    lsb: bool,
    compression: u64,
    predictor: u64,
    tiled: bool,
    cw: usize,
    ch: usize,
    across: usize,
    down: usize,
    planes: usize,
    per: usize,
    offsets: Vec<u64>,
    counts: Vec<u64>,
}

/// Reads the layout tags, refusing what is not decoded.
fn plan(o: Order, list: &[Entry]) -> Result<Plan> {
    let find = |tag: u16| list.iter().find(|e| e.tag == tag);
    let all = |tag: u16| find(tag).map(|e| values(o, e)).transpose();
    let one = |tag: u16, default: u64| -> Result<u64> {
        Ok(all(tag)?
            .and_then(|v| v.first().copied())
            .unwrap_or(default))
    };
    let width = one(256, 0)? as usize;
    let height = one(257, 0)? as usize;
    let spp = one(277, 1)? as usize;
    let bits = all(258)?.unwrap_or_else(|| vec![1]);
    let bps = *bits.first().ok_or_else(|| bad("no bits per sample"))?;
    let format = one(339, 1)?;
    let planar = one(284, 1)? == 2;
    if width == 0 || height == 0 || spp == 0 {
        return Err(bad("empty image"));
    }
    if samples(&[width, height, spp]) > MAX_SAMPLES {
        return Err(unsupported("image is too large"));
    }
    if bits.iter().any(|&b| b != bps) {
        return Err(unsupported("channels of different depths"));
    }
    let float = match (format, bps) {
        (1 | 2, 1..=16 | 32) => false,
        (3, 16 | 32) => true,
        _ => return Err(unsupported(format!("{bps}-bit samples of format {format}"))),
    };
    let tiled = find(322).is_some();
    let (cw, ch) = if tiled {
        (one(322, 0)? as usize, one(323, 0)? as usize)
    } else {
        (width, (one(278, height as u64)? as usize).min(height))
    };
    if cw == 0 || ch == 0 {
        return Err(bad("zero tile or strip size"));
    }
    if cw > width.next_multiple_of(16).max(1024) || ch > height.next_multiple_of(16).max(1024) {
        return Err(unsupported("tiles much larger than the image"));
    }
    let offsets = all(if tiled { 324 } else { 273 })?.ok_or_else(|| bad("no image data"))?;
    let counts = all(if tiled { 325 } else { 279 })?.ok_or_else(|| bad("no byte counts"))?;
    let (across, down) = (width.div_ceil(cw), height.div_ceil(ch));
    let planes = if planar { spp } else { 1 };
    if offsets.len() < across * down * planes || counts.len() < offsets.len() {
        return Err(bad("too few strips or tiles"));
    }
    Ok(Plan {
        o,
        width,
        height,
        spp,
        bps,
        layout: Layout {
            bits: bps as u8,
            bytes: if bps % 8 == 0 { bps as usize / 8 } else { 0 },
            float,
            signed: format == 2,
        },
        photometric: match (one(262, 1)?, one(332, 1)?) {
            (5, 2) => return Err(unsupported("inks other than CMYK")),
            (p, _) => p,
        },
        lsb: one(266, 1)? == 2,
        compression: one(259, 1)?,
        predictor: one(317, 1)?,
        tiled,
        cw,
        ch,
        across,
        down,
        planes,
        per: if planar { 1 } else { spp },
        offsets,
        counts,
    })
}

impl Plan {
    /// Every strip or tile lies within the file.
    fn check(&self, data: &[u8]) -> Result<()> {
        let ratio = match self.compression {
            1 => 1,
            32773 => 64,
            8 | 32946 => 1032,
            _ => 4096,
        };
        stored(
            samples(&[self.width, self.height, self.spp, self.layout.bits as usize]) / 8,
            data,
            ratio,
            "TIFF image data",
        )
    }

    /// Rows of strip or tile row `ty`: a tile is always whole, the last strip may be short.
    fn rows(&self, ty: usize) -> usize {
        if self.tiled {
            self.ch
        } else {
            self.ch.min(self.height - ty * self.ch)
        }
    }

    /// The samples of one strip or tile of plane `p`: decompressed, the predictor undone, and
    /// unpacked to a number each.
    fn chunk(&self, data: &[u8], p: usize, ty: usize, tx: usize) -> Result<Vec<u32>> {
        let (cw, per, l) = (self.cw, self.per, &self.layout);
        let k = (p * self.down + ty) * self.across + tx;
        let line = (cw * per * l.bits as usize).div_ceil(8);
        let need = line * self.rows(ty);
        let src = (self.offsets[k] as usize)
            .checked_add(self.counts[k] as usize)
            .and_then(|end| data.get(self.offsets[k] as usize..end))
            .ok_or(Error::Truncated {
                what: "TIFF image data",
                offset: self.offsets[k] as usize,
            })?;
        let mut raw = match self.compression {
            1 => src[..src.len().min(need)].to_vec(),
            5 => lzw(src, need)?,
            8 | 32946 => inflate(src, need)?,
            32773 => packbits(src, need),
            c => return Err(unsupported(format!("compression {c}"))),
        };
        raw.resize(need, 0);
        if l.bytes == 0 {
            if self.predictor != 1 {
                return Err(unsupported(format!("predictor on {}-bit samples", l.bits)));
            }
            if self.lsb {
                raw.iter_mut().for_each(|b| *b = b.reverse_bits());
            }
            return Ok(raw
                .chunks_exact(line)
                .flat_map(|r| unpack(r, cw * per, l.bits))
                .collect());
        }
        let mut le = self.o.le;
        let row = cw * per;
        if self.predictor == 3 {
            let n = row * l.bytes;
            for line in raw.chunks_mut(n) {
                for i in per..line.len() {
                    line[i] = line[i].wrapping_add(line[i - per]);
                }
                let copy = line.to_vec();
                for s in 0..row {
                    for b in 0..l.bytes {
                        line[s * l.bytes + b] = copy[b * row + s];
                    }
                }
            }
            le = false;
        }
        let order = Order { le };
        let mut samples: Vec<u32> = (0..need / l.bytes)
            .map(|i| order.get(&raw, i * l.bytes, l.bytes).map(|v| v as u32))
            .collect::<Result<_>>()?;
        if self.predictor == 2 {
            let mask = if l.bytes == 4 {
                u32::MAX
            } else {
                (1u32 << (8 * l.bytes)) - 1
            };
            for line in samples.chunks_mut(row) {
                for i in per..line.len() {
                    line[i] = line[i].wrapping_add(line[i - per]) & mask;
                }
            }
        }
        Ok(samples)
    }

    /// Writes a chunk's samples where they belong in the components, from row `y0` of `out`.
    fn place(
        &self,
        s: &[u32],
        p: usize,
        (ty, tx): (usize, usize),
        out: &mut [Vec<i32>],
        y0: usize,
    ) -> Result<()> {
        let (w, cw, per) = (self.width, self.cw, self.per);
        for y in 0..self.rows(ty) {
            let gy = ty * self.ch + y;
            if gy >= self.height {
                break;
            }
            for x in 0..cw {
                let gx = tx * cw + x;
                if gx >= w {
                    break;
                }
                for k in 0..per {
                    out[p + k][(gy - y0) * w + gx] =
                        convert(&self.layout, s[(y * cw + x) * per + k])?;
                }
            }
        }
        Ok(())
    }

    fn colours(&self) -> usize {
        match self.photometric {
            2 | 3 => 3,
            5 => 4,
            _ => 1,
        }
    }

    /// Names what the samples beyond the colours are: alpha, or plain extra channels.
    fn extras(&self, list: &[Entry], r: &mut Raster) -> Result<()> {
        let o = self.o;
        let extra = list
            .iter()
            .find(|e| e.tag == 338)
            .map(|e| values(o, e))
            .transpose()?
            .unwrap_or_default();
        r.alpha = self.spp > r.colours && matches!(extra.first(), Some(1 | 2));
        r.geo = list
            .iter()
            .filter(|e| GEO_TAGS.contains(&e.tag))
            .map(|e| {
                let size = element_size(e.kind).max(1);
                let mut d = e.bytes.to_vec();
                if !o.le {
                    for c in d.chunks_mut(size) {
                        c.reverse();
                    }
                }
                Tag {
                    tag: e.tag,
                    kind: e.kind,
                    count: e.count,
                    data: d,
                }
            })
            .collect();
        r.meta = Metadata {
            palette: r.meta.palette.take(),
            ..meta(o, list)
        };
        Ok(())
    }
}

/// Reads the first image of a TIFF or BigTIFF file.
pub fn read(data: &[u8]) -> Result<Raster> {
    let (o, list) = entries(data)?;
    let p = plan(o, &list)?;
    p.check(data)?;
    let (width, height, layout) = (p.width, p.height, &p.layout);
    let mut out = vec![vec![0i32; width * height]; p.spp];
    for plane in 0..p.planes {
        for ty in 0..p.down {
            for tx in 0..p.across {
                let s = p.chunk(data, plane, ty, tx)?;
                p.place(&s, plane, (ty, tx), &mut out, 0)?;
            }
        }
    }
    let precision = |plane: &[i32]| -> u8 {
        match (layout.float, layout.bytes, layout.signed) {
            (true, b, _) => 8 * b as u8,
            (false, 4, false) => {
                let m = plane.iter().copied().max().unwrap_or(0) as u32;
                (32 - m.leading_zeros()).max(17) as u8
            }
            (false, 4, true) => 32,
            (false, _, _) => layout.bits,
        }
    };
    let mut planes_out: Vec<Vec<i32>> = out;
    let colours = p.colours();
    match p.photometric {
        0 if !layout.float => {
            let max = if layout.signed {
                -1
            } else {
                ((1u64 << layout.bits.min(31)) - 1) as i32
            };
            for v in planes_out.iter_mut().take(1).flatten() {
                *v = max - *v;
            }
        }
        1 | 2 | 5 => {}
        3 => {
            let map = list
                .iter()
                .find(|e| e.tag == 320)
                .map(|e| values(o, e))
                .transpose()?
                .ok_or_else(|| bad("palette image without a colour map"))?;
            let n = 1usize << p.bps.min(16);
            if map.len() < 3 * n || layout.float || layout.signed {
                return Err(bad("bad colour map"));
            }
            let index = planes_out.remove(0);
            let columns = (0..3)
                .map(|c| (0..n).map(|i| map[c * n + i] as i32).collect())
                .collect();
            let indices = comp(width, height, p.bps as u8, false, index.clone());
            let palette = planes_out
                .is_empty()
                .then(|| Palette::new(indices, columns, 16))
                .flatten();
            let rgb: Vec<Vec<i32>> = (0..3)
                .map(|c| {
                    index
                        .iter()
                        .map(|&i| map[c * n + (i as usize).min(n - 1)] as i32)
                        .collect()
                })
                .collect();
            planes_out.splice(0..0, rgb);
            let components = planes_out
                .into_iter()
                .map(|data| comp(width, height, 16, false, data))
                .collect();
            let mut r = Raster::new(Image { components }, 3, false, Samples::Int);
            r.meta.palette = palette;
            return Ok(r);
        }
        p => return Err(unsupported(format!("photometric interpretation {p}"))),
    }
    if p.spp < colours {
        return Err(bad("fewer samples than colours"));
    }
    let components = planes_out
        .into_iter()
        .map(|data| {
            let pr = precision(&data);
            comp(width, height, pr, layout.signed, data)
        })
        .collect();
    let samples = match (layout.float, layout.bytes) {
        (false, _) => Samples::Int,
        (true, 2) => Samples::Half,
        _ => Samples::Float,
    };
    let mut r = Raster::new(Image { components }, colours, false, samples);
    p.extras(&list, &mut r)?;
    Ok(r)
}

/// Strip-organised integer TIFF rows decoded a strip at a time.
pub struct Rows {
    data: Source,
    plan: Plan,
    header: Raster,
    next: Vec<u32>,
    strip: Option<usize>,
    cache: Vec<Vec<i32>>,
}

impl std::fmt::Debug for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_struct("Rows").field("next", &self.next).finish()
    }
}

impl Rows {
    /// Reads the header of `data`; `None` when the file needs a whole read: tiles, palettes,
    /// inverted grey, float or 32-bit samples.
    pub fn new(data: Source) -> Result<Option<Rows>> {
        let (o, list) = entries(&data)?;
        let plan = plan(o, &list)?;
        plan.check(&data)?;
        let l = &plan.layout;
        if plan.tiled || l.float || l.bytes == 4 || !matches!(plan.photometric, 1 | 2 | 5) {
            return Ok(None);
        }
        let colours = plan.colours();
        if plan.spp < colours {
            return Err(bad("fewer samples than colours"));
        }
        let layout = (0..plan.spp)
            .map(|_| comp(plan.width, plan.height, l.bits, l.signed, Vec::new()))
            .collect();
        let mut header = Raster::new(Image { components: layout }, colours, false, Samples::Int);
        plan.extras(&list, &mut header)?;
        Ok(Some(Rows {
            next: vec![0; plan.spp],
            cache: vec![Vec::new(); plan.spp],
            strip: None,
            data,
            plan,
            header,
        }))
    }

    /// Layout, colours, alpha and metadata of the image; component data is empty.
    pub fn raster(&self) -> &Raster {
        &self.header
    }

    fn load(&mut self, s: usize) -> Result<()> {
        if self.strip == Some(s) {
            return Ok(());
        }
        let p = &self.plan;
        let n = p.rows(s) * p.width;
        for c in &mut self.cache {
            c.clear();
            c.resize(n, 0);
        }
        for plane in 0..p.planes {
            let samples = p.chunk(&self.data, plane, s, 0)?;
            p.place(&samples, plane, (s, 0), &mut self.cache, s * p.ch)?;
        }
        self.strip = Some(s);
        Ok(())
    }
}

impl RowSource for Rows {
    fn layout(&self) -> &[Component] {
        &self.header.image.components
    }

    fn samples(&self) -> Samples {
        Samples::Int
    }

    fn read(&mut self, c: usize, rows: u32, out: &mut Vec<i32>) -> Result<u32> {
        let (w, h, ch) = (
            self.plan.width,
            self.plan.height as u32,
            self.plan.ch as u32,
        );
        let start = self.next[c];
        let end = (start + rows).min(h);
        let mut y = start;
        out.clear();
        while y < end {
            let s = (y / ch) as usize;
            self.load(s)?;
            let s0 = s as u32 * ch;
            let to = (s0 + ch).min(end);
            out.extend_from_slice(&self.cache[c][(y - s0) as usize * w..(to - s0) as usize * w]);
            y = to;
        }
        self.next[c] = end;
        Ok(end - start)
    }

    fn rewind(&mut self) -> Result<()> {
        self.next.fill(0);
        Ok(())
    }
}

/// Resolution, profile and the metadata blocks the directory carries.
fn meta(o: Order, list: &[Entry]) -> Metadata {
    let bytes = |tag: u16| list.iter().find(|e| e.tag == tag).map(|e| e.bytes.to_vec());
    let rational = |tag: u16| -> Option<f64> {
        let e = list.iter().find(|e| e.tag == tag && e.kind == 5)?;
        let (n, d) = (o.get(e.bytes, 0, 4).ok()?, o.get(e.bytes, 4, 4).ok()?);
        (n > 0 && d > 0).then_some(n as f64 / d as f64)
    };
    let unit = list
        .iter()
        .find(|e| e.tag == 296)
        .and_then(|e| values(o, e).ok()?.first().copied())
        .unwrap_or(2);
    let metre = match unit {
        2 => Some(1.0 / 0.0254),
        3 => Some(100.0),
        _ => None,
    };
    Metadata {
        icc: bytes(34675),
        resolution: match (rational(282), rational(283), metre) {
            (Some(x), Some(y), Some(m)) => Some(Resolution::from_per_metre(x * m, y * m)),
            _ => None,
        },
        xmp: bytes(700),
        iptc: bytes(33723),
        ..Metadata::default()
    }
}

fn comp(width: usize, height: usize, precision: u8, signed: bool, data: Vec<i32>) -> Component {
    Component {
        width: width as u32,
        height: height as u32,
        precision,
        signed,
        data,
    }
}

/// `n` samples of `bits` bits each from a packed row, first bit highest.
fn unpack(row: &[u8], n: usize, bits: u8) -> impl Iterator<Item = u32> + '_ {
    let bits = bits as usize;
    (0..n).map(move |i| {
        let (at, end) = (i * bits, i * bits + bits);
        (at / 8..end.div_ceil(8)).fold(0u32, |a, k| a << 8 | row[k] as u32)
            >> (end.div_ceil(8) * 8 - end)
            & ((1u32 << bits) - 1)
    })
}

/// A stored sample as the value coded: sign-extended where signed, a float's bits as they are.
fn convert(l: &Layout, v: u32) -> Result<i32> {
    let up = 32 - l.bits as u32;
    Ok(match (l.float, l.signed, l.bytes) {
        (true, _, _) => v as i32,
        (false, true, _) => ((v << up) as i32) >> up,
        (false, false, 4) if v > i32::MAX as u32 => {
            return Err(unsupported("unsigned 32-bit samples above 2^31 - 1"));
        }
        _ => v as i32,
    })
}

/// Streams a TIFF or BigTIFF stripe by stripe.
#[derive(Debug)]
pub struct Writer<W> {
    out: W,
    tags: Vec<(u16, u16, u64, Vec<u8>)>,
    big: bool,
    compress: bool,
    bytes: usize,
    bits: usize,
    rps: usize,
    rows: usize,
    at: u64,
    offsets: Vec<u64>,
    counts: Vec<u64>,
    raw: Vec<u8>,
}

impl<W: std::io::Write + std::io::Seek> Writer<W> {
    /// Plans `height` rows of channels like those of `first`; `compress` uses Deflate, `bigtiff`
    /// the 64-bit format, which is also used when the samples reach 4 GB, and `packed` stores
    /// unsigned integers of other than 8 or 16 bits at their own depth.
    pub fn new(
        mut out: W,
        first: &Raster,
        height: u32,
        compress: bool,
        bigtiff: bool,
        packed: bool,
    ) -> Result<Self> {
        let c0 = first.uniform("TIFF output")?;
        let spp = first.image.components.len();
        let (width, height) = (c0.width as usize, height as usize);
        let (bytes, format) = match first.samples {
            Samples::Half => (2, 3u16),
            Samples::Float => (4, 3),
            Samples::Int => (
                match c0.precision {
                    0..=8 => 1,
                    9..=16 => 2,
                    _ => 4,
                },
                if c0.signed { 2 } else { 1 },
            ),
        };
        let bits = match c0.precision {
            p @ (1..=7 | 9..=15) if packed && first.samples == Samples::Int && !c0.signed => {
                p as usize
            }
            _ => 8 * bytes,
        };
        let row = (width * spp * bits).div_ceil(8);
        let rps = ((1 << 18) / row.max(1)).clamp(1, height.max(1));
        let big = bigtiff || (row * height) as u64 + (1 << 20) > u32::MAX as u64;
        let shorts = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut tags: Vec<(u16, u16, u64, Vec<u8>)> = Vec::new();
        let mut add = |tag: u16, kind: u16, data: Vec<u8>| {
            let n = (data.len() / type_size(kind)) as u64;
            tags.push((tag, kind, n, data));
        };
        add(256, 4, (width as u32).to_le_bytes().to_vec());
        add(257, 4, (height as u32).to_le_bytes().to_vec());
        add(258, 3, shorts(&vec![bits as u16; spp]));
        add(259, 3, shorts(&[if compress { 8 } else { 1 }]));
        let colours = match first.colours {
            4 => 4,
            3.. => 3,
            _ => 1,
        };
        add(262, 3, shorts(&[[0, 1, 0, 2, 5][colours]]));
        add(277, 3, shorts(&[spp as u16]));
        add(278, 4, (rps as u32).to_le_bytes().to_vec());
        add(284, 3, shorts(&[1]));
        if spp > colours {
            let extra: Vec<u16> = (colours..spp)
                .map(|i| if i == colours && first.alpha { 2 } else { 0 })
                .collect();
            add(338, 3, shorts(&extra));
        }
        add(339, 3, shorts(&vec![format; spp]));
        out.write_all(if big {
            b"II\x2B\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
        } else {
            b"II\x2A\x00\x00\x00\x00\x00"
        })?;
        let m = &first.meta;
        if let Some(r) = m.resolution {
            let (x, y) = r.per_metre();
            for (tag, v) in [(282u16, x), (283, y)] {
                let n = (v * 0.0254 * 1000.0).round() as u32;
                tags.push((
                    tag,
                    5,
                    1,
                    [n, 1000].iter().flat_map(|v| v.to_le_bytes()).collect(),
                ));
            }
            tags.push((296, 3, 1, 2u16.to_le_bytes().to_vec()));
        }
        for (tag, kind, data) in [
            (34675u16, 7u16, &m.icc),
            (700, 1, &m.xmp),
            (33723, 7, &m.iptc),
        ] {
            if let Some(d) = data {
                tags.push((tag, kind, d.len() as u64, d.clone()));
            }
        }
        for g in &first.geo {
            if type_size(g.kind) > 0 {
                tags.push((g.tag, g.kind, g.count, g.data.clone()));
            }
        }
        Ok(Writer {
            out,
            tags,
            big,
            compress,
            bytes,
            bits,
            rps,
            rows: 0,
            at: if big { 16 } else { 8 },
            offsets: Vec::new(),
            counts: Vec::new(),
            raw: Vec::new(),
        })
    }

    fn strip(&mut self) -> Result<()> {
        let n = if self.compress {
            let z = deflate(&self.raw);
            self.out.write_all(&z)?;
            z.len()
        } else {
            self.out.write_all(&self.raw)?;
            self.raw.len()
        };
        self.offsets.push(self.at);
        self.counts.push(n as u64);
        self.at += n as u64;
        self.raw.clear();
        self.rows = 0;
        Ok(())
    }

    /// Appends the rows of `stripe`.
    pub fn rows(&mut self, stripe: &Raster) -> Result<()> {
        let comps = &stripe.image.components;
        let (w, h, b) = (
            comps[0].width as usize,
            comps[0].height as usize,
            self.bytes,
        );
        let bits = self.bits;
        let line = (w * comps.len() * bits).div_ceil(8);
        let mut y = 0;
        while y < h {
            let k = (self.rps - self.rows).min(h - y);
            let at = self.raw.len();
            self.raw.resize(at + k * line, 0);
            if line > 0 {
                let raw = &mut self.raw[at..];
                crate::parallel(|| {
                    raw.par_chunks_mut(line).enumerate().for_each(|(i, row)| {
                        wide(
                            #[inline(always)]
                            || match bits % 8 {
                                0 => pack(row, comps, (y + i) * w, b),
                                _ => pack_bits(row, comps, (y + i) * w, bits),
                            },
                        )
                    })
                });
            }
            (y, self.rows) = (y + k, self.rows + k);
            if self.rows == self.rps {
                self.strip()?;
            }
        }
        Ok(())
    }

    /// Writes the last strip and the directory, and returns the sink.
    pub fn finish(mut self) -> Result<W> {
        if self.rows > 0 {
            self.strip()?;
        }
        let big = self.big;
        let longs = |v: &[u64]| -> (u16, Vec<u8>) {
            if big {
                (16, v.iter().flat_map(|x| x.to_le_bytes()).collect())
            } else {
                (
                    4,
                    v.iter().flat_map(|&x| (x as u32).to_le_bytes()).collect(),
                )
            }
        };
        let mut tags = std::mem::take(&mut self.tags);
        let (k, d) = longs(&self.offsets);
        tags.push((273, k, (d.len() / type_size(k)) as u64, d));
        let (k, d) = longs(&self.counts);
        tags.push((279, k, (d.len() / type_size(k)) as u64, d));
        tags.sort_by_key(|t| t.0);
        tags.dedup_by_key(|t| t.0);
        let ifd_at = (self.at + 1) & !1;
        let word = if big { 8 } else { 4 };
        let entry = if big { 20 } else { 12 };
        let mut extra_at = ifd_at as usize + if big { 8 } else { 2 } + tags.len() * entry + word;
        let mut ifd = vec![0; (ifd_at - self.at) as usize];
        let mut tail = Vec::new();
        if big {
            ifd.extend_from_slice(&(tags.len() as u64).to_le_bytes());
        } else {
            ifd.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        }
        for (tag, kind, count, data) in &tags {
            ifd.extend_from_slice(&tag.to_le_bytes());
            ifd.extend_from_slice(&kind.to_le_bytes());
            if big {
                ifd.extend_from_slice(&count.to_le_bytes());
            } else {
                ifd.extend_from_slice(&(*count as u32).to_le_bytes());
            }
            if data.len() <= word {
                let mut v = data.clone();
                v.resize(word, 0);
                ifd.extend_from_slice(&v);
            } else {
                if big {
                    ifd.extend_from_slice(&(extra_at as u64).to_le_bytes());
                } else {
                    ifd.extend_from_slice(&(extra_at as u32).to_le_bytes());
                }
                tail.extend_from_slice(data);
                if data.len() % 2 == 1 {
                    tail.push(0);
                }
                extra_at += data.len().div_ceil(2) * 2;
            }
        }
        ifd.extend_from_slice(&vec![0; word]);
        if !big && self.at + (ifd.len() + tail.len()) as u64 > u32::MAX as u64 {
            return Err(unsupported("file over 4 GB, write BigTIFF"));
        }
        self.out.write_all(&ifd)?;
        self.out.write_all(&tail)?;
        self.out
            .seek(std::io::SeekFrom::Start(if big { 8 } else { 4 }))?;
        if big {
            self.out.write_all(&ifd_at.to_le_bytes())?;
        } else {
            self.out.write_all(&(ifd_at as u32).to_le_bytes())?;
        }
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Writes a row of pixels at `bits` bits a sample, packed with no padding between samples.
fn pack_bits(row: &mut [u8], comps: &[Component], at: usize, bits: usize) {
    let (mut acc, mut n, mut o) = (0u32, 0, 0);
    for x in at..at + comps[0].width as usize {
        for c in comps {
            acc = acc << bits | c.data[x] as u32 & ((1 << bits) - 1);
            n += bits;
            while n >= 8 {
                n -= 8;
                row[o] = (acc >> n) as u8;
                o += 1;
            }
        }
    }
    if n > 0 {
        row[o] = (acc << (8 - n)) as u8;
    }
}

#[inline(always)]
/// Writes a row of pixels at `b` bytes a sample.
fn pack(row: &mut [u8], comps: &[Component], at: usize, b: usize) {
    let w = row.len() / comps.len() / b;
    let src = |c: usize| &comps[c].data[at..at + w];
    match (comps.len(), b) {
        (1, 1) => row.iter_mut().zip(src(0)).for_each(|(d, &v)| *d = v as u8),
        (3, 1) => {
            for (d, ((&r, &g), &b)) in row
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(src(0).iter().zip(src(1)).zip(src(2)))
            {
                *d = [r as u8, g as u8, b as u8];
            }
        }
        (1, 2) => {
            for (d, &v) in row.as_chunks_mut::<2>().0.iter_mut().zip(src(0)) {
                *d = (v as u16).to_le_bytes();
            }
        }
        (3, 2) => {
            for (d, ((&r, &g), &b)) in row
                .as_chunks_mut::<6>()
                .0
                .iter_mut()
                .zip(src(0).iter().zip(src(1)).zip(src(2)))
            {
                let [r, g, b] = [r, g, b].map(|v| (v as u16).to_le_bytes());
                *d = [r[0], r[1], g[0], g[1], b[0], b[1]];
            }
        }
        (n, b) => {
            for c in 0..n {
                for (d, &v) in row.chunks_exact_mut(n * b).zip(src(c)) {
                    d[c * b..c * b + b].copy_from_slice(&v.to_le_bytes()[..b]);
                }
            }
        }
    }
}

/// Writes a TIFF; `compress` uses Deflate, `bigtiff` the 64-bit format, `packed` keeps odd depths.
pub fn write(r: &Raster, compress: bool, bigtiff: bool, packed: bool) -> Result<Vec<u8>> {
    let height = r.uniform("TIFF output")?.height;
    let mut w = Writer::new(
        std::io::Cursor::new(Vec::new()),
        r,
        height,
        compress,
        bigtiff,
        packed,
    )?;
    w.rows(r)?;
    Ok(w.finish()?.into_inner())
}
