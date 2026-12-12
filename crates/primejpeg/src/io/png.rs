//! PNG reader and writer.

use super::{Metadata, Palette, Raster, Samples, samples};
use crate::decode::{Component, Image, MAX_SAMPLES};
use crate::error::{Error, Result};
use crate::jp2::Resolution;

/// The table of the CRC-32 every chunk ends in.
const CRC: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

fn crc(c: u32, bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .fold(c, |c, &b| CRC[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8))
}

/// Writes a chunk: length, type, data and the CRC of the last two.
fn chunk(out: &mut impl std::io::Write, kind: &[u8; 4], body: &[u8]) -> Result<()> {
    out.write_all(&(body.len() as u32).to_be_bytes())?;
    out.write_all(kind)?;
    out.write_all(body)?;
    out.write_all(&(!crc(crc(!0, kind), body)).to_be_bytes())?;
    Ok(())
}

/// Streams an 8- or 16-bit PNG with stored zlib blocks stripe by stripe.
#[derive(Debug)]
pub struct Writer<W> {
    out: W,
    deep: bool,
    left: u64,
    room: u64,
    crc: u32,
    adler: (u32, u32),
    buf: Vec<u8>,
}

impl<W: std::io::Write> Writer<W> {
    /// Writes the header of `height` rows of channels like those of `first`; `None` for signed,
    /// empty or mismatched channels.
    pub fn new(mut out: W, first: &Image, height: u32, meta: &Metadata) -> Result<Option<Self>> {
        let Some(c0) = first.components.first() else {
            return Ok(None);
        };
        let n = first.components.len().min(4);
        let comps = &first.components[..n];
        if comps.iter().any(|c| {
            c.width != c0.width
                || c.height != c0.height
                || c.signed
                || !(1..=32).contains(&c.precision)
        }) || c0.width == 0
            || height == 0
        {
            return Ok(None);
        }
        let deep = comps.iter().any(|c| c.precision > 8);
        let bits = if deep { 16u8 } else { 8 };
        out.write_all(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])?;
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&c0.width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[bits, [0u8, 4, 2, 6][n - 1], 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr)?;
        put_meta(&mut out, meta)?;
        let raw = height as u64 * (1 + c0.width as u64 * n as u64 * (bits as u64 / 8));
        let len = 2 + 5 * raw.div_ceil(65535) + raw + 4;
        out.write_all(&(len as u32).to_be_bytes())?;
        let mut w = Writer {
            out,
            deep,
            left: raw,
            room: 0,
            crc: crc(!0, b"IDAT"),
            adler: (1, 0),
            buf: Vec::new(),
        };
        w.out.write_all(b"IDAT")?;
        w.raw(&[0x78, 0x01])?;
        Ok(Some(w))
    }

    /// Bytes of the IDAT chunk being written, counted into its CRC.
    fn raw(&mut self, bytes: &[u8]) -> Result<()> {
        self.crc = crc(self.crc, bytes);
        self.out.write_all(bytes)?;
        Ok(())
    }

    /// Image bytes as stored deflate blocks, 65535 bytes at most each, spread over IDAT chunks.
    fn put(&mut self, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            if self.room == 0 {
                let n = self.left.min(65535);
                let mut head = [(n == self.left) as u8, 0, 0, 0, 0];
                head[1..3].copy_from_slice(&(n as u16).to_le_bytes());
                head[3..].copy_from_slice(&(!(n as u16)).to_le_bytes());
                self.raw(&head)?;
                self.room = n;
            }
            let (now, rest) = data.split_at((self.room as usize).min(data.len()));
            let (mut a, mut b) = self.adler;
            for part in now.chunks(5552) {
                for &x in part {
                    a += x as u32;
                    b += a;
                }
                (a, b) = (a % 65521, b % 65521);
            }
            self.adler = (a, b);
            self.raw(now)?;
            self.room -= now.len() as u64;
            self.left -= now.len() as u64;
            data = rest;
        }
        Ok(())
    }

    /// Appends the rows of `stripe`.
    pub fn rows(&mut self, stripe: &Image) -> Result<()> {
        let comps = &stripe.components[..stripe.components.len().min(4)];
        let w = comps[0].width as usize;
        let out_max = if self.deep { 65535u64 } else { 255 };
        let mut buf = std::mem::take(&mut self.buf);
        for y in 0..comps[0].height as usize {
            buf.clear();
            buf.push(0);
            for x in 0..w {
                for c in comps {
                    let max = (1u64 << c.precision) - 1;
                    let v = c.data[y * w + x].max(0) as u64;
                    let v = (v.min(max) * out_max + max / 2) / max;
                    if self.deep {
                        buf.extend_from_slice(&(v as u16).to_be_bytes());
                    } else {
                        buf.push(v as u8);
                    }
                }
            }
            self.put(&buf)?;
        }
        self.buf = buf;
        Ok(())
    }

    /// Ends the stream and returns the sink.
    pub fn finish(mut self) -> Result<W> {
        let (a, b) = self.adler;
        self.raw(&((b << 16) | a).to_be_bytes())?;
        let c = !self.crc;
        self.out.write_all(&c.to_be_bytes())?;
        chunk(&mut self.out, b"IEND", &[])?;
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Writes PNG from up to four channels; `None` for signed, empty or mismatched channels.
pub fn write(image: &Image) -> Option<Vec<u8>> {
    let height = image.components.first()?.height;
    let mut w = Writer::new(Vec::new(), image, height, &Metadata::default()).ok()??;
    w.rows(image).ok()?;
    w.finish().ok()
}

const XMP: &[u8] = b"XML:com.adobe.xmp\0";

/// The chunks that carry resolution, profile and metadata.
fn put_meta(out: &mut impl std::io::Write, m: &Metadata) -> Result<()> {
    if let Some(icc) = &m.icc {
        let mut body = b"ICC\0\0".to_vec();
        body.extend(super::tiff::deflate(icc));
        chunk(out, b"iCCP", &body)?;
    }
    if let Some(r) = m.resolution {
        let (x, y) = r.per_metre();
        let mut body = (x.round() as u32).to_be_bytes().to_vec();
        body.extend((y.round() as u32).to_be_bytes());
        body.push(1);
        chunk(out, b"pHYs", &body)?;
    }
    if let Some(exif) = &m.exif {
        chunk(out, b"eXIf", exif)?;
    }
    if let Some(xmp) = &m.xmp {
        let mut body = XMP.to_vec();
        body.extend([0, 0, 0, 0]);
        body.extend(xmp);
        chunk(out, b"iTXt", &body)?;
    }
    Ok(())
}

/// Takes what a chunk of type `kind` adds to the metadata.
fn get_meta(m: &mut Metadata, kind: &[u8], body: &[u8]) -> Result<()> {
    match kind {
        b"iCCP" => {
            let at = body
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| bad("iCCP name"))?;
            let z = body.get(at + 2..).ok_or_else(|| bad("iCCP"))?;
            m.icc = Some(super::tiff::inflate(z, 1 << 24)?);
        }
        b"pHYs" if body.len() == 9 && body[8] == 1 => {
            let x = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
            let y = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
            if x > 0 && y > 0 {
                m.resolution = Some(Resolution::from_per_metre(x as f64, y as f64));
            }
        }
        b"eXIf" => m.exif = Some(body.to_vec()),
        b"iTXt" if body.starts_with(XMP) && body.len() >= XMP.len() + 2 => {
            let rest = &body[XMP.len()..];
            let compressed = rest[0] == 1;
            let mut text = &rest[2..];
            for _ in 0..2 {
                let at = text
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or_else(|| bad("iTXt"))?;
                text = &text[at + 1..];
            }
            m.xmp = Some(if compressed {
                super::tiff::inflate(text, 1 << 24)?
            } else {
                text.to_vec()
            });
        }
        _ => {}
    }
    Ok(())
}

/// Writes PNG with its metadata; `None` for signed, empty or mismatched channels.
pub fn write_raster(r: &Raster) -> Result<Vec<u8>> {
    let image = &r.image;
    let height = image.components.first().map_or(0, |c| c.height);
    let mut w = Writer::new(Vec::new(), image, height, &r.meta)?.ok_or(Error::Unsupported {
        what: "PNG output",
        detail: "channels are signed, empty or differ in size".into(),
    })?;
    w.rows(image)?;
    w.finish()
}

fn bad(detail: impl Into<String>) -> Error {
    Error::invalid("PNG", detail)
}

/// Undoes each row's filter in place; a row is its filter byte and `stride` bytes.
fn unfilter(rows: &mut [u8], stride: usize, bpp: usize) -> Result<()> {
    let line = stride + 1;
    for y in 0..rows.len() / line {
        let (done, rest) = rows.split_at_mut(y * line);
        let prev = if y > 0 {
            Some(&done[(y - 1) * line + 1..])
        } else {
            None
        };
        let cur = &mut rest[..line];
        let kind = cur[0];
        let cur = &mut cur[1..];
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] as i16 } else { 0 };
            let b = prev.map_or(0, |p| p[i] as i16);
            let c = if i >= bpp {
                prev.map_or(0, |p| p[i - bpp] as i16)
            } else {
                0
            };
            let add = match kind {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => {
                    let p = a + b - c;
                    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                f => return Err(bad(format!("filter type {f}"))),
            };
            cur[i] = cur[i].wrapping_add(add as u8);
        }
    }
    Ok(())
}

/// Reads a PNG file.
pub fn read(data: &[u8]) -> Result<Raster> {
    if data.get(..8) != Some(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A][..]) {
        return Err(bad("no PNG signature"));
    }
    let (mut ihdr, mut plte, mut trns, mut idat) = (None, None, None, Vec::new());
    let mut meta = Metadata::default();
    let mut at = 8;
    while at + 8 <= data.len() {
        let len = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
        let kind = &data[at + 4..at + 8];
        let body = data
            .get(at + 8..(at + 8).saturating_add(len))
            .ok_or(Error::Truncated {
                what: "PNG chunk",
                offset: at,
            })?;
        match kind {
            b"IHDR" => ihdr = Some(body),
            b"PLTE" => plte = Some(body),
            b"tRNS" => trns = Some(body),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            k => get_meta(&mut meta, k, body)?,
        }
        at += 12 + len;
    }
    let h = ihdr
        .filter(|h| h.len() >= 13)
        .ok_or_else(|| bad("no IHDR"))?;
    let width = u32::from_be_bytes([h[0], h[1], h[2], h[3]]) as usize;
    let height = u32::from_be_bytes([h[4], h[5], h[6], h[7]]) as usize;
    let (depth, ct, interlace) = (h[8] as usize, h[9], h[12]);
    let channels = match (ct, depth) {
        (0, 1 | 2 | 4 | 8 | 16) => 1,
        (3, 1 | 2 | 4 | 8) => 1,
        (2 | 4 | 6, 8 | 16) => [0, 0, 3, 0, 2, 0, 4][ct as usize],
        _ => return Err(bad(format!("colour type {ct} at {depth} bits"))),
    };
    if width == 0 || height == 0 || samples(&[width, height, channels]) > MAX_SAMPLES {
        return Err(bad("bad size"));
    }
    let passes: &[(usize, usize, usize, usize)] = if interlace == 1 {
        &[
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ]
    } else {
        &[(0, 0, 1, 1)]
    };
    let geometry: Vec<(usize, usize, usize)> = passes
        .iter()
        .map(|&(x0, y0, dx, dy)| {
            let pw = (width + dx - 1 - x0) / dx;
            let ph = (height + dy - 1 - y0) / dy;
            let stride = (pw * channels * depth).div_ceil(8);
            (pw, ph, stride)
        })
        .collect();
    let total: usize = geometry
        .iter()
        .filter(|g| g.0 > 0 && g.1 > 0)
        .map(|g| g.1 * (g.2 + 1))
        .sum();
    let mut raw = super::tiff::inflate(&idat, total)?;
    if raw.len() < total {
        return Err(Error::Truncated {
            what: "PNG image data",
            offset: raw.len(),
        });
    }
    let bpp = (channels * depth).div_ceil(8);
    let mut planes = vec![vec![0i32; width * height]; channels];
    let mut start = 0;
    for (&(x0, y0, dx, dy), &(pw, ph, stride)) in passes.iter().zip(&geometry) {
        if pw == 0 || ph == 0 {
            continue;
        }
        let rows = &mut raw[start..start + ph * (stride + 1)];
        start += ph * (stride + 1);
        unfilter(rows, stride, bpp)?;
        for y in 0..ph {
            let line = &rows[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
            for x in 0..pw {
                for (c, plane) in planes.iter_mut().enumerate() {
                    let k = x * channels + c;
                    let v = match depth {
                        16 => u16::from_be_bytes([line[2 * k], line[2 * k + 1]]) as i32,
                        8 => line[k] as i32,
                        d => {
                            let bit = k * d;
                            ((line[bit / 8] >> (8 - d - bit % 8)) & ((1 << d) - 1) as u8) as i32
                        }
                    };
                    plane[(y0 + y * dy) * width + x0 + x * dx] = v;
                }
            }
        }
    }
    let comp = |precision: usize, data: Vec<i32>| Component {
        width: width as u32,
        height: height as u32,
        precision: precision as u8,
        signed: false,
        data,
    };
    if ct == 3 {
        let pal = plte.ok_or_else(|| bad("palette image without PLTE"))?;
        let alpha = trns.is_some();
        let n = pal.len() / 3;
        let entry = |i: i32, c: usize| -> i32 {
            let i = (i as usize).min(n.saturating_sub(1));
            if c < 3 {
                pal.get(i * 3 + c).copied().unwrap_or(0) as i32
            } else {
                trns.and_then(|t| t.get(i)).copied().unwrap_or(255) as i32
            }
        };
        let components = (0..3 + alpha as usize)
            .map(|c| comp(8, planes[0].iter().map(|&i| entry(i, c)).collect()))
            .collect();
        let mut r = Raster::new(Image { components }, 3, alpha, Samples::Int);
        r.meta = meta;
        let columns = (0..3 + alpha as usize)
            .map(|c| (0..n as i32).map(|i| entry(i, c)).collect())
            .collect();
        let indices = planes.swap_remove(0);
        r.meta.palette = Palette::new(comp(depth, indices), columns, 8);
        return Ok(r);
    }
    let colours = if ct == 2 || ct == 6 { 3 } else { 1 };
    let alpha = ct == 4 || ct == 6;
    let components = planes.into_iter().map(|p| comp(depth, p)).collect();
    let mut r = Raster::new(Image { components }, colours, alpha, Samples::Int);
    r.meta = meta;
    Ok(r)
}
