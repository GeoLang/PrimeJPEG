//! PBM, PGM, PPM and PAM reader and writer.

use super::rows::RowSource;
use super::{Raster, Samples, Source, budget, stored};
use crate::decode::{Component, Image};
use crate::error::{Error, Result};
use rayon::prelude::*;

fn tokens(data: &[u8], count: usize) -> Result<(Vec<String>, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while out.len() < count {
        while i < data.len() && (data[i].is_ascii_whitespace() || data[i] == b'#') {
            if data[i] == b'#' {
                while i < data.len() && data[i] != b'\n' {
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        let s = i;
        while i < data.len() && !data[i].is_ascii_whitespace() {
            i += 1;
        }
        if s == i {
            return Err(Error::invalid("PNM", "header is truncated"));
        }
        out.push(String::from_utf8_lossy(&data[s..i]).into_owned());
    }
    Ok((out, i + 1))
}

pub(crate) fn number(s: &str, what: &'static str) -> Result<u32> {
    s.parse()
        .map_err(|_| Error::invalid(what, format!("bad number '{s}'")))
}

/// The binary P5 or P6 equivalent of an ASCII P1, P2 or P3 file or a P4 bitmap; bitmaps become
/// 1-bit grey with 0 for black.
fn binary(data: &[u8]) -> Result<Option<Vec<u8>>> {
    let (bitmap, channels) = match data.get(..2) {
        Some(b"P1" | b"P4") => (true, 1),
        Some(b"P2") => (false, 1),
        Some(b"P3") => (false, 3),
        _ => return Ok(None),
    };
    let (t, start) = tokens(data, if bitmap { 3 } else { 4 })?;
    let width = number(&t[1], "PNM")?;
    let height = number(&t[2], "PNM")?;
    let max = if bitmap { 1 } else { number(&t[3], "PNM")? };
    if !(1..=65535).contains(&max) {
        return Err(Error::invalid("PNM", "bad maximum value"));
    }
    let n = width as u64 * height as u64 * channels as u64;
    let body = data.get(start.min(data.len())..).unwrap_or_default();
    let bytes = if max > 255 { 2 } else { 1 };
    let kind = if channels == 3 { "P6" } else { "P5" };
    let mut out = format!("{kind}\n{width} {height}\n{max}\n").into_bytes();
    if &data[..2] == b"P4" {
        let row = width.div_ceil(8) as usize;
        stored(row as u64 * height as u64, body, 1, "PBM samples")?;
        budget(n, body, 8, "PBM samples")?;
        for line in body.chunks_exact(row).take(height as usize) {
            out.extend((0..width as usize).map(|x| !line[x / 8] >> (7 - x % 8) & 1));
        }
        return Ok(Some(out));
    }
    budget(n, body, 1, "PNM samples")?;
    out.reserve(n as usize * bytes);
    let mut i = 0;
    let mut left = n;
    while left > 0 {
        match body.get(i) {
            None => {
                return Err(Error::Truncated {
                    what: "PNM samples",
                    offset: data.len(),
                });
            }
            Some(b'#') => {
                while body.get(i).is_some_and(|&c| c != b'\n') {
                    i += 1;
                }
            }
            Some(c) if c.is_ascii_whitespace() => i += 1,
            Some(&c) if bitmap => {
                if !matches!(c, b'0' | b'1') {
                    return Err(Error::invalid("PBM", "sample is not 0 or 1"));
                }
                out.push(b'1' - c);
                i += 1;
                left -= 1;
            }
            Some(_) => {
                let s = i;
                while body.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                }
                let v = std::str::from_utf8(&body[s..i])
                    .ok()
                    .and_then(|d| d.parse::<u32>().ok())
                    .filter(|&v| v <= max)
                    .ok_or_else(|| Error::invalid("PNM", "bad sample"))?;
                match bytes {
                    2 => out.extend_from_slice(&(v as u16).to_be_bytes()),
                    _ => out.push(v as u8),
                }
                left -= 1;
            }
        }
    }
    Ok(Some(out))
}

#[derive(Debug)]
struct Header {
    channels: usize,
    bytes: usize,
    start: usize,
    layout: Component,
}

fn header(data: &[u8]) -> Result<Header> {
    let (t, start) = tokens(data, 4)?;
    let channels = match t[0].as_str() {
        "P5" => 1,
        "P6" => 3,
        m => return Err(Error::invalid("PNM", format!("unsupported type {m}"))),
    };
    let width = number(&t[1], "PNM")?;
    let height = number(&t[2], "PNM")?;
    let max = number(&t[3], "PNM")?;
    if width == 0 || height == 0 || max == 0 || max > 65535 {
        return Err(Error::invalid("PNM", "bad size or maximum value"));
    }
    let bytes = if max > 255 { 2 } else { 1 };
    let n = width as usize * height as usize;
    if data.len() < start + n * channels * bytes {
        return Err(Error::Truncated {
            what: "PNM samples",
            offset: data.len(),
        });
    }
    Ok(Header {
        channels,
        bytes,
        start,
        layout: Component {
            width,
            height,
            precision: (32 - max.leading_zeros()) as u8,
            signed: false,
            data: Vec::new(),
        },
    })
}

impl Header {
    fn rows(&self, data: &[u8], c: usize, y: std::ops::Range<u32>, out: &mut Vec<i32>) {
        let (n, b) = (self.channels, self.bytes);
        let row = self.layout.width as usize * n * b;
        let body = &data[self.start + y.start as usize * row..self.start + y.end as usize * row];
        match b {
            2 => out.extend(
                body.chunks_exact(n * 2)
                    .map(|p| u16::from_be_bytes([p[2 * c], p[2 * c + 1]]) as i32),
            ),
            _ => out.extend(body.chunks_exact(n).map(|p| p[c] as i32)),
        }
    }

    /// Rows `y` of every channel in one pass over the file, channel `c` into `out` and the
    /// others into `rest`.
    fn split(
        &self,
        data: &[u8],
        y: std::ops::Range<u32>,
        c: usize,
        out: &mut Vec<i32>,
        rest: &mut [(u32, Vec<i32>)],
    ) {
        let row = self.layout.width as usize * 3 * self.bytes;
        let body = &data[self.start + y.start as usize * row..self.start + y.end as usize * row];
        for (k, (at, v)) in rest.iter_mut().enumerate() {
            *at = y.start;
            v.clear();
            if k != c {
                v.reserve_exact(body.len() / (3 * self.bytes));
            }
        }
        out.reserve_exact(body.len() / (3 * self.bytes));
        let bytes = self.bytes;
        crate::decode::simd::wide(
            #[inline(always)]
            || {
                for line in body.chunks_exact(row) {
                    for k in 0..3 {
                        let dst = if k == c { &mut *out } else { &mut rest[k].1 };
                        match bytes {
                            2 => dst.extend(
                                line.as_chunks::<6>()
                                    .0
                                    .iter()
                                    .map(|p| u16::from_be_bytes([p[2 * k], p[2 * k + 1]]) as i32),
                            ),
                            _ => dst.extend(line.as_chunks::<3>().0.iter().map(|p| p[k] as i32)),
                        }
                    }
                }
            },
        );
        rest[c].0 = u32::MAX;
    }
}

/// Reads a PBM, PGM or PPM file, binary or ASCII.
pub fn read(data: &[u8]) -> Result<Image> {
    if let Some(b) = binary(data)? {
        return read(&b);
    }
    let h = header(data)?;
    let height = h.layout.height;
    let components = (0..h.channels)
        .map(|c| {
            let mut v = Vec::new();
            h.rows(data, c, 0..height, &mut v);
            Component {
                data: v,
                ..h.layout.clone()
            }
        })
        .collect();
    Ok(Image { components })
}

/// PBM, PGM or PPM rows pulled from the file as they are needed; ASCII files and bitmaps are
/// expanded in memory first.
#[derive(Debug)]
pub struct Rows {
    data: Source,
    head: Header,
    layout: Vec<Component>,
    next: Vec<u32>,
    held: Vec<(u32, Vec<i32>)>,
}

impl Rows {
    /// Reads the header of `data`.
    pub fn new(data: Source) -> Result<Rows> {
        let data = match binary(&data)? {
            Some(b) => Source::from(b),
            None => data,
        };
        let head = header(&data)?;
        Ok(Rows {
            layout: vec![head.layout.clone(); head.channels],
            next: vec![0; head.channels],
            held: vec![(u32::MAX, Vec::new()); head.channels],
            data,
            head,
        })
    }
}

impl RowSource for Rows {
    fn layout(&self) -> &[Component] {
        &self.layout
    }

    fn samples(&self) -> Samples {
        Samples::Int
    }

    fn read(&mut self, c: usize, rows: u32, out: &mut Vec<i32>) -> Result<u32> {
        let y = self.next[c];
        let n = rows.min(self.head.layout.height - y);
        let w = self.head.layout.width as usize;
        let (at, held) = &mut self.held[c];
        if *at == y && held.len() == n as usize * w {
            std::mem::swap(out, held);
            *at = u32::MAX;
        } else if self.head.channels == 3 && self.next.iter().all(|&v| v == y) {
            out.clear();
            self.head
                .split(&self.data, y..y + n, c, out, &mut self.held);
        } else {
            out.clear();
            self.head.rows(&self.data, c, y..y + n, out);
        }
        self.next[c] = y + n;
        let low = self.next.iter().min().copied().unwrap_or(0) as usize;
        let row = self.head.layout.width as usize * self.head.channels * self.head.bytes;
        self.data.consume(self.head.start + low * row);
        Ok(n)
    }

    fn interleaved(&self) -> Option<usize> {
        Some(self.head.bytes)
    }

    fn interleaved_whole(&self) -> Option<&[u8]> {
        let l = &self.head.layout;
        let all = l.width as usize * l.height as usize * self.head.channels * self.head.bytes;
        self.data.get(self.head.start..self.head.start + all)
    }

    fn read_interleaved(&mut self, rows: u32, out: &mut Vec<u8>) -> Result<u32> {
        let y = self.next.iter().min().copied().unwrap_or(0);
        let n = rows.min(self.head.layout.height - y);
        let row = self.head.layout.width as usize * self.head.channels * self.head.bytes;
        let at = self.head.start + y as usize * row;
        out.clear();
        out.extend_from_slice(&self.data[at..at + n as usize * row]);
        self.next.fill(y + n);
        self.held.iter_mut().for_each(|h| h.0 = u32::MAX);
        self.data.consume(at + n as usize * row);
        Ok(n)
    }

    fn rewind(&mut self) -> Result<()> {
        self.next.fill(0);
        self.held.iter_mut().for_each(|h| h.0 = u32::MAX);
        self.data.restart();
        Ok(())
    }
}

/// Streams a PGM or PPM file stripe by stripe.
#[derive(Debug)]
pub struct Writer<W> {
    out: W,
    n: usize,
    bytes: usize,
    buf: Vec<u8>,
}

impl<W: std::io::Write> Writer<W> {
    /// Writes the header of `height` rows of channels like those of `first`; `None` for signed,
    /// deeper than 16-bit or mismatched channels.
    pub fn new(mut out: W, first: &Image, height: u32) -> Result<Option<Self>> {
        let Some(c0) = first.components.first() else {
            return Ok(None);
        };
        let n = if first.components.len() >= 3 { 3 } else { 1 };
        if first.components[..n].iter().any(|c| {
            c.width != c0.width
                || c.height != c0.height
                || c.precision != c0.precision
                || c.signed
                || !(1..=16).contains(&c.precision)
        }) {
            return Ok(None);
        }
        let max = (1u32 << c0.precision) - 1;
        let kind = if n == 3 { "P6" } else { "P5" };
        write!(out, "{kind}\n{} {height}\n{max}\n", c0.width)?;
        Ok(Some(Writer {
            out,
            n,
            bytes: if max > 255 { 2 } else { 1 },
            buf: Vec::new(),
        }))
    }

    /// Appends the rows of `stripe`.
    pub fn rows(&mut self, stripe: &Image) -> Result<()> {
        let (n, bytes) = (self.n, self.bytes);
        let comps = &stripe.components[..n];
        let w = comps[0].width as usize;
        if w == 0 {
            return Ok(());
        }
        self.buf.resize(comps[0].data.len() * n * bytes, 0);
        crate::parallel(|| {
            self.buf
                .par_chunks_mut(w * n * bytes)
                .enumerate()
                .for_each(|(y, row)| {
                    let src = |k: usize| &comps[k].data[y * w..(y + 1) * w];
                    match (n, bytes) {
                        (3, 1) => {
                            for (d, ((&r, &g), &b)) in row
                                .as_chunks_mut::<3>()
                                .0
                                .iter_mut()
                                .zip(src(0).iter().zip(src(1)).zip(src(2)))
                            {
                                d.copy_from_slice(&[r as u8, g as u8, b as u8]);
                            }
                        }
                        (_, 1) => {
                            for (d, &v) in row.iter_mut().zip(src(0)) {
                                *d = v as u8;
                            }
                        }
                        _ => {
                            for k in 0..n {
                                for (d, &v) in row.chunks_exact_mut(n * 2).zip(src(k)) {
                                    d[2 * k..2 * k + 2].copy_from_slice(&(v as u16).to_be_bytes());
                                }
                            }
                        }
                    }
                })
        });
        self.out.write_all(&self.buf)?;
        Ok(())
    }

    /// Flushes the rows written and returns the sink.
    pub fn finish(mut self) -> Result<W> {
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Writes PGM or PPM; `None` for signed, deeper than 16-bit or mismatched channels.
pub fn write(image: &Image) -> Option<Vec<u8>> {
    let height = image.components.first()?.height;
    let mut w = Writer::new(Vec::new(), image, height).ok()??;
    w.rows(image).ok()?;
    Some(w.out)
}

/// Writes a P4 bitmap of one unsigned 1-bit channel, 0 for black; `None` for anything else.
pub fn write_pbm(image: &Image) -> Option<Vec<u8>> {
    let [c] = &image.components[..] else {
        return None;
    };
    if c.precision != 1 || c.signed {
        return None;
    }
    let w = c.width as usize;
    let mut out = format!("P4\n{} {}\n", c.width, c.height).into_bytes();
    for line in c.data.chunks_exact(w.max(1)) {
        out.extend(line.chunks(8).map(|b| {
            b.iter()
                .enumerate()
                .fold(0u8, |a, (k, &v)| a | (((v == 0) as u8) << (7 - k)))
        }));
    }
    Some(out)
}

/// Reads a PAM file: grey, RGB and either with alpha, up to 16 bits.
pub fn read_pam(data: &[u8]) -> Result<Raster> {
    let bad = |d: &str| Error::invalid("PAM", d.to_string());
    let end = data
        .windows(7)
        .position(|w| w == b"ENDHDR\n")
        .ok_or_else(|| bad("no ENDHDR"))?;
    let head = String::from_utf8_lossy(&data[..end]);
    let mut lines = head.lines().map(str::trim).filter(|l| !l.starts_with('#'));
    if lines.next() != Some("P7") {
        return Err(bad("no P7 signature"));
    }
    let (mut w, mut h, mut depth, mut max, mut tuple) = (0, 0, 0, 0, "");
    for line in lines {
        let (key, value) = line.split_once(' ').unwrap_or((line, ""));
        let value = value.trim();
        match key {
            "WIDTH" => w = number(value, "PAM")?,
            "HEIGHT" => h = number(value, "PAM")?,
            "DEPTH" => depth = number(value, "PAM")?,
            "MAXVAL" => max = number(value, "PAM")?,
            "TUPLTYPE" => tuple = value,
            "" => {}
            k => return Err(Error::invalid("PAM", format!("unknown header field {k}"))),
        }
    }
    if !(1..=65535).contains(&max) || !(1..=4).contains(&depth) {
        return Err(bad("bad depth or maximum value"));
    }
    let n = depth as usize;
    let bytes = if max > 255 { 2 } else { 1 };
    let body = &data[end + 7..];
    let size = w as u64 * h as u64 * n as u64 * bytes as u64;
    budget(size, body, 1, "PAM samples")?;
    let precision = (32 - max.leading_zeros()) as u8;
    let components = (0..n)
        .map(|c| Component {
            width: w,
            height: h,
            precision,
            signed: false,
            data: body[..size as usize]
                .chunks_exact(n * bytes)
                .map(|p| match bytes {
                    2 => u16::from_be_bytes([p[2 * c], p[2 * c + 1]]) as i32,
                    _ => p[c] as i32,
                })
                .collect(),
        })
        .collect();
    let colours = if n >= 3 { 3 } else { 1 };
    let alpha = n == colours + 1 && (tuple.is_empty() || tuple.ends_with("_ALPHA"));
    Ok(Raster::new(
        Image { components },
        colours,
        alpha,
        Samples::Int,
    ))
}

/// Writes a PAM file of up to four unsigned channels of up to 16 bits.
pub fn write_pam(r: &Raster) -> Result<Vec<u8>> {
    let first = r.uniform("PAM output")?;
    let n = r.image.components.len();
    if first.signed || first.precision > 16 || r.samples != Samples::Int || n > 4 {
        return Err(Error::Unsupported {
            what: "PAM output",
            detail: "needs up to four unsigned channels of up to 16 bits".into(),
        });
    }
    let tuple = match (r.colours >= 3, r.alpha) {
        (false, false) => "GRAYSCALE",
        (false, true) => "GRAYSCALE_ALPHA",
        (true, false) => "RGB",
        (true, true) => "RGB_ALPHA",
    };
    let max = (1u32 << first.precision) - 1;
    let mut out = format!(
        "P7\nWIDTH {}\nHEIGHT {}\nDEPTH {n}\nMAXVAL {max}\nTUPLTYPE {tuple}\nENDHDR\n",
        first.width, first.height
    )
    .into_bytes();
    let c = &r.image.components;
    for i in 0..first.data.len() {
        for comp in c {
            if max > 255 {
                out.extend_from_slice(&(comp.data[i] as u16).to_be_bytes());
            } else {
                out.push(comp.data[i] as u8);
            }
        }
    }
    Ok(out)
}
