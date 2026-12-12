//! BMP reader and writer.

use super::{Palette, Raster, Samples, budget};
use crate::decode::{Component, Image};
use crate::error::{Error, Result};
use crate::jp2::Resolution;

fn bad(detail: impl Into<String>) -> Error {
    Error::invalid("BMP", detail)
}

fn unsupported(detail: impl Into<String>) -> Error {
    Error::Unsupported {
        what: "BMP",
        detail: detail.into(),
    }
}

fn le(data: &[u8], at: usize, n: usize) -> Result<u32> {
    data.get(at..at + n)
        .map(|s| s.iter().rev().fold(0, |v, &b| (v << 8) | b as u32))
        .ok_or(Error::Truncated {
            what: "BMP header",
            offset: at,
        })
}

/// Undoes RLE8, or RLE4 where `four`, into a `w` by `h` plane of palette indices; what the codes
/// skip stays zero.
fn unrle(src: &[u8], w: usize, h: usize, four: bool) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    let mut put = |x: usize, y: usize, v: u8| {
        if x < w && y < h {
            out[y * w + x] = v;
        }
    };
    let nibble = |b: u8, k: usize| {
        if !four {
            b
        } else if k.is_multiple_of(2) {
            b >> 4
        } else {
            b & 15
        }
    };
    let (mut x, mut y, mut i) = (0usize, 0usize, 0usize);
    while i + 1 < src.len() && y < h {
        let (n, v) = (src[i] as usize, src[i + 1]);
        i += 2;
        if n > 0 {
            for k in 0..n {
                put(x + k, y, nibble(v, k));
            }
            x += n;
            continue;
        }
        match v {
            0 => (x, y) = (0, y + 1),
            1 => break,
            2 => {
                let Some(d) = src.get(i..i + 2) else { break };
                (x, y) = (x + d[0] as usize, y + d[1] as usize);
                i += 2;
            }
            n => {
                let n = n as usize;
                let bytes = if four { n.div_ceil(2) } else { n };
                let Some(run) = src.get(i..i + bytes) else {
                    break;
                };
                for k in 0..n {
                    put(x + k, y, nibble(run[if four { k / 2 } else { k }], k));
                }
                x += n;
                i += bytes.div_ceil(2) * 2;
            }
        }
    }
    out
}

fn plane(width: usize, height: usize, precision: u8, data: Vec<i32>) -> Component {
    Component {
        width: width as u32,
        height: height as u32,
        precision,
        signed: false,
        data,
    }
}

/// Reads a BMP file: 1, 4 and 8-bit palettes (with RLE), 16, 24 and 32-bit.
pub fn read(data: &[u8]) -> Result<Raster> {
    if data.get(..2) != Some(b"BM") {
        return Err(bad("no BMP signature"));
    }
    let offset = le(data, 10, 4)? as usize;
    let hsize = le(data, 14, 4)? as usize;
    let core = hsize == 12;
    let (width, height, bits, compression) = if core {
        (
            le(data, 18, 2)? as i32,
            le(data, 20, 2)? as i16 as i32,
            le(data, 24, 2)?,
            0,
        )
    } else {
        let w = le(data, 18, 4)? as i32;
        (
            w,
            le(data, 22, 4)? as i32,
            le(data, 28, 2)?,
            le(data, 30, 4)?,
        )
    };
    let (w, h) = (
        width.unsigned_abs() as usize,
        height.unsigned_abs() as usize,
    );
    if width <= 0 || h == 0 {
        return Err(bad("bad size"));
    }
    let rle = match (compression, bits) {
        (0, 1 | 4 | 8 | 16 | 24 | 32) | (3 | 6, 16 | 32) => None,
        (1, 8) => Some(false),
        (2, 4) => Some(true),
        (c, b) => return Err(unsupported(format!("compression {c} at {b} bits"))),
    };
    if rle.is_some() && height < 0 {
        return Err(bad("top-down RLE"));
    }
    let body = data.get(offset..).unwrap_or_default();
    let stride = (w * bits as usize).div_ceil(32) * 4;
    let ratio = match (rle, bits) {
        (Some(_), _) => 256,
        (None, 1) => 8,
        (None, 4) => 2,
        _ => 1,
    };
    budget(w as u64 * h as u64, body, ratio, "BMP image data")?;
    let packed = match rle {
        Some(four) => unrle(body, w, h, four),
        None => body
            .get(..stride * h)
            .ok_or(Error::Truncated {
                what: "BMP image data",
                offset: data.len(),
            })?
            .to_vec(),
    };
    let rows: Vec<usize> = (0..h)
        .map(|y| if height < 0 { y } else { h - 1 - y })
        .collect();
    let row = |y: usize| -> &[u8] {
        let r = rows[y];
        match rle {
            Some(_) => &packed[r * w..(r + 1) * w],
            None => &packed[r * stride..(r + 1) * stride],
        }
    };
    let mut r = if bits <= 8 {
        let entry = if core { 3 } else { 4 };
        let masks = match compression {
            3 if hsize == 40 => 12,
            6 if hsize == 40 => 16,
            _ => 0,
        };
        let count = match le(data, 46, 4) {
            Ok(n) if !core && n > 0 => n as usize,
            _ => 1 << bits,
        };
        let table = data
            .get(14 + hsize + masks..)
            .and_then(|t| t.get(..count.min(256) * entry))
            .ok_or(Error::Truncated {
                what: "BMP palette",
                offset: 14 + hsize,
            })?;
        let colours: Vec<[u8; 3]> = table
            .chunks_exact(entry)
            .map(|e| [e[2], e[1], e[0]])
            .collect();
        let index = |y: usize, x: usize| -> usize {
            let r = row(y);
            match (rle, bits) {
                (Some(_), _) | (None, 8) => r[x] as usize,
                (None, 4) => (r[x / 2] >> (4 - 4 * (x % 2))) as usize & 15,
                _ => (r[x / 8] >> (7 - x % 8)) as usize & 1,
            }
        };
        let mut indices = Vec::with_capacity(w * h);
        for y in 0..h {
            indices.extend((0..w).map(|x| index(y, x)));
        }
        if indices.iter().any(|&i| i >= colours.len()) {
            return Err(bad("palette index out of range"));
        }
        let grey = colours.iter().all(|c| c[0] == c[1] && c[1] == c[2]);
        let n = if grey { 1 } else { 3 };
        let components = (0..n)
            .map(|k| {
                plane(
                    w,
                    h,
                    8,
                    indices.iter().map(|&i| colours[i][k] as i32).collect(),
                )
            })
            .collect();
        let identity = grey && colours.iter().enumerate().all(|(i, c)| c[0] as usize == i);
        let mut r = Raster::new(Image { components }, n, false, Samples::Int);
        if !identity {
            let columns = (0..n)
                .map(|k| colours.iter().map(|c| c[k] as i32).collect())
                .collect();
            let indices = indices.into_iter().map(|i| i as i32).collect();
            r.meta.palette = Palette::new(plane(w, h, bits as u8, indices), columns, 8);
        }
        r
    } else if bits == 24 {
        let components = (0..3)
            .map(|k| {
                let mut v = Vec::with_capacity(w * h);
                for y in 0..h {
                    v.extend(
                        row(y)[..w * 3]
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|p| p[2 - k] as i32),
                    );
                }
                plane(w, h, 8, v)
            })
            .collect();
        Raster::new(Image { components }, 3, false, Samples::Int)
    } else {
        let masks = match (compression, bits) {
            (3 | 6, _) => [
                le(data, 54, 4)?,
                le(data, 58, 4)?,
                le(data, 62, 4)?,
                if compression == 6 || hsize >= 56 {
                    le(data, 66, 4)?
                } else {
                    0
                },
            ],
            (_, 16) => [0x7C00, 0x3E0, 0x1F, 0],
            _ => [0xFF_0000, 0xFF00, 0xFF, 0],
        };
        let used: Vec<u32> = masks.into_iter().filter(|&m| m != 0).collect();
        if used.len() < 3 || masks[..3].contains(&0) || used.iter().any(|m| m.count_ones() > 16) {
            return Err(bad("bad channel masks"));
        }
        let size = bits as usize / 8;
        let components = used
            .iter()
            .map(|&m| {
                let mut v = Vec::with_capacity(w * h);
                for y in 0..h {
                    v.extend(row(y)[..w * size].chunks_exact(size).map(|p| {
                        let px = p.iter().rev().fold(0u32, |v, &b| (v << 8) | b as u32);
                        ((px & m) >> m.trailing_zeros()) as i32
                    }));
                }
                plane(w, h, m.count_ones() as u8, v)
            })
            .collect();
        Raster::new(Image { components }, 3, used.len() == 4, Samples::Int)
    };
    if !core {
        let (x, y) = (le(data, 38, 4)? as i32, le(data, 42, 4)? as i32);
        if x > 0 && y > 0 {
            r.meta.resolution = Some(Resolution::from_per_metre(x as f64, y as f64));
        }
    }
    Ok(r)
}

/// Writes grey as 8-bit palette, RGB as 24-bit and RGBA as 32-bit BMP, scaling samples to 8 bits.
pub fn write(r: &Raster) -> Result<Vec<u8>> {
    let first = r.uniform("BMP output")?;
    let n = r.image.components.len();
    let alpha = match (n, r.alpha) {
        (1, _) | (3, false) => false,
        (4, true) => true,
        _ => return Err(unsupported("only grey, RGB and RGBA can be written")),
    };
    if r.samples != Samples::Int || first.signed {
        return Err(unsupported("only unsigned integer samples can be written"));
    }
    let (w, h) = (first.width as usize, first.height as usize);
    let p = first.precision;
    let eight = |v: i32| ((v as u32) >> p.saturating_sub(8) << 8u8.saturating_sub(p)) as u8;
    let size = if n == 1 { 1 } else { n };
    let stride = (w * size).div_ceil(4) * 4;
    let hsize: u32 = if alpha { 108 } else { 40 };
    let palette = if n == 1 { 1024 } else { 0 };
    let offset = 14 + hsize + palette;
    let mut out = Vec::with_capacity(offset as usize + stride * h);
    out.extend_from_slice(b"BM");
    for v in [offset + (stride * h) as u32, 0, offset, hsize] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(w as u32).to_le_bytes());
    out.extend_from_slice(&(h as u32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(size as u16 * 8).to_le_bytes());
    let (x, y) = r.meta.resolution.map_or((0.0, 0.0), |r| r.per_metre());
    let compression = if alpha { 3u32 } else { 0 };
    for v in [
        compression,
        (stride * h) as u32,
        x.round() as u32,
        y.round() as u32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&[0; 8]);
    if alpha {
        for m in [0xFF_0000u32, 0xFF00, 0xFF, 0xFF00_0000] {
            out.extend_from_slice(&m.to_le_bytes());
        }
        out.extend_from_slice(b"BGRs");
        out.extend_from_slice(&[0; 48]);
    }
    if n == 1 {
        out.extend((0..=255u8).flat_map(|v| [v, v, v, 0]));
    }
    let c = &r.image.components;
    let order: &[usize] = match n {
        1 => &[0],
        3 => &[2, 1, 0],
        _ => &[2, 1, 0, 3],
    };
    for y in (0..h).rev() {
        let start = out.len();
        for x in 0..w {
            out.extend(order.iter().map(|&k| eight(c[k].data[y * w + x])));
        }
        out.resize(start + stride, 0);
    }
    Ok(out)
}
