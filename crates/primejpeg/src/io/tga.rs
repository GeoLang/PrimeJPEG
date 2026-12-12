//! TGA reader and writer.

use super::{Raster, Samples, budget};
use crate::decode::{Component, Image};
use crate::error::{Error, Result};

fn bad(detail: impl Into<String>) -> Error {
    Error::invalid("TGA", detail)
}

fn unsupported(detail: impl Into<String>) -> Error {
    Error::Unsupported {
        what: "TGA",
        detail: detail.into(),
    }
}

/// Undoes the run-length packets of `n` pixels of `size` bytes each.
fn unrle(src: &[u8], size: usize, n: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(n * size);
    let mut i = 0;
    while out.len() < n * size {
        let head = *src.get(i).ok_or(Error::Truncated {
            what: "TGA image data",
            offset: i,
        })?;
        let count = (head & 0x7F) as usize + 1;
        let take = if head & 0x80 != 0 { size } else { count * size };
        let run = src.get(i + 1..i + 1 + take).ok_or(Error::Truncated {
            what: "TGA image data",
            offset: i,
        })?;
        if head & 0x80 != 0 {
            for _ in 0..count {
                out.extend_from_slice(run);
            }
        } else {
            out.extend_from_slice(run);
        }
        i += 1 + take;
    }
    out.truncate(n * size);
    Ok(out)
}

/// Reads a TGA file: colour-mapped, true-colour and grey, plain or RLE.
pub fn read(data: &[u8]) -> Result<Raster> {
    let h = data.get(..18).ok_or(Error::Truncated {
        what: "TGA header",
        offset: data.len(),
    })?;
    let u16le = |at: usize| u16::from_le_bytes([h[at], h[at + 1]]) as usize;
    let (id, kind, map_first, map_len, map_bits) = (h[0] as usize, h[2], u16le(3), u16le(5), h[7]);
    let (width, height, bits, desc) = (u16le(12), u16le(14), h[16], h[17]);
    let (rle, kind) = (kind & 8 != 0, kind & !8);
    let size = match (kind, bits) {
        (1 | 3, 8) => 1,
        (2, 15 | 16) => 2,
        (2, 24) => 3,
        (2, 32) => 4,
        (k, b) => return Err(unsupported(format!("image type {k} at {b} bits"))),
    };
    let map_size = match (h[1], map_bits) {
        (0, _) => 0,
        (1, 15 | 16) => 2,
        (1, 24) => 3,
        (1, 32) => 4,
        (_, b) => return Err(unsupported(format!("{b}-bit colour map"))),
    };
    if kind == 1 && map_size == 0 {
        return Err(bad("colour-mapped image without a map"));
    }
    let at = 18 + id + map_len * map_size;
    let map = data.get(18 + id..at).ok_or(Error::Truncated {
        what: "TGA colour map",
        offset: data.len(),
    })?;
    let body = data.get(at..).unwrap_or_default();
    let n = width * height;
    budget(
        n as u64 * size as u64,
        body,
        if rle { 128 } else { 1 },
        "TGA image data",
    )?;
    let pixels = if rle {
        unrle(body, size, n)?
    } else {
        body.get(..n * size)
            .ok_or(Error::Truncated {
                what: "TGA image data",
                offset: data.len(),
            })?
            .to_vec()
    };
    let rgba = |p: &[u8]| -> [i32; 4] {
        match p.len() {
            1 => [p[0] as i32; 4],
            2 => {
                let v = u16::from_le_bytes([p[0], p[1]]) as i32;
                [(v >> 10) & 31, (v >> 5) & 31, v & 31, v >> 15]
            }
            _ => [
                p[2] as i32,
                p[1] as i32,
                p[0] as i32,
                *p.get(3).unwrap_or(&255) as i32,
            ],
        }
    };
    let entry = |i: usize| -> Result<[i32; 4]> {
        let k = i.checked_sub(map_first).filter(|&k| k < map_len);
        k.map(|k| rgba(&map[k * map_size..(k + 1) * map_size]))
            .ok_or_else(|| bad("colour map index out of range"))
    };
    let texels: Vec<[i32; 4]> = match kind {
        1 => pixels
            .iter()
            .map(|&i| entry(i as usize))
            .collect::<Result<_>>()?,
        _ => pixels.chunks_exact(size).map(rgba).collect(),
    };
    let depth = if kind == 1 { map_size } else { size };
    let (channels, precision) = match (kind, depth) {
        (3, _) => (1, 8),
        (_, 2) => (3 + usize::from(desc & 15 != 0), 5),
        (_, 4) => (3 + usize::from(desc & 15 != 0), 8),
        _ => (3, 8),
    };
    let (right, top) = (desc & 0x10 != 0, desc & 0x20 != 0);
    let components = (0..channels)
        .map(|k| {
            let mut data = vec![0; n];
            for (i, t) in texels.iter().enumerate() {
                let (x, y) = (i % width, i / width);
                let x = if right { width - 1 - x } else { x };
                let y = if top { y } else { height - 1 - y };
                data[y * width + x] = if k == 3 && precision == 5 { t[3] } else { t[k] };
            }
            Component {
                width: width as u32,
                height: height as u32,
                precision: if k == 3 && precision == 5 {
                    1
                } else {
                    precision
                },
                signed: false,
                data,
            }
        })
        .collect();
    Ok(Raster::new(
        Image { components },
        channels.min(3),
        channels == 4,
        Samples::Int,
    ))
}

/// Run-length packets for a row of pixels of `size` bytes each.
fn pack(px: &[u8], size: usize, out: &mut Vec<u8>) {
    let n = px.len() / size;
    let mut i = 0;
    while i < n {
        let at = |k: usize| &px[k * size..(k + 1) * size];
        let mut run = 1;
        while i + run < n && run < 128 && at(i + run) == at(i) {
            run += 1;
        }
        if run > 1 {
            out.push(0x80 | (run - 1) as u8);
            out.extend_from_slice(at(i));
            i += run;
            continue;
        }
        let mut lit = 1;
        while i + lit < n && lit < 128 && (i + lit + 1 >= n || at(i + lit) != at(i + lit + 1)) {
            lit += 1;
        }
        out.push((lit - 1) as u8);
        out.extend_from_slice(&px[i * size..(i + lit) * size]);
        i += lit;
    }
}

/// Writes grey, RGB or RGBA as run-length encoded TGA, scaling samples to 8 bits.
pub fn write(r: &Raster) -> Result<Vec<u8>> {
    let first = r.uniform("TGA output")?;
    let n = r.image.components.len();
    if !matches!((n, r.alpha), (1, _) | (3, false) | (4, true)) {
        return Err(unsupported("only grey, RGB and RGBA can be written"));
    }
    if r.samples != Samples::Int || first.signed {
        return Err(unsupported("only unsigned integer samples can be written"));
    }
    if first.width > 65535 || first.height > 65535 {
        return Err(unsupported("images wider or taller than 65535"));
    }
    let p = first.precision;
    let eight = |v: i32| ((v as u32) >> p.saturating_sub(8) << 8u8.saturating_sub(p)) as u8;
    let c = &r.image.components;
    let order: &[usize] = match n {
        1 => &[0],
        3 => &[2, 1, 0],
        _ => &[2, 1, 0, 3],
    };
    let px: Vec<u8> = (0..first.data.len())
        .flat_map(|i| order.iter().map(move |&k| eight(c[k].data[i])))
        .collect();
    let mut out = vec![
        0,
        0,
        if n == 1 { 11 } else { 10 },
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    out.extend_from_slice(&(first.width as u16).to_le_bytes());
    out.extend_from_slice(&(first.height as u16).to_le_bytes());
    out.push(8 * n as u8);
    out.push(0x20 | if n == 4 { 8 } else { 0 });
    for row in px.chunks(first.width as usize * n) {
        pack(row, n, &mut out);
    }
    Ok(out)
}
