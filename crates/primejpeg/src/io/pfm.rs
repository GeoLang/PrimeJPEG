//! PFM (portable float map) reader and writer.

use super::{Raster, Samples, budget};
use crate::decode::{Component, Image};
use crate::error::{Error, Result};

fn bad(detail: impl Into<String>) -> Error {
    Error::invalid("PFM", detail)
}

/// Reads a grey (`Pf`) or RGB (`PF`) float map of either byte order.
pub fn read(data: &[u8]) -> Result<Raster> {
    let mut fields = Vec::new();
    let mut at = 0;
    while fields.len() < 4 {
        while data.get(at).is_some_and(u8::is_ascii_whitespace) {
            at += 1;
        }
        let start = at;
        while data.get(at).is_some_and(|b| !b.is_ascii_whitespace()) {
            at += 1;
        }
        if start == at {
            return Err(bad("header is truncated"));
        }
        fields.push(String::from_utf8_lossy(&data[start..at]).into_owned());
    }
    let n = match fields[0].as_str() {
        "Pf" => 1,
        "PF" => 3,
        m => return Err(bad(format!("unsupported type {m}"))),
    };
    let num = |s: &str| {
        s.parse::<u32>()
            .map_err(|_| bad(format!("bad number '{s}'")))
    };
    let (width, height) = (num(&fields[1])?, num(&fields[2])?);
    let scale: f32 = fields[3]
        .parse()
        .map_err(|_| bad(format!("bad scale '{}'", fields[3])))?;
    if scale == 0.0 || !scale.is_finite() {
        return Err(bad("bad scale"));
    }
    let body = data.get(at + 1..).unwrap_or_default();
    let (w, h) = (width as usize, height as usize);
    budget(w as u64 * h as u64 * n as u64 * 4, body, 1, "PFM samples")?;
    let mut planes = vec![Vec::with_capacity(w * h); n];
    for y in (0..h).rev() {
        let row = &body[y * w * n * 4..(y + 1) * w * n * 4];
        for (i, &b) in row.as_chunks::<4>().0.iter().enumerate() {
            let v = if scale < 0.0 {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            };
            planes[i % n].push(v as i32);
        }
    }
    let components = planes
        .into_iter()
        .map(|data| Component {
            width,
            height,
            precision: 32,
            signed: false,
            data,
        })
        .collect();
    Ok(Raster::new(Image { components }, n, false, Samples::Float))
}

/// Writes a little-endian float map; integer samples are normalized to 0..1.
pub fn write(r: &Raster) -> Result<Vec<u8>> {
    let first = r.uniform("PFM output")?;
    let n = r.image.components.len();
    if n != 1 && n != 3 {
        return Err(Error::Unsupported {
            what: "PFM output",
            detail: "needs one or three channels".into(),
        });
    }
    let (w, h) = (first.width as usize, first.height as usize);
    let planes: Vec<Vec<f32>> = (0..n).map(|c| r.floats(c)).collect();
    let mut out = format!("{}\n{w} {h}\n-1.0\n", if n == 1 { "Pf" } else { "PF" }).into_bytes();
    out.reserve(w * h * n * 4);
    for y in (0..h).rev() {
        for x in 0..w {
            for p in &planes {
                out.extend_from_slice(&p[y * w + x].to_le_bytes());
            }
        }
    }
    Ok(out)
}
