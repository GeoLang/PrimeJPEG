//! Baseline and progressive JPEG reader.

use super::{Metadata, Raster, Samples};
use crate::decode::{Component, Image};
use crate::error::{Error, Result};
use crate::jp2::Resolution;
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

/// Decodes a JPEG file.
pub fn read(data: &[u8]) -> Result<Raster> {
    let bad = |e: zune_jpeg::errors::DecodeErrors| Error::invalid("JPEG", format!("{e:?}"));
    let mut d = JpegDecoder::new(ZCursor::new(data));
    d.decode_headers().map_err(bad)?;
    let grey = matches!(d.input_colorspace(), Some(ColorSpace::Luma));
    let out = if grey {
        ColorSpace::Luma
    } else {
        ColorSpace::RGB
    };
    d.set_options(DecoderOptions::default().jpeg_set_out_colorspace(out));
    let pixels = d.decode().map_err(bad)?;
    let info = d
        .info()
        .ok_or_else(|| Error::invalid("JPEG", "no header"))?;
    let (width, height) = (info.width as u32, info.height as u32);
    let n = if grey { 1 } else { 3 };
    let components = (0..n)
        .map(|c| Component {
            width,
            height,
            precision: 8,
            signed: false,
            data: pixels
                .iter()
                .skip(c)
                .step_by(n)
                .map(|&v| v as i32)
                .collect(),
        })
        .collect();
    let mut r = Raster::new(Image { components }, n, false, Samples::Int);
    r.meta = meta(data);
    Ok(r)
}

/// The IPTC record among the image resource blocks of an APP13 segment.
fn iptc(mut b: &[u8]) -> Option<Vec<u8>> {
    while b.len() >= 12 && b.starts_with(b"8BIM") {
        let id = u16::from_be_bytes([b[4], b[5]]);
        let name = (b[6] as usize + 2) & !1;
        let at = 6 + name;
        let len = u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize;
        let body = b.get(at + 4..at + 4 + len)?;
        if id == 0x0404 {
            return Some(body.to_vec());
        }
        b = b.get(at + 4 + ((len + 1) & !1)..)?;
    }
    None
}

/// What the file's APP segments carry: resolution, EXIF, XMP, IPTC and the ICC profile, which may
/// be split over several.
fn meta(data: &[u8]) -> Metadata {
    let mut m = Metadata::default();
    let mut icc: Vec<(u8, &[u8])> = Vec::new();
    let mut at = 2;
    while let Some(s) = data.get(at..at + 4) {
        if s[0] != 0xFF || matches!(s[1], 0xDA | 0xD9) {
            break;
        }
        let (marker, len) = (s[1], u16::from_be_bytes([s[2], s[3]]) as usize);
        let Some(body) = data.get(at + 4..at + 2 + len.max(2)) else {
            break;
        };
        match marker {
            0xE0 if body.starts_with(b"JFIF\0") && body.len() >= 12 => {
                let x = u16::from_be_bytes([body[8], body[9]]) as f64;
                let y = u16::from_be_bytes([body[10], body[11]]) as f64;
                let scale = match body[7] {
                    1 => 1.0 / 0.0254,
                    2 => 100.0,
                    _ => 0.0,
                };
                if scale > 0.0 && x > 0.0 && y > 0.0 {
                    m.resolution = Some(Resolution::from_per_metre(x * scale, y * scale));
                }
            }
            0xE1 if body.starts_with(b"Exif\0\0") => m.exif = Some(body[6..].to_vec()),
            0xE1 if body.starts_with(XMP) => m.xmp = Some(body[XMP.len()..].to_vec()),
            0xE2 if body.starts_with(b"ICC_PROFILE\0") && body.len() >= 14 => {
                icc.push((body[12], &body[14..]));
            }
            0xED if body.starts_with(b"Photoshop 3.0\0") => m.iptc = iptc(&body[14..]),
            _ => {}
        }
        at += 2 + len;
    }
    if !icc.is_empty() {
        icc.sort_by_key(|p| p.0);
        m.icc = Some(icc.into_iter().flat_map(|p| p.1).copied().collect());
    }
    m
}

const XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
