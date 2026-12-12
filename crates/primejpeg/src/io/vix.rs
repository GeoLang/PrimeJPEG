//! VIX raw video: a short text header of tagged fields, `>VIDEO<` (frame rate and count),
//! `>COLOUR<` (`RGB` or `YCbCr`) and `>IMAGE<` (sample type, size and each component's
//! sub-sampling), then the frames, component after component, without padding.

use super::{Raster, Samples};
use crate::decode::{Component, Image, MAX_SAMPLES};
use crate::error::{Error, Result};

fn bad(detail: impl Into<String>) -> Error {
    Error::invalid("VIX", detail)
}

/// What a VIX header says.
#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    /// Frames a second.
    pub fps: f64,
    /// Frames in the file; 0 where not known.
    pub frames: usize,
    /// YCbCr rather than RGB.
    pub ycc: bool,
    /// Samples are signed.
    pub signed: bool,
    /// Bytes a sample: 1, 2 or 4.
    pub bytes: usize,
    /// Bits of each sample used, drawn from its most significant ones unless `lsb`.
    pub bits: u8,
    /// The used bits are the least significant ones of each sample.
    pub lsb: bool,
    /// Multi-byte samples are big-endian.
    pub big_endian: bool,
    /// Frame width.
    pub width: u32,
    /// Frame height.
    pub height: u32,
    /// Each component's sub-sampling across and down.
    pub sampling: Vec<(u32, u32)>,
    /// Where the first frame begins.
    pub start: usize,
}

impl Header {
    /// Each component's width and height.
    fn planes(&self) -> Vec<(u32, u32)> {
        let s = |v: u32, d: u32| v.div_ceil(d);
        let size = |&(dx, dy): &(u32, u32)| (s(self.width, dx), s(self.height, dy));
        self.sampling.iter().map(size).collect()
    }

    /// Bytes a frame takes.
    pub fn frame_bytes(&self) -> usize {
        let n: usize = self
            .planes()
            .iter()
            .map(|&(w, h)| w as usize * h as usize)
            .sum();
        n * self.bytes
    }
}

/// Whether `data` begins as a VIX file does.
pub fn is_vix(data: &[u8]) -> bool {
    data.starts_with(b"vix\n")
}

/// Parses the header of a VIX file.
pub fn header(data: &[u8]) -> Result<Header> {
    if !is_vix(data) {
        return Err(bad("no vix header"));
    }
    // The header ends with the line that holds the last component's sub-sampling.
    let text = &data[..data.len().min(1 << 16)];
    let mut at = 4;
    let mut h = Header {
        fps: 0.0,
        frames: 0,
        ycc: false,
        signed: false,
        bytes: 1,
        bits: 8,
        lsb: false,
        big_endian: false,
        width: 0,
        height: 0,
        sampling: Vec::new(),
        start: 0,
    };
    let mut colour = None;
    let words = |at: &mut usize, n: usize| -> Result<Vec<String>> {
        let mut out = Vec::new();
        while out.len() < n {
            while text.get(*at).is_some_and(u8::is_ascii_whitespace) {
                *at += 1;
            }
            let from = *at;
            while text.get(*at).is_some_and(|c| !c.is_ascii_whitespace()) {
                *at += 1;
            }
            if from == *at {
                return Err(bad("header cut short"));
            }
            out.push(String::from_utf8_lossy(&text[from..*at]).into_owned());
        }
        Ok(out)
    };
    loop {
        let w = words(&mut at, 1)?;
        match w[0].as_str() {
            ">VIDEO<" => {
                let v = words(&mut at, 2)?;
                h.fps = v[0].parse().map_err(|_| bad("frame rate"))?;
                h.frames = v[1].parse().map_err(|_| bad("frame count"))?;
            }
            ">COLOUR<" => colour = Some(words(&mut at, 1)?[0].eq_ignore_ascii_case("ycbcr")),
            ">IMAGE<" => {
                let v = words(&mut at, 7)?;
                h.signed = match v[0].as_str() {
                    "signed" => true,
                    "unsigned" => false,
                    _ => return Err(bad("sample sign")),
                };
                h.bytes = match v[1].as_str() {
                    "char" => 1,
                    "word" => 2,
                    "dword" => 4,
                    _ => return Err(bad("sample size")),
                };
                h.lsb = v[2].starts_with('L');
                h.bits = v[2]
                    .trim_start_matches('L')
                    .parse()
                    .map_err(|_| bad("bit depth"))?;
                h.big_endian = match v[3].as_str() {
                    "big-endian" => true,
                    "little-endian" => false,
                    _ => return Err(bad("byte order")),
                };
                h.width = v[4].parse().map_err(|_| bad("width"))?;
                h.height = v[5].parse().map_err(|_| bad("height"))?;
                let n: usize = v[6].parse().map_err(|_| bad("components"))?;
                if n == 0 || n > 16384 || h.bits == 0 || h.bits as usize > 8 * h.bytes {
                    return Err(bad("sample layout"));
                }
                for _ in 0..n {
                    let s = words(&mut at, 2)?;
                    let d = |t: &str| t.parse::<u32>().ok().filter(|v| (1..=255).contains(v));
                    h.sampling.push((
                        d(&s[0]).ok_or_else(|| bad("sub-sampling"))?,
                        d(&s[1]).ok_or_else(|| bad("sub-sampling"))?,
                    ));
                }
                // The frames follow the line feed that ends the header.
                while text.get(at).is_some_and(|&c| c != b'\n') {
                    at += 1;
                }
                h.start = at + 1;
                break;
            }
            other => return Err(bad(format!("unknown tag {other}"))),
        }
    }
    h.ycc = colour.unwrap_or(false) && h.sampling.len() >= 3;
    if h.width == 0
        || h.height == 0
        || h.width as u64 * h.height as u64 * h.sampling.len() as u64 > MAX_SAMPLES
    {
        return Err(bad("frame size"));
    }
    Ok(h)
}

/// Frame `index` of a VIX file whose header is `h`.
pub fn read_frame(data: &[u8], h: &Header, index: usize) -> Result<Raster> {
    let size = h.frame_bytes();
    let at = index.checked_mul(size).and_then(|v| v.checked_add(h.start));
    let frame = at
        .and_then(|a| data.get(a..a + size))
        .ok_or(Error::Truncated {
            what: "VIX frame",
            offset: data.len(),
        })?;
    let mut components = Vec::new();
    let mut p = 0;
    for (w, ht) in h.planes() {
        let n = w as usize * ht as usize;
        let shift = if h.lsb {
            0
        } else {
            8 * h.bytes as u32 - h.bits as u32
        };
        let data = frame[p..p + n * h.bytes]
            .chunks_exact(h.bytes)
            .map(|b| {
                let mut v: u32 = 0;
                for k in 0..h.bytes {
                    let byte = if h.big_endian {
                        b[k]
                    } else {
                        b[h.bytes - 1 - k]
                    };
                    v = v << 8 | byte as u32;
                }
                let v = v >> shift & (u32::MAX >> (32 - h.bits as u32));
                if h.signed && v >> (h.bits - 1) & 1 == 1 {
                    (v as i64 - (1i64 << h.bits)) as i32
                } else {
                    v as i32
                }
            })
            .collect();
        p += n * h.bytes;
        components.push(Component {
            width: w,
            height: ht,
            precision: h.bits,
            signed: h.signed,
            data,
        });
    }
    let colours = if components.len() >= 3 { 3 } else { 1 };
    let mut r = Raster::new(Image { components }, colours, false, Samples::Int);
    r.subsampling = h
        .sampling
        .iter()
        .map(|&(x, y)| (x as u8, y as u8))
        .collect();
    Ok(r)
}

/// The header of a VIX file of `frames` frames like `first`; little-endian, bits drawn from the
/// most significant ones as other VIX writers place them.
pub fn write_header(first: &Image, fps: f64, frames: usize, ycc: bool) -> Result<Vec<u8>> {
    let c = first
        .components
        .first()
        .ok_or_else(|| bad("no components"))?;
    let bits = first
        .components
        .iter()
        .map(|c| c.precision)
        .max()
        .unwrap_or(8);
    let signed = c.signed;
    if bits > 32 || first.components.iter().any(|x| x.signed != signed) {
        return Err(bad("components of unlike signs or over 32 bits"));
    }
    let size = match bits {
        0..=8 => "char",
        9..=16 => "word",
        _ => "dword",
    };
    let mut out = format!(">VIDEO<\n{fps:.6} {frames}\n");
    if first.components.len() >= 3 {
        out += &format!(">COLOUR<\n{}\n", if ycc { "YCbCr" } else { "RGB" });
    }
    let sign = if signed { "signed" } else { "unsigned" };
    out += &format!(
        ">IMAGE<\n{sign} {size} {bits} little-endian\n{} {} {}\n",
        c.width,
        c.height,
        first.components.len()
    );
    for x in &first.components {
        out += &format!(
            "{} {}\n",
            c.width.div_ceil(x.width.max(1)),
            c.height.div_ceil(x.height.max(1))
        );
    }
    Ok([b"vix\n".as_slice(), out.as_bytes()].concat())
}

/// A frame's samples as a VIX file written by `write_header` holds them.
pub fn frame_bytes(image: &Image) -> Vec<u8> {
    let bits = image
        .components
        .iter()
        .map(|c| c.precision)
        .max()
        .unwrap_or(8);
    let bytes = match bits {
        0..=8 => 1,
        9..=16 => 2,
        _ => 4,
    };
    let shift = 8 * bytes as u32 - bits as u32;
    let mut out = Vec::new();
    for c in &image.components {
        for &v in &c.data {
            let v = (v as u32) << shift;
            out.extend_from_slice(&v.to_le_bytes()[..bytes]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_round_trip() {
        for (bits, signed) in [(8, false), (10, false), (12, true), (20, false)] {
            let plane = |w: u32, h: u32, k: i32| Component {
                width: w,
                height: h,
                precision: bits,
                signed,
                data: (0..(w * h) as i32)
                    .map(|i| {
                        let v = (i * 37 + k) % (1 << (bits - 1));
                        if signed && i % 3 == 0 { -v } else { v }
                    })
                    .collect(),
            };
            let image = Image {
                components: vec![plane(10, 6, 1), plane(5, 3, 2), plane(5, 3, 3)],
            };
            let mut file = write_header(&image, 29.97, 2, true).unwrap();
            for _ in 0..2 {
                file.extend(frame_bytes(&image));
            }
            let h = header(&file).unwrap();
            assert_eq!((h.width, h.height, h.ycc, h.frames), (10, 6, true, 2));
            assert_eq!(h.sampling, [(1, 1), (2, 2), (2, 2)]);
            for i in 0..2 {
                assert_eq!(
                    read_frame(&file, &h, i).unwrap().image,
                    image,
                    "{bits} bits"
                );
            }
            assert!(read_frame(&file, &h, 2).is_err());
        }
        assert!(header(b"vix\n>IMAGE<\nunsigned char 9 little-endian\n4 4 1\n1 1\n").is_err());
        assert!(header(b"not a vix").is_err());
    }
}
