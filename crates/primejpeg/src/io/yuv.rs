//! Raw planar YUV and grey frames.

use super::{Raster, Samples};
use crate::decode::{Component, Image, MAX_SAMPLES};
use crate::error::{Error, Result};

/// Raw frame layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Luma width.
    pub width: u32,
    /// Luma height.
    pub height: u32,
    /// Chroma sub-sampling; `None` for grey.
    pub sub: Option<(u8, u8)>,
    /// Bits per sample, 8 to 16; more than 8 is stored little-endian in two bytes.
    pub bits: u8,
    /// Frame number to read.
    pub frame: usize,
}

impl Layout {
    /// Parses a `WxH` size and a pixel format such as `yuv420p10le`.
    pub fn parse(size: &str, pix: &str, frame: usize) -> Result<Layout> {
        let bad = || Error::invalid("raw layout", format!("'{size}' '{pix}'"));
        let (w, h) = size.split_once('x').ok_or_else(bad)?;
        let (width, height) = (w.parse().map_err(|_| bad())?, h.parse().map_err(|_| bad())?);
        let p = pix.trim_end_matches("le");
        let cut = if p.starts_with("gray") { 4 } else { 7 };
        let (base, bits) = p.split_at_checked(cut.min(p.len())).ok_or_else(bad)?;
        let sub = match base {
            "yuv420p" => Some((2, 2)),
            "yuv422p" => Some((2, 1)),
            "yuv444p" => Some((1, 1)),
            "gray" => None,
            _ => return Err(bad()),
        };
        let bits = if bits.is_empty() {
            8
        } else {
            bits.parse().map_err(|_| bad())?
        };
        if !(8..=16).contains(&bits) || width == 0 || height == 0 {
            return Err(bad());
        }
        Ok(Layout {
            width,
            height,
            sub,
            bits,
            frame,
        })
    }

    /// The layout and frame rate a YUV file's name gives, in the order `<width> <height> [fps]
    /// [precision] <format>`, as in `video_1920x1080p_60_10b_420.yuv`: tokens between `x`,
    /// `_`, `-`, `+`, `*`, `.` or spaces; a `p` may follow the height, `b` follows the
    /// precision, and the format is `444`, `422`, `420` or `Y`. Deeper samples are two bytes,
    /// little-endian, as `parse` has them.
    pub fn from_name(name: &str) -> Option<(Layout, Option<u32>)> {
        let stem = name.rsplit(['/', '\\']).next()?;
        let stem = stem.rsplit_once('.').map_or(stem, |s| s.0);
        let tokens: Vec<&str> = stem
            .split(['x', 'X', '_', '-', '+', '*', '.', ' '])
            .filter(|t| !t.is_empty())
            .collect();
        let number = |t: &str| t.parse::<u32>().ok().filter(|&v| v > 0);
        for i in 0..tokens.len().saturating_sub(2) {
            let Some(width) = number(tokens[i]) else {
                continue;
            };
            let h = tokens[i + 1].trim_end_matches(['p', 'P']);
            let Some(height) = number(h) else {
                continue;
            };
            let (mut fps, mut bits) = (None, 8);
            for t in &tokens[i + 2..] {
                let sub = match *t {
                    "444" => Some(Some((1, 1))),
                    "422" => Some(Some((2, 1))),
                    "420" => Some(Some((2, 2))),
                    "Y" | "y" => Some(None),
                    _ => None,
                };
                if let Some(sub) = sub {
                    let l = Layout {
                        width,
                        height,
                        sub,
                        bits,
                        frame: 0,
                    };
                    return (8..=16).contains(&bits).then_some((l, fps));
                }
                match t.strip_suffix(['b', 'B']).and_then(number) {
                    Some(b) => bits = b as u8,
                    None if fps.is_none() && bits == 8 => fps = Some(number(t)?),
                    None => return None,
                }
            }
        }
        None
    }

    fn planes(&self) -> Vec<(u32, u32)> {
        let (w, h) = (self.width, self.height);
        match self.sub {
            None => vec![(w, h)],
            Some((dx, dy)) => {
                let c = (w.div_ceil(dx as u32), h.div_ceil(dy as u32));
                vec![(w, h), c, c]
            }
        }
    }

    /// Pixel format name, such as `yuv422p` or `gray16le`.
    pub fn name(&self) -> String {
        let base = match self.sub {
            None => "gray",
            Some((2, 2)) => "yuv420p",
            Some((2, 1)) => "yuv422p",
            _ => "yuv444p",
        };
        if self.bits == 8 {
            base.to_string()
        } else {
            format!("{base}{}le", self.bits)
        }
    }
}

/// Reads one frame of planar YUV or grey.
pub fn read(data: &[u8], l: Layout) -> Result<Raster> {
    let bytes = if l.bits > 8 { 2 } else { 1 };
    let planes = l.planes();
    let frame: usize = planes
        .iter()
        .map(|&(w, h)| w as usize * h as usize * bytes)
        .sum();
    if (l.width as u64 * l.height as u64 * 3) > MAX_SAMPLES {
        return Err(Error::invalid("raw input", "image is too large"));
    }
    let mut at = frame
        .checked_mul(l.frame)
        .ok_or_else(|| Error::invalid("raw input", "bad frame"))?;
    if data.len() < at + frame {
        return Err(Error::Truncated {
            what: "raw frame",
            offset: data.len(),
        });
    }
    let mut components = Vec::new();
    for &(w, h) in &planes {
        let n = w as usize * h as usize;
        let s = &data[at..at + n * bytes];
        at += n * bytes;
        components.push(Component {
            width: w,
            height: h,
            precision: l.bits,
            signed: false,
            data: if bytes == 2 {
                s.chunks(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]) as i32)
                    .collect()
            } else {
                s.iter().map(|&v| v as i32).collect()
            },
        });
    }
    let colours = components.len();
    let mut r = Raster::new(Image { components }, colours, false, Samples::Int);
    if let Some(s) = l.sub {
        r.subsampling = vec![(1, 1), s, s];
    }
    Ok(r)
}

/// Streams one grey or three Y, Cb, Cr planes stripe by stripe. Channels after the third,
/// a mask or an opacity that the format has no place for, are left out.
#[derive(Debug)]
pub struct Writer<W> {
    out: W,
    layout: Layout,
    at: Vec<u64>,
    buf: Vec<u8>,
}

impl<W: std::io::Write + std::io::Seek> Writer<W> {
    /// Plans planes of `heights` rows for channels like those of `first`.
    pub fn new(out: W, first: &Image, heights: &[u32]) -> Result<Self> {
        let c = &first.components[..first.components.len().min(3)];
        let heights = &heights[..heights.len().min(c.len())];
        let bad = || Error::Unsupported {
            what: "raw output",
            detail: "needs one grey plane or three Y, Cb, Cr planes".into(),
        };
        let (Some(c0), Some(&h0)) = (c.first(), heights.first()) else {
            return Err(bad());
        };
        let sub = match (c.len(), heights) {
            (1, _) => None,
            (3, [_, h1, _]) => {
                let s = (
                    c0.width.div_ceil(c[1].width.max(1)) as u8,
                    h0.div_ceil((*h1).max(1)) as u8,
                );
                if !matches!(s, (1, 1) | (2, 1) | (2, 2)) {
                    return Err(bad());
                }
                Some(s)
            }
            _ => return Err(bad()),
        };
        let bits = c.iter().map(|c| c.precision).max().unwrap_or(8).max(8);
        let layout = Layout {
            width: c0.width,
            height: h0,
            sub,
            bits,
            frame: 0,
        };
        let planes = layout.planes();
        if c.iter()
            .zip(heights)
            .zip(&planes)
            .any(|((c, &h), &p)| (c.width, h) != p || c.signed)
            || bits > 16
        {
            return Err(bad());
        }
        let bytes = if bits > 8 { 2 } else { 1 };
        let mut at = Vec::new();
        let mut next = 0u64;
        for &(w, h) in &planes {
            at.push(next);
            next += w as u64 * h as u64 * bytes;
        }
        Ok(Writer {
            out,
            layout,
            at,
            buf: Vec::new(),
        })
    }

    /// Writes the rows of `stripe` into their planes.
    pub fn rows(&mut self, stripe: &Image) -> Result<()> {
        let deep = self.layout.bits > 8;
        for (comp, at) in stripe.components.iter().zip(&mut self.at) {
            self.buf.clear();
            for &v in &comp.data {
                if deep {
                    self.buf.extend_from_slice(&(v as u16).to_le_bytes());
                } else {
                    self.buf.push(v as u8);
                }
            }
            self.out.seek(std::io::SeekFrom::Start(*at))?;
            self.out.write_all(&self.buf)?;
            *at += self.buf.len() as u64;
        }
        Ok(())
    }

    /// The planes' layout.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Flushes the planes written and returns the sink.
    pub fn finish(mut self) -> Result<W> {
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Writes one grey or three Y, Cb, Cr planes and returns their layout.
pub fn write(r: &Raster) -> Result<(Vec<u8>, Layout)> {
    r.reserve()?;
    let heights: Vec<u32> = r.image.components.iter().map(|c| c.height).collect();
    let mut w = Writer::new(std::io::Cursor::new(Vec::new()), &r.image, &heights)?;
    w.rows(&r.image)?;
    Ok((w.out.into_inner(), w.layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_come_from_names() {
        let l = |n: &str| Layout::from_name(n).map(|(l, f)| (l.width, l.height, l.sub, l.bits, f));
        assert_eq!(
            l("video_1920x1080p_60_10b_420_0001.yuv"),
            Some((1920, 1080, Some((2, 2)), 10, Some(60)))
        );
        assert_eq!(
            l("1920x540x30x420.yuv"),
            Some((1920, 540, Some((2, 2)), 8, Some(30)))
        );
        assert_eq!(
            l("/a/b/clip_640x480_Y.yuv"),
            Some((640, 480, None, 8, None))
        );
        assert_eq!(
            l("cam-3840x2160-422.yuv"),
            Some((3840, 2160, Some((2, 1)), 8, None))
        );
        assert_eq!(l("frames.yuv"), None);
        assert_eq!(l("a_640x480_30_8_7_420.yuv"), None);
    }
}
