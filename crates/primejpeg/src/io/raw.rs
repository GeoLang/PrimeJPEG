//! Planar raw samples of any size, depth, sign, byte order and sub-sampling.

use super::rows::RowSource;
use super::source::Behind;
use super::{Raster, Samples, Source, budget};
use crate::decode::{Component, Image};
use crate::error::{Error, Result};

/// Raw layout, written `W,H,C,BITS,s|u[,be|le][@DXxDY,...]`; big-endian by default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// Full-resolution width.
    pub width: u32,
    /// Full-resolution height.
    pub height: u32,
    /// Bits per sample, 1 to 31, stored in whole bytes.
    pub bits: u8,
    /// Samples are two's complement.
    pub signed: bool,
    /// Multi-byte samples are little-endian.
    pub little: bool,
    /// Sub-sampling of each component.
    pub sampling: Vec<(u8, u8)>,
}

impl Layout {
    /// Parses `W,H,C,BITS,s|u[,be|le][@DXxDY,...]`; one factor applies to every component.
    pub fn parse(v: &str) -> Result<Layout> {
        let bad = || Error::invalid("raw layout", v.to_string());
        let (head, sub) = v.split_once('@').unwrap_or((v, ""));
        let f: Vec<&str> = head.split(',').map(str::trim).collect();
        let (dims, sign, order) = match f.as_slice() {
            [w, h, c, b, s] => ([*w, *h, *c, *b], *s, "be"),
            [w, h, c, b, s, o] => ([*w, *h, *c, *b], *s, *o),
            _ => return Err(bad()),
        };
        let n: Vec<u32> = dims
            .iter()
            .map(|d| d.parse().map_err(|_| bad()))
            .collect::<Result<_>>()?;
        let signed = match sign {
            "s" => true,
            "u" => false,
            _ => return Err(bad()),
        };
        let little = match order {
            "le" => true,
            "be" => false,
            _ => return Err(bad()),
        };
        let mut sampling: Vec<(u8, u8)> = sub
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| {
                let (x, y) = s.split_once('x').ok_or_else(bad)?;
                Ok((x.parse().map_err(|_| bad())?, y.parse().map_err(|_| bad())?))
            })
            .collect::<Result<_>>()?;
        let count = n[2] as usize;
        if !(1..=16384).contains(&count) {
            return Err(bad());
        }
        match sampling.len() {
            0 => sampling = vec![(1, 1); count],
            1 => sampling = vec![sampling[0]; count],
            k if k != count => return Err(bad()),
            _ => {}
        }
        if n[0] == 0
            || n[1] == 0
            || !(1..=31).contains(&n[3])
            || sampling.iter().any(|&(x, y)| x == 0 || y == 0)
        {
            return Err(bad());
        }
        Ok(Layout {
            width: n[0],
            height: n[1],
            bits: n[3] as u8,
            signed,
            little,
            sampling,
        })
    }

    fn planes(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.sampling.iter().map(|&(dx, dy)| {
            (
                self.width.div_ceil(dx as u32),
                self.height.div_ceil(dy as u32),
            )
        })
    }

    fn size(&self) -> usize {
        self.bits.div_ceil(8) as usize
    }

    /// Bytes one image takes.
    pub fn image_bytes(&self) -> usize {
        self.planes()
            .map(|(w, h)| w as usize * h as usize)
            .sum::<usize>()
            * self.size()
    }
}

/// Unpacks planar raw sample bytes `body` laid out as `l` into `out`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn unpack_u8_avx512(body: &[u8], out: &mut [i32], mask: u8) {
    use std::arch::x86_64::*;
    let (chunks, tail) = body.as_chunks::<16>();
    let mv = _mm512_set1_epi32(i32::from(mask));
    let masked = mask != 0xFF;
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 16 bytes and `out[at..at + 16]` is in bounds.
        unsafe {
            let v = _mm_loadu_si128(c.as_ptr().cast());
            let mut w = _mm512_cvtepu8_epi32(v);
            if masked {
                w = _mm512_and_epi32(w, mv);
            }
            _mm512_storeu_si512(out.as_mut_ptr().add(at).cast(), w);
        }
        at += 16;
    }
    for (dst, &b) in out[at..].iter_mut().zip(tail) {
        *dst = i32::from(b & mask);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_u8_avx2(body: &[u8], out: &mut [i32], mask: u8) {
    use std::arch::x86_64::*;
    let (chunks, tail) = body.as_chunks::<8>();
    let mv = _mm256_set1_epi32(i32::from(mask));
    let masked = mask != 0xFF;
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 8 bytes and `out[at..at + 8]` is in bounds.
        unsafe {
            let v = _mm_loadl_epi64(c.as_ptr().cast());
            let mut w = _mm256_cvtepu8_epi32(v);
            if masked {
                w = _mm256_and_si256(w, mv);
            }
            _mm256_storeu_si256(out.as_mut_ptr().add(at).cast(), w);
        }
        at += 8;
    }
    for (dst, &b) in out[at..].iter_mut().zip(tail) {
        *dst = i32::from(b & mask);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_u8_neon(body: &[u8], out: &mut [i32], mask: u8) {
    use std::arch::aarch64::*;
    let (chunks, tail) = body.as_chunks::<16>();
    let mv = vdupq_n_u8(mask);
    let masked = mask != 0xFF;
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 16 bytes and `out[at..at + 16]` is in bounds.
        unsafe {
            let mut v = vld1q_u8(c.as_ptr());
            if masked {
                v = vandq_u8(v, mv);
            }
            let lo16 = vmovl_u8(vget_low_u8(v));
            let hi16 = vmovl_u8(vget_high_u8(v));
            vst1q_s32(
                out.as_mut_ptr().add(at),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))),
            );
            vst1q_s32(
                out.as_mut_ptr().add(at + 4),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo16))),
            );
            vst1q_s32(
                out.as_mut_ptr().add(at + 8),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))),
            );
            vst1q_s32(
                out.as_mut_ptr().add(at + 12),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi16))),
            );
        }
        at += 16;
    }
    for (dst, &b) in out[at..].iter_mut().zip(tail) {
        *dst = i32::from(b & mask);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn unpack_u16_le_avx512(body: &[u8], out: &mut [i32], mask: u16) {
    use std::arch::x86_64::*;
    let (chunks, tail) = body.as_chunks::<32>();
    let mv = _mm512_set1_epi32(i32::from(mask));
    let masked = mask != 0xFFFF;
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 16 u16 LE samples and `out[at..at + 16]` is in bounds.
        unsafe {
            let v = _mm256_loadu_si256(c.as_ptr().cast());
            let mut w = _mm512_cvtepu16_epi32(v);
            if masked {
                w = _mm512_and_epi32(w, mv);
            }
            _mm512_storeu_si512(out.as_mut_ptr().add(at).cast(), w);
        }
        at += 16;
    }
    for (dst, s) in out[at..].iter_mut().zip(tail.as_chunks::<2>().0) {
        *dst = i32::from(u16::from_le_bytes([s[0], s[1]]) & mask);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_u16_le_avx2(body: &[u8], out: &mut [i32], mask: u16) {
    use std::arch::x86_64::*;
    let (chunks, tail) = body.as_chunks::<16>();
    let mv = _mm256_set1_epi32(i32::from(mask));
    let masked = mask != 0xFFFF;
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 8 u16 LE samples and `out[at..at + 8]` is in bounds.
        unsafe {
            let v = _mm_loadu_si128(c.as_ptr().cast());
            let mut w = _mm256_cvtepu16_epi32(v);
            if masked {
                w = _mm256_and_si256(w, mv);
            }
            _mm256_storeu_si256(out.as_mut_ptr().add(at).cast(), w);
        }
        at += 8;
    }
    for (dst, s) in out[at..].iter_mut().zip(tail.as_chunks::<2>().0) {
        *dst = i32::from(u16::from_le_bytes([s[0], s[1]]) & mask);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_u16_le_neon(body: &[u8], out: &mut [i32], mask: u16) {
    use std::arch::aarch64::*;
    let (chunks, tail) = body.as_chunks::<16>();
    let mv = vdupq_n_u16(mask);
    let masked = mask != 0xFFFF;
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 8 u16 LE samples and `out[at..at + 8]` is in bounds.
        unsafe {
            let mut v = vld1q_u16(c.as_ptr().cast());
            if masked {
                v = vandq_u16(v, mv);
            }
            vst1q_s32(
                out.as_mut_ptr().add(at),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v))),
            );
            vst1q_s32(
                out.as_mut_ptr().add(at + 4),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v))),
            );
        }
        at += 8;
    }
    for (dst, s) in out[at..].iter_mut().zip(tail.as_chunks::<2>().0) {
        *dst = i32::from(u16::from_le_bytes([s[0], s[1]]) & mask);
    }
}

fn unpack_u8(body: &[u8], out: &mut [i32], mask: u8) {
    #[cfg(target_arch = "x86_64")]
    match crate::decode::simd::isa() {
        crate::decode::simd::Isa::Avx512 if std::is_x86_feature_detected!("avx512bw") => {
            // SAFETY: AVX-512BW was detected.
            return unsafe { unpack_u8_avx512(body, out, mask) };
        }
        crate::decode::simd::Isa::Avx512 | crate::decode::simd::Isa::Avx2 => {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { unpack_u8_avx2(body, out, mask) };
        }
        crate::decode::simd::Isa::Base => {}
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target.
    return unsafe { unpack_u8_neon(body, out, mask) };
    #[allow(unreachable_code)]
    for (dst, &b) in out.iter_mut().zip(body) {
        *dst = i32::from(b & mask);
    }
}

fn unpack_u16_le(body: &[u8], out: &mut [i32], mask: u16) {
    #[cfg(target_arch = "x86_64")]
    match crate::decode::simd::isa() {
        crate::decode::simd::Isa::Avx512 if std::is_x86_feature_detected!("avx512bw") => {
            // SAFETY: AVX-512BW was detected.
            return unsafe { unpack_u16_le_avx512(body, out, mask) };
        }
        crate::decode::simd::Isa::Avx512 | crate::decode::simd::Isa::Avx2 => {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { unpack_u16_le_avx2(body, out, mask) };
        }
        crate::decode::simd::Isa::Base => {}
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target.
    return unsafe { unpack_u16_le_neon(body, out, mask) };
    #[allow(unreachable_code)]
    for (dst, s) in out.iter_mut().zip(body.as_chunks::<2>().0) {
        *dst = i32::from(u16::from_le_bytes([s[0], s[1]]) & mask);
    }
}

fn unpack_samples(body: &[u8], l: &Layout, out: &mut Vec<i32>) {
    let size = l.size();
    let count = body.len() / size;
    out.reserve(count);
    let shift = 32 - l.bits as u32;
    match (size, l.signed, l.little) {
        (1, false, _) if l.bits == 8 => {
            let at = out.len();
            out.resize(at + count, 0);
            unpack_u8(body, &mut out[at..], 0xFF);
        }
        (1, false, _) => {
            let mask = (1u8 << l.bits) - 1;
            let at = out.len();
            out.resize(at + count, 0);
            unpack_u8(body, &mut out[at..], mask);
        }
        (1, true, _) => {
            let sh = 8 - l.bits;
            let at = out.len();
            out.resize(at + count, 0);
            for (dst, &b) in out[at..].iter_mut().zip(body) {
                *dst = (((b << sh) as i8) >> sh) as i32;
            }
        }
        (2, false, true) if l.bits == 16 => {
            let at = out.len();
            out.resize(at + count, 0);
            unpack_u16_le(body, &mut out[at..], 0xFFFF);
        }
        (2, false, true) => {
            let mask = (1u16 << l.bits) - 1;
            let at = out.len();
            out.resize(at + count, 0);
            unpack_u16_le(body, &mut out[at..], mask);
        }
        (2, false, false) if l.bits == 16 => {
            out.extend(
                body.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| i32::from(u16::from_be_bytes([s[0], s[1]]))),
            );
        }
        (2, false, false) => {
            let mask = (1u16 << l.bits) - 1;
            out.extend(
                body.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| i32::from(u16::from_be_bytes([s[0], s[1]]) & mask)),
            );
        }
        (2, true, true) => {
            let sh = 16 - l.bits;
            out.extend(
                body.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| ((i16::from_le_bytes([s[0], s[1]]) << sh) >> sh) as i32),
            );
        }
        (2, true, false) => {
            let sh = 16 - l.bits;
            out.extend(
                body.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| ((i16::from_be_bytes([s[0], s[1]]) << sh) >> sh) as i32),
            );
        }
        _ => {
            out.extend(body.chunks_exact(size).map(|s| {
                let v = if l.little {
                    s.iter().rev().fold(0u32, |v, &b| (v << 8) | b as u32)
                } else {
                    s.iter().fold(0u32, |v, &b| (v << 8) | b as u32)
                };
                if l.signed {
                    ((v << shift) as i32) >> shift
                } else {
                    (v & (u32::MAX >> shift)) as i32
                }
            }));
        }
    }
}

/// Reads planar samples laid out as `l`.
pub fn read(data: &[u8], l: &Layout) -> Result<Raster> {
    let size = l.size();
    let total: u64 = l.planes().map(|(w, h)| w as u64 * h as u64).sum();
    budget(total * size as u64, data, 1, "raw samples")?;
    let mut at = 0;
    let components = l
        .planes()
        .map(|(width, height)| {
            let n = width as usize * height as usize * size;
            let body = &data[at..at + n];
            at += n;
            let mut data = Vec::new();
            unpack_samples(body, l, &mut data);
            Component {
                width,
                height,
                precision: l.bits,
                signed: l.signed,
                data,
            }
        })
        .collect::<Vec<_>>();
    let colours = if components.len() >= 3 { 3 } else { 1 };
    let mut r = Raster::new(Image { components }, colours, false, Samples::Int);
    if l.sampling.iter().any(|&s| s != (1, 1)) {
        r.subsampling = l.sampling.clone();
    }
    Ok(r)
}

/// Planar raw rows pulled from `data` as they are needed, dropping read pages behind each plane.
pub struct Rows {
    data: Source,
    layout: Layout,
    comps: Vec<Component>,
    spans: Vec<std::ops::Range<usize>>,
    next: Vec<u32>,
    behinds: Vec<Behind>,
    size: usize,
    offset: usize,
}

impl std::fmt::Debug for Rows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rows")
            .field("layout", &self.layout)
            .finish()
    }
}

impl Rows {
    /// Streams one image laid out as `l` starting at byte `offset` in `data`.
    pub fn new(data: Source, l: &Layout, offset: usize) -> Result<Rows> {
        let size = l.size();
        let total: u64 = l.planes().map(|(w, h)| w as u64 * h as u64).sum();
        let bytes = l.image_bytes();
        let slice = offset
            .checked_add(bytes)
            .and_then(|end| data.get(offset..end))
            .ok_or_else(|| Error::invalid("raw samples", "--raw-offset or --frame past the end"))?;
        budget(total * size as u64, slice, 1, "raw samples")?;
        let mut at = offset;
        let mut comps = Vec::with_capacity(l.sampling.len());
        let mut spans = Vec::with_capacity(l.sampling.len());
        for (width, height) in l.planes() {
            let n = width as usize * height as usize * size;
            spans.push(at..at + n);
            at += n;
            comps.push(Component {
                width,
                height,
                precision: l.bits,
                signed: l.signed,
                data: Vec::new(),
            });
        }
        let n = comps.len();
        Ok(Rows {
            data,
            layout: l.clone(),
            comps,
            spans,
            next: vec![0; n],
            behinds: (0..n).map(|_| Behind::default()).collect(),
            size,
            offset,
        })
    }
}

impl RowSource for Rows {
    fn layout(&self) -> &[Component] {
        &self.comps
    }

    fn samples(&self) -> Samples {
        Samples::Int
    }

    fn read(&mut self, c: usize, rows: u32, out: &mut Vec<i32>) -> Result<u32> {
        let y = self.next[c];
        let n = rows.min(self.comps[c].height - y);
        let row = self.comps[c].width as usize * self.size;
        let span = self.spans[c].clone();
        let plane = &self.data[span];
        let pos = y as usize * row;
        let end = pos + n as usize * row;
        out.clear();
        unpack_samples(&plane[pos..end], &self.layout, out);
        self.next[c] = y + n;
        self.behinds[c].reach(plane, end);
        Ok(n)
    }

    fn interleaved(&self) -> Option<usize> {
        let full_byte = (self.size == 1 && self.layout.bits == 8)
            || (self.size == 2 && !self.layout.little && self.layout.bits == 16);
        (self.comps.len() == 1 && !self.layout.signed && full_byte).then_some(self.size)
    }

    fn interleaved_whole(&self) -> Option<&[u8]> {
        self.interleaved()?;
        let span = self.spans.first()?;
        self.data.get(span.clone())
    }

    fn read_interleaved(&mut self, rows: u32, out: &mut Vec<u8>) -> Result<u32> {
        let y = self.next[0];
        let n = rows.min(self.comps[0].height - y);
        let row = self.comps[0].width as usize * self.size;
        let at = self.offset + y as usize * row;
        let end = at + n as usize * row;
        out.clear();
        out.extend_from_slice(&self.data[at..end]);
        self.next[0] = y + n;
        self.data.consume(end);
        Ok(n)
    }

    fn rewind(&mut self) -> Result<()> {
        self.next.fill(0);
        self.behinds.iter_mut().for_each(|b| *b = Behind::default());
        self.data.restart();
        Ok(())
    }
}

/// Writes the channels of `r` as planar samples laid out as `l`.
pub fn write(r: &Raster, l: &Layout) -> Result<Vec<u8>> {
    let comps = &r.image.components;
    let fits = comps.len() == l.sampling.len()
        && r.samples == Samples::Int
        && comps.iter().zip(l.planes()).all(|(c, p)| {
            (c.width, c.height) == p && c.signed == l.signed && c.precision <= l.bits
        });
    if !fits {
        return Err(Error::Unsupported {
            what: "raw output",
            detail: "image does not match the layout".into(),
        });
    }
    let size = l.size();
    let mut out = Vec::with_capacity(comps.iter().map(|c| c.data.len() * size).sum());
    for c in comps {
        for &v in &c.data {
            let b = (v as u32).to_le_bytes();
            if l.little {
                out.extend_from_slice(&b[..size]);
            } else {
                out.extend(b[..size].iter().rev());
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_match_read_across_depths_endianness_and_subsampling() {
        for (spec, offset) in [
            ("17,11,3,8,u,le", 0usize),
            ("13,9,1,1,u,le", 7usize),
            ("15,10,3,12,s,le", 5usize),
            ("12,8,3,12,u,be@1x1,2x2,2x2", 3usize),
        ] {
            let l = Layout::parse(spec).unwrap();
            let total = offset + l.image_bytes();
            let raw: Vec<u8> = (0..total).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
            let whole = read(&raw[offset..], &l).unwrap();
            let mut rows = Rows::new(Source::from(raw), &l, offset).unwrap();
            assert_eq!(rows.layout().len(), whole.image.components.len());
            for pass in 0..2 {
                if pass == 1 {
                    rows.rewind().unwrap();
                }
                for (c, comp) in whole.image.components.iter().enumerate() {
                    let mut got = Vec::new();
                    let mut row = Vec::new();
                    let mut y = 0;
                    while y < comp.height {
                        let n = rows.read(c, 3, &mut row).unwrap();
                        assert!(n > 0);
                        got.extend_from_slice(&row);
                        y += n;
                    }
                    assert_eq!(rows.read(c, 3, &mut row).unwrap(), 0);
                    assert_eq!(got, comp.data, "{spec} pass {pass} comp {c}");
                }
            }
        }
    }
}
