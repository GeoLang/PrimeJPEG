//! Decoding through the OpenJPEG API: header, whole image, area, reduced size, chosen components
//! and tile by tile, into images laid out as that API's.

use std::ffi::{c_int, c_void};
use std::ptr;

use primejpeg::api::{Region, View};
use primejpeg::decode::Component;
use primejpeg::io::Source;
use primejpeg::jp2::{ChannelKind, Colour, Mapping};
use primejpeg::{Document, Threads, with_threads};

use crate::stream::stream;
use crate::types::*;
use crate::{Codec, alloc, c_bytes, codec, free_comps, guard};

#[derive(Debug, Default)]
pub(crate) struct Decoder {
    data: Option<Source>,
    pub(crate) threads: Option<usize>,
    pub(crate) doc: Option<Document>,
    reduce: u32,
    layers: u32,
    flags: u32,
    lenient: bool,
    checked: bool,
    clean: std::collections::HashSet<u32>,
    area: Option<[u32; 4]>,
    picked: Option<Vec<usize>>,
    next_tile: u32,
    order: Vec<u32>,
    /// A COD segment named a progression order there is none of: whether the main header's
    /// did. OpenJPEG reads such a header and refuses to decode it.
    pub(crate) unknown_order: Option<bool>,
}

#[derive(Clone)]
struct Out {
    comp: Component,
    dx: u32,
    dy: u32,
    alpha: u16,
    levels: u32,
}

fn ceil_div(a: u32, b: u32) -> u32 {
    a.div_ceil(b.max(1))
}

fn ceil_pow2(a: u32, f: u32) -> u32 {
    if f >= 32 {
        return (a != 0) as u32;
    }
    ((a as u64 + (1u64 << f) - 1) >> f) as u32
}

fn levels(doc: &Document) -> u32 {
    (0..doc.codestream.siz.components.len())
        .map(|c| doc.codestream.coding_for(None, c as u16).levels as u32)
        .min()
        .unwrap_or(0)
}

fn bytes_per(prec: u32) -> usize {
    match prec {
        0..=8 => 1,
        9..=16 => 2,
        _ => 4,
    }
}

impl Decoder {
    fn check_damage(&mut self, area: [u32; 4]) -> Result<(), String> {
        if self.lenient {
            return Ok(());
        }
        if !self.checked {
            self.check_stream()?;
            self.checked = true;
        }
        let doc = self.doc()?;
        let cs = &doc.codestream;
        let s = &cs.siz;
        let (tw, th) = (s.tile_width.max(1), s.tile_height.max(1));
        let (i0, j0) = ((area[0] - s.tile_x0) / tw, (area[1] - s.tile_y0) / th);
        let (i1, j1) = (
            (area[2] - 1 - s.tile_x0) / tw,
            (area[3] - 1 - s.tile_y0) / th,
        );
        let data = doc.codestream_bytes(self.bytes());
        let mut fresh = Vec::new();
        for j in j0..=j1 {
            for i in i0..=i1 {
                let t = j * s.tiles_across() + i;
                if self.clean.contains(&t) || !cs.tile_parts.iter().any(|p| p.tile as u32 == t) {
                    continue;
                }
                let tile =
                    primejpeg::decode::t2::read_tile(cs, data, t).map_err(|e| e.to_string())?;
                if let Some(e) = tile.warnings.first() {
                    return Err(e.to_string());
                }
                fresh.push(t);
            }
        }
        self.clean.extend(fresh);
        Ok(())
    }

    fn check_stream(&self) -> Result<(), String> {
        let doc = self.doc()?;
        if let Some(e) = doc.codestream.warnings.first() {
            return Err(e.to_string());
        }
        let z = &doc.codestream.siz.components;
        let mct = doc.codestream.main.cod.as_ref().is_some_and(|c| c.mct == 1);
        if mct && z.len() >= 3 && z[..3].iter().any(|c| (c.dx, c.dy) != (z[0].dx, z[0].dy)) {
            return Err("Tiles don't all have the same dimension. Skip the MCT step.".into());
        }
        let mut next: Vec<(u16, u8)> = Vec::new();
        for p in &doc.codestream.tile_parts {
            let at = match next.iter().position(|(t, _)| *t == p.tile) {
                Some(i) => i,
                None => {
                    next.push((p.tile, 0));
                    next.len() - 1
                }
            };
            let want = next[at].1;
            if p.part != want {
                return Err(format!(
                    "Invalid tile part index for tile number {}. Got {}, expected {want}",
                    p.tile, p.part
                ));
            }
            next[at].1 = want.wrapping_add(1);
        }
        Ok(())
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        self.data.as_deref().unwrap_or_default()
    }

    fn doc(&self) -> Result<&Document, String> {
        self.doc
            .as_ref()
            .ok_or_else(|| "no header has been read".into())
    }

    fn full(&self) -> Result<[u32; 4], String> {
        let s = &self.doc()?.codestream.siz;
        Ok([s.x0, s.y0, s.width, s.height])
    }

    fn view(&self, area: [u32; 4]) -> Result<View, String> {
        let full = self.full()?;
        Ok(View {
            reduce: self.reduce,
            layers: (self.layers > 0).then(|| self.layers.min(u16::MAX as u32) as u16),
            region: (area != full).then(|| Region {
                x: area[0] - full[0],
                y: area[1] - full[1],
                width: area[2] - area[0],
                height: area[3] - area[1],
            }),
        })
    }

    fn components(&self, area: [u32; 4], colour: bool) -> Result<Vec<Out>, String> {
        let doc = self.doc()?;
        let view = self.view(area)?;
        let data = self.bytes();
        let threads = match self.threads {
            Some(n) if n > 1 => Threads::Count(n),
            _ => Threads::Serial,
        };
        // OpenJPEG leaves the colour transform undone when only some components are asked for.
        let picked = self.picked.as_ref();
        let coded = picked.map(|_| untransformed(doc.codestream_bytes(data), doc));
        let image = with_threads(threads, || match &coded {
            Some(cs) => {
                let mut coded = Document::parse(cs)?;
                coded.codestream.precise = true;
                coded.decode_view(cs, &view)
            }
            None => doc.decode_view(data, &view),
        })
        .map_err(|e| e.to_string())?;
        let siz = &doc.codestream.siz.components;
        let mut outs: Vec<Out> = image
            .components
            .into_iter()
            .zip(siz)
            .enumerate()
            .map(|(i, (comp, s))| Out {
                comp,
                dx: s.dx as u32,
                dy: s.dy as u32,
                alpha: 0,
                levels: doc.codestream.coding_for(None, i as u16).levels as u32,
            })
            .collect();
        if let Some(picked) = &self.picked {
            let mut slots: Vec<Option<Out>> = outs.into_iter().map(Some).collect();
            return picked
                .iter()
                .map(|&i| {
                    slots
                        .get_mut(i)
                        .and_then(Option::take)
                        .ok_or("bad component".into())
                })
                .collect();
        }
        if colour && self.flags & IGNORE_PCLR_CMAP_CDEF == 0 {
            check_channels(doc)?;
            if let Some(jp2) = &doc.jp2 {
                let index = jp2.layers[0].codestreams(0)[0] as usize;
                if let Some(h) = jp2.codestream_headers.get(index) {
                    outs = palette(outs, h)?;
                }
                if let Some(defs) = &jp2.layers[0].channels {
                    channels(&mut outs, defs);
                }
            }
        }
        Ok(outs)
    }
}

/// Codestream `cs` of `doc` with the component transform of every COD segment switched off, so
/// that its components decode as they are coded.
fn untransformed(cs: &[u8], doc: &Document) -> Vec<u8> {
    const COD: [u8; 2] = [0xFF, 0x52];
    let parts = &doc.codestream.tile_parts;
    let main = 2..parts.first().map_or(cs.len(), |p| p.offset);
    // A tile-part header runs from after its SOT segment to its SOD marker.
    let headers = parts
        .iter()
        .map(|p| p.offset + 12..p.data.start.saturating_sub(2));
    let mut out = cs.to_vec();
    for h in std::iter::once(main).chain(headers) {
        let mut at = h.start;
        while let Some(seg) = cs.get(at..at + 4).filter(|_| at + 4 <= h.end) {
            // Marker, length, Scod, progression order, layers (two bytes), then the transform.
            if seg[..2] == COD && at + 8 < h.end {
                out[at + 8] = 0;
            }
            at += 2 + usize::from(u16::from_be_bytes([seg[2], seg[3]])).max(2);
        }
    }
    out
}

fn palette(outs: Vec<Out>, h: &primejpeg::jp2::CodestreamHeader) -> Result<Vec<Out>, String> {
    let Some(p) = &h.palette else {
        return Ok(outs);
    };
    let default: Vec<Mapping> = (0..p.columns.len())
        .map(|i| Mapping {
            component: 0,
            palette_column: Some(i as u8),
        })
        .collect();
    h.mapping
        .as_ref()
        .unwrap_or(&default)
        .iter()
        .map(|m| {
            let src = outs
                .get(m.component as usize)
                .ok_or_else(|| format!("cmap names missing component {}", m.component))?;
            let Some(col) = m.palette_column else {
                return Ok(src.clone());
            };
            let values = p
                .values
                .get(col as usize)
                .ok_or_else(|| format!("no palette column {col}"))?;
            let depth = p.columns[col as usize];
            let last = values.len() as i64 - 1;
            Ok(Out {
                comp: Component {
                    width: src.comp.width,
                    height: src.comp.height,
                    precision: depth.bits,
                    signed: depth.signed,
                    data: src
                        .comp
                        .data
                        .iter()
                        .map(|&v| values[(v as i64).clamp(0, last.max(0)) as usize])
                        .collect(),
                },
                dx: src.dx,
                dy: src.dy,
                alpha: src.alpha,
                levels: src.levels,
            })
        })
        .collect()
}

fn channels(outs: &mut [Out], defs: &[primejpeg::jp2::ChannelDef]) {
    let mut table: Vec<(usize, u16, usize)> = defs
        .iter()
        .map(|d| {
            let typ = match d.kind {
                ChannelKind::Colour => 0,
                ChannelKind::Opacity => 1,
                ChannelKind::PremultipliedOpacity => 2,
                ChannelKind::Unspecified(v) => v,
            };
            (d.channel as usize, typ, d.association as usize)
        })
        .collect();
    for i in 0..table.len() {
        let (cn, typ, asoc) = table[i];
        if cn >= outs.len() {
            continue;
        }
        if asoc == 0 || asoc == 65535 {
            outs[cn].alpha = typ;
            continue;
        }
        let acn = asoc - 1;
        if acn >= outs.len() {
            continue;
        }
        // Only a colour channel moves to the place of its colour; the definitions after it
        // follow the two components that changed places.
        if cn != acn && typ == 0 {
            outs.swap(cn, acn);
            for e in table.iter_mut().skip(i + 1) {
                if e.0 == cn {
                    e.0 = acn;
                } else if e.0 == acn {
                    e.0 = cn;
                }
            }
        }
        outs[cn].alpha = typ;
    }
}

/// `data` with every COD segment that names a progression order there is none of set to LRCP,
/// and whether the main header's was one; `None` when there is none such.
fn known_orders(data: &[u8]) -> Option<(Vec<u8>, bool)> {
    const COD: u16 = 0xFF52;
    let start = match primejpeg::jp2::is_jp2(data) {
        true => {
            let (mut at, mut found) = (0usize, None);
            while let Some(h) = data.get(at..at + 8) {
                let len = u32::from_be_bytes([h[0], h[1], h[2], h[3]]) as usize;
                if &h[4..8] == b"jp2c" {
                    found = Some(at + if len == 1 { 16 } else { 8 });
                    break;
                }
                if len < 8 {
                    break;
                }
                at += len;
            }
            found?
        }
        false => 0,
    };
    let mut out = data.to_vec();
    // Segments from `at` to the first `until` marker, each COD's order put right; where that
    // marker is, and whether a COD needed it.
    let walk = |mut at: usize, until: u16, out: &mut Vec<u8>| -> Option<(usize, bool)> {
        let mut unknown = false;
        loop {
            let h = data.get(at..at + 4)?;
            let marker = u16::from_be_bytes([h[0], h[1]]);
            if marker == until {
                return Some((at, unknown));
            }
            if marker == COD && data.get(at + 5).is_some_and(|&p| p > 4) {
                out[at + 5] = 0;
                unknown = true;
            }
            at += 2 + usize::from(u16::from_be_bytes([h[2], h[3]]));
        }
    };
    let (mut at, main) = walk(start + 2, 0xFF90, &mut out)?;
    let mut any = main;
    // Each tile-part's header, from its SOT segment to its SOD marker.
    while let Some(sot) = data.get(at..at + 10).filter(|h| h[..2] == [0xFF, 0x90]) {
        let psot = u32::from_be_bytes([sot[6], sot[7], sot[8], sot[9]]) as usize;
        any |= walk(at + 12, 0xFF93, &mut out)?.1;
        if psot == 0 {
            break;
        }
        at += psot;
    }
    any.then_some((out, main))
}

fn open_ended(data: &[u8]) -> Option<Vec<u8>> {
    if !primejpeg::jp2::is_jp2(data) {
        return None;
    }
    let mut at = 0usize;
    while let Some(h) = data.get(at..at + 8) {
        let lbox = u32::from_be_bytes([h[0], h[1], h[2], h[3]]) as u64;
        let (head, len) = match lbox {
            1 => (
                16,
                u64::from_be_bytes(data.get(at + 8..at + 16)?.try_into().ok()?),
            ),
            0 => (8, (data.len() - at) as u64),
            n => (8, n),
        };
        if &h[4..8] == b"jp2c" {
            if let Some(end) = at.checked_add(usize::try_from(len).ok()?)
                && lbox != 0
                && end < data.len()
            {
                return Some(data[..end].to_vec());
            }
            let mut out = data.to_vec();
            if lbox == 1 {
                out[at + 8..at + 16].copy_from_slice(&((data.len() - at) as u64).to_be_bytes());
            } else {
                out[at..at + 4].copy_from_slice(&[0; 4]);
            }
            return Some(out);
        }
        let end = at.checked_add(usize::try_from(len).ok()?)?;
        if len < head || end > data.len() {
            return None;
        }
        at = end;
    }
    None
}

/// What OpenJPEG refuses in the boxes of a JP2 header, which the parser reads past: a box
/// longer than the header that holds it, and an image header of no or too many components.
fn check_boxes(data: &[u8]) -> Result<(), String> {
    // Type, contents and whole length of each box in turn; the last may claim more than is there.
    fn boxes(d: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8], usize)> {
        let mut at = 0usize;
        std::iter::from_fn(move || {
            let h = d.get(at..at + 8)?;
            let (head, len) = match u32::from_be_bytes([h[0], h[1], h[2], h[3]]) {
                0 => (8, d.len() - at),
                1 => (
                    16,
                    u64::from_be_bytes(d.get(at + 8..at + 16)?.try_into().ok()?) as usize,
                ),
                n => (8, n as usize),
            };
            let body = d.get(at + head..)?;
            let body = &body[..body.len().min(len.checked_sub(head)?)];
            at = at.saturating_add(len);
            Some(([h[4], h[5], h[6], h[7]], body, len))
        })
    }
    let Some((_, header, _)) = boxes(data).find(|b| &b.0 == b"jp2h") else {
        return Ok(());
    };
    let mut left = header.len();
    for (kind, body, len) in boxes(header) {
        if len > left {
            return Err(
                "Stream error while reading JP2 Header box: box length is inconsistent.".into(),
            );
        }
        left -= len;
        if let (b"ihdr", Some(n)) = (&kind, body.get(8..10))
            && u16::from_be_bytes([n[0], n[1]]).wrapping_sub(1) >= 16384
        {
            return Err("Invalid number of components (ihdr)".into());
        }
    }
    Ok(())
}

fn check_header(doc: &Document, flags: u32) -> Result<(), String> {
    let cs = &doc.codestream;
    let s = &cs.siz;
    let part2 = s.is_part2();
    if s.tile_count() > 65535 {
        return Err(format!(
            "Invalid number of tiles : {} x {} (maximum fixed by jpeg2000 norm is 65535 tiles)",
            s.tiles_across(),
            s.tiles_down()
        ));
    }
    if let Some(cod) = &cs.main.cod
        && cod.mct > 1
        && !part2
    {
        return Err("Invalid multiple component transformation".into());
    }
    for c in 0..s.components.len() {
        if cs.coding_for(None, c as u16).transform > 1 && !part2 {
            return Err("Error reading SPCod SPCoc element, Invalid transformation found".into());
        }
    }
    let Some(jp2) = &doc.jp2 else {
        return Ok(());
    };
    let Some(ihdr) = &jp2.header else {
        return Err("Stream error while reading JP2 Header box: no 'ihdr' box.".into());
    };
    let (w, h) = (s.width - s.x0, s.height - s.y0);
    if flags & DUMP == 0 && ihdr.width > 0 && ihdr.height > 0 && (ihdr.width, ihdr.height) != (w, h)
    {
        return Err(format!(
            "Error with SIZ marker: IHDR w({}) h({}) vs. SIZ w({w}) h({h})",
            ihdr.width, ihdr.height
        ));
    }
    if jp2
        .codestream_headers
        .iter()
        .any(|h| h.palette.as_ref().is_some_and(|p| p.entries == 0))
    {
        return Err("Invalid PCLR box. Reports 0 entries".into());
    }
    Ok(())
}

fn check_channels(doc: &Document) -> Result<(), String> {
    let Some(jp2) = &doc.jp2 else {
        return Ok(());
    };
    let s = &doc.codestream.siz;
    let n = s.components.len();
    let index = jp2.layers[0].codestreams(0)[0] as usize;
    let mut channels = n;
    if let Some(h) = jp2.codestream_headers.get(index)
        && let Some(map) = &h.mapping
    {
        if let Some(m) = map.iter().find(|m| m.component as usize >= n) {
            return Err(format!("Invalid component index {} (>= {n}).", m.component));
        }
        channels = map.len();
    }
    if let Some(defs) = &jp2.layers[0].channels {
        if let Some(d) = defs.iter().find(|d| d.channel as usize >= channels) {
            return Err(format!(
                "Invalid component index {} (>= {channels}).",
                d.channel
            ));
        }
        if (0..channels).any(|c| !defs.iter().any(|d| d.channel as usize == c)) {
            return Err("Incomplete channel definitions.".into());
        }
    }
    Ok(())
}

fn colour(doc: &Document, data: &[u8], image: &mut Image, header: bool) {
    let Some(jp2) = &doc.jp2 else {
        return;
    };
    let colours = if jp2.colours.is_empty() {
        &jp2.layers[0].colours
    } else {
        &jp2.colours
    };
    let first = colours
        .iter()
        .find(|c| matches!(c, Colour::Enumerated { .. } | Colour::Icc { method: 2, .. }));
    let palette = jp2.codestream_headers.iter().any(|h| h.palette.is_some());
    let space = match first {
        Some(Colour::Enumerated { space, .. }) => match space {
            16 => CLRSPC_SRGB,
            17 => CLRSPC_GRAY,
            18 => CLRSPC_SYCC,
            24 => CLRSPC_EYCC,
            12 => CLRSPC_CMYK,
            _ => CLRSPC_UNKNOWN,
        },
        _ => CLRSPC_UNKNOWN,
    };
    if !header || space != CLRSPC_UNKNOWN && !palette {
        image.color_space = space;
    }
    if !image.icc_profile_buf.is_null() {
        return;
    }
    match first {
        Some(Colour::Icc { profile, .. }) => {
            if let Some(p) = data.get(profile.clone()) {
                image.icc_profile_buf = c_bytes(p);
                image.icc_profile_len = p.len() as u32;
            }
        }
        Some(Colour::Enumerated {
            space: 14, params, ..
        }) => {
            let ep = data.get(params.clone()).unwrap_or_default();
            let word = |i: usize| {
                ep.get(4 * i..4 * i + 4)
                    .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
            };
            let mut lab = [14, 0x4445_4600, 0, 0, 0, 0, 0, 0, 0x0044_3530];
            if ep.len() >= 28 {
                lab[1] = 0;
                lab[2..9].copy_from_slice(&[
                    word(0),
                    word(1),
                    word(2),
                    word(3),
                    word(4),
                    word(5),
                    word(6),
                ]);
            }
            let bytes: Vec<u8> = lab.iter().flat_map(|v: &u32| v.to_ne_bytes()).collect();
            image.icc_profile_buf = c_bytes(&bytes);
            image.icc_profile_len = 0;
        }
        _ => {}
    }
}

fn update_dims(image: &mut Image) {
    for i in 0..image.numcomps as usize {
        // SAFETY: an image's `comps` holds `numcomps` entries, whether this library or
        // `opj_image_create` made it.
        let c = unsafe { &mut *image.comps.add(i) };
        c.x0 = ceil_div(image.x0, c.dx);
        c.y0 = ceil_div(image.y0, c.dy);
        c.w = ceil_pow2(ceil_div(image.x1, c.dx), c.factor) - ceil_pow2(c.x0, c.factor);
        c.h = ceil_pow2(ceil_div(image.y1, c.dy), c.factor) - ceil_pow2(c.y0, c.factor);
    }
}

fn fill(c: &mut Codec, image: &mut Image, area: [u32; 4], outs: Vec<Out>) -> Result<(), String> {
    let s = &c.dec;
    let doc = s.doc()?;
    if image.numcomps as usize != outs.len() || image.comps.is_null() {
        // SAFETY: the components are the image's own, from this library's allocator.
        unsafe { free_comps(image) };
        image.comps = alloc(outs.len());
        if image.comps.is_null() {
            return Err("out of memory".into());
        }
    } else {
        for i in 0..outs.len() {
            // SAFETY: an image's `comps` holds `numcomps` entries, whether this library or
            // `opj_image_create` made it.
            let k = unsafe { &mut *image.comps.add(i) };
            // SAFETY: the samples are null or from this library's allocator, and are not used
            // again.
            unsafe { crate::release(k.data) };
            k.data = ptr::null_mut();
        }
    }
    image.numcomps = outs.len() as u32;
    [image.x0, image.y0, image.x1, image.y1] = area;
    for (i, o) in outs.into_iter().enumerate() {
        let data: *mut i32 = alloc(o.comp.data.len());
        if data.is_null() {
            return Err("out of memory".into());
        }
        // SAFETY: `data` was just allocated for as many samples as are copied.
        unsafe { ptr::copy_nonoverlapping(o.comp.data.as_ptr(), data, o.comp.data.len()) };
        // SAFETY: `i` is below the count `comps` was allocated for above.
        let k = unsafe { &mut *image.comps.add(i) };
        *k = ImageComp {
            dx: o.dx,
            dy: o.dy,
            w: o.comp.width,
            h: o.comp.height,
            x0: ceil_div(area[0], o.dx),
            y0: ceil_div(area[1], o.dy),
            prec: o.comp.precision as u32,
            bpp: o.comp.precision as u32,
            sgnd: o.comp.signed as u32,
            resno_decoded: o.levels.saturating_sub(s.reduce),
            factor: s.reduce,
            data,
            alpha: o.alpha,
        };
    }
    colour(doc, s.bytes(), image, false);
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_default_decoder_parameters(p: *mut DParameters) {
    // SAFETY: the caller gives its parameters or null.
    if let Some(p) = unsafe { p.as_mut() } {
        // SAFETY: `p` is one whole parameter set, and all zeros is a valid one: plain numbers,
        // arrays and null pointers.
        unsafe { ptr::write_bytes(p as *mut DParameters, 0, 1) };
        p.decod_format = -1;
        p.cod_format = -1;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_setup_decoder(p: *mut c_void, params: *mut DParameters) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed, and `params`
    // null or the caller's parameters.
    let (Some(c), Some(params)) = (unsafe { codec(p) }, unsafe { params.as_ref() }) else {
        return 0;
    };
    if c.compress {
        return c.error("codec is a compressor");
    }
    c.dec.reduce = params.cp_reduce;
    c.dec.layers = params.cp_layer;
    c.dec.flags = params.flags;
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_decoder_set_strict_mode(p: *mut c_void, strict: c_int) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    match unsafe { codec(p) } {
        Some(c) if !c.compress => {
            c.dec.lenient = strict == 0;
            1
        }
        _ => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_read_header(
    sp: *mut c_void,
    p: *mut c_void,
    out: *mut *mut Image,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed, and `sp` null
    // or a stream from `opj_stream_create*` that has not been destroyed.
    let (Some(c), Some(s)) = (unsafe { codec(p) }, unsafe { stream(sp) }) else {
        return 0;
    };
    if out.is_null() || c.compress {
        return c.error("bad arguments to opj_read_header");
    }
    // SAFETY: `out` was checked not null just above.
    unsafe { *out = ptr::null_mut() };
    guard(c, |c| {
        if c.format == CODEC_JPT {
            return Err("JPT streams are not supported".into());
        }
        // SAFETY: the stream's callbacks are the caller's, used as the stream was set up.
        let mut data = unsafe { s.read_all() }?;
        check_boxes(&data)?;
        let mut unknown_order = None;
        let doc = match Document::parse(&data) {
            Ok(doc) => doc,
            Err(e) if known_orders(&data).is_some() => {
                let (fixed, main) = known_orders(&data).ok_or_else(|| e.to_string())?;
                let doc = Document::parse(&fixed).map_err(|_| e.to_string())?;
                if main {
                    c.say(2, "Unknown progression order in COD marker");
                }
                unknown_order = Some(main);
                data = Source::from(fixed);
                doc
            }
            Err(e) => {
                let fixed = open_ended(&data).ok_or_else(|| e.to_string())?;
                let doc = Document::parse(&fixed).map_err(|_| e.to_string())?;
                c.say(
                    1,
                    &format!("{e}; reading the codestream box to the end of the stream"),
                );
                data = Source::from(fixed);
                doc
            }
        };
        // Lossy data is decoded in floating point throughout, as OpenJPEG does, so that its
        // pixels round the same way.
        let mut doc = doc;
        doc.codestream.precise = true;
        check_header(&doc, c.dec.flags)?;
        let siz = &doc.codestream.siz;
        let n = siz.components.len();
        let image: *mut Image = alloc(1);
        let comps: *mut ImageComp = alloc(n);
        if image.is_null() || comps.is_null() {
            return Err("out of memory".into());
        }
        // SAFETY: `image` was just allocated and checked not null.
        let im = unsafe { &mut *image };
        *im = Image {
            x0: siz.x0,
            y0: siz.y0,
            x1: siz.width,
            y1: siz.height,
            numcomps: n as u32,
            color_space: CLRSPC_UNSPECIFIED,
            comps,
            icc_profile_buf: ptr::null_mut(),
            icc_profile_len: 0,
        };
        for (i, z) in siz.components.iter().enumerate() {
            // SAFETY: `i` is below the `n` components allocated above.
            let k = unsafe { &mut *comps.add(i) };
            k.dx = z.dx as u32;
            k.dy = z.dy as u32;
            k.prec = z.precision as u32;
            k.bpp = k.prec;
            k.sgnd = z.signed as u32;
            k.factor = 0;
        }
        update_dims(im);
        colour(&doc, &data, im, true);
        for i in 0..n {
            // SAFETY: `i` is below the `n` components allocated above.
            let k = unsafe { &mut *comps.add(i) };
            k.w = ceil_pow2(k.w, c.dec.reduce);
            k.h = ceil_pow2(k.h, c.dec.reduce);
            k.factor = c.dec.reduce;
        }
        c.dec.data = Some(data);
        c.dec.threads = c.threads;
        c.dec.doc = Some(doc);
        c.dec.area = None;
        c.dec.picked = None;
        c.dec.next_tile = 0;
        c.dec.order.clear();
        c.dec.checked = false;
        c.dec.clean.clear();
        c.dec.unknown_order = unknown_order;
        // SAFETY: `out` was checked not null on entry.
        unsafe { *out = image };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_decoded_resolution_factor(p: *mut c_void, f: u32) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return 0;
    };
    if let Some(doc) = &c.dec.doc
        && f > levels(doc)
    {
        return c.error(&format!(
            "resolution factor {f} is above the {} decomposition levels",
            levels(doc)
        ));
    }
    c.dec.reduce = f;
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_decoded_components(
    p: *mut c_void,
    n: u32,
    idx: *const u32,
    apply: c_int,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return 0;
    };
    if apply != 0 {
        return c.error("apply_color_transforms = OPJ_TRUE is not supported");
    }
    let Some(doc) = &c.dec.doc else {
        return c.error("opj_set_decoded_components needs opj_read_header first");
    };
    let total = doc.codestream.siz.components.len();
    if n == 0 {
        c.dec.picked = None;
        return 1;
    }
    if idx.is_null() {
        return 0;
    }
    // SAFETY: `idx` is not null, and the caller says it holds `n` entries.
    let list: Vec<usize> = unsafe { std::slice::from_raw_parts(idx, n as usize) }
        .iter()
        .map(|&v| v as usize)
        .collect();
    let mut seen = vec![false; total];
    for &i in &list {
        if i >= total || std::mem::replace(&mut seen[i], true) {
            return c.error(&format!("invalid component index {i}"));
        }
    }
    c.dec.picked = Some(list);
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_decode_area(
    p: *mut c_void,
    image: *mut Image,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed, and `image`
    // null or an image the caller holds.
    let (Some(c), Some(im)) = (unsafe { codec(p) }, unsafe { image.as_mut() }) else {
        return 0;
    };
    let Ok(full) = c.dec.full() else {
        return c.error("opj_set_decode_area needs opj_read_header first");
    };
    if x0 == 0 && y0 == 0 && x1 == 0 && y1 == 0 {
        c.dec.area = None;
        [im.x0, im.y0, im.x1, im.y1] = full;
        update_dims(im);
        return 1;
    }
    if x0 < 0 || y0 < 0 || x1 < 0 || y1 < 0 {
        return c.error("decode area has negative coordinates");
    }
    let (x0, y0, x1, y1) = (x0 as u32, y0 as u32, x1 as u32, y1 as u32);
    if x0 >= full[2] || y0 >= full[3] || x1 <= full[0] || y1 <= full[1] || x1 <= x0 || y1 <= y0 {
        return c.error(&format!(
            "decode area {x0},{y0}-{x1},{y1} is outside the image {},{}-{},{}",
            full[0], full[1], full[2], full[3]
        ));
    }
    let area = [
        x0.max(full[0]),
        y0.max(full[1]),
        x1.min(full[2]),
        y1.min(full[3]),
    ];
    c.dec.area = Some(area);
    [im.x0, im.y0, im.x1, im.y1] = area;
    update_dims(im);
    1
}

unsafe fn decode_into(p: *mut c_void, image: *mut Image, tile: Option<u32>) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed, and `image`
    // null or an image the caller holds.
    let (Some(c), Some(im)) = (unsafe { codec(p) }, unsafe { image.as_mut() }) else {
        return 0;
    };
    guard(c, |c| {
        if c.dec.unknown_order.is_some() {
            return Err("Unknown progression order in COD marker".into());
        }
        let area = match tile {
            Some(t) => {
                let doc = c.dec.doc()?;
                let r = doc.tile_region(t).map_err(|e| e.to_string())?;
                let s = &doc.codestream.siz;
                [
                    s.x0 + r.x,
                    s.y0 + r.y,
                    s.x0 + r.x + r.width,
                    s.y0 + r.y + r.height,
                ]
            }
            None => match c.dec.area {
                Some(a) => a,
                None => c.dec.full()?,
            },
        };
        c.dec.check_damage(area)?;
        let outs = c.dec.components(area, true)?;
        fill(c, im, area, outs)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_decode(p: *mut c_void, _s: *mut c_void, image: *mut Image) -> c_int {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { decode_into(p, image, None) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_get_decoded_tile(
    p: *mut c_void,
    _s: *mut c_void,
    image: *mut Image,
    tile: u32,
) -> c_int {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { decode_into(p, image, Some(tile)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn opj_end_decompress(_p: *mut c_void, _s: *mut c_void) -> c_int {
    1
}

impl Decoder {
    fn tile_box(&self, t: u32) -> Result<Option<[u32; 4]>, String> {
        let doc = self.doc()?;
        let s = &doc.codestream.siz;
        let r = doc.tile_region(t).map_err(|e| e.to_string())?;
        let tb = [
            s.x0 + r.x,
            s.y0 + r.y,
            s.x0 + r.x + r.width,
            s.y0 + r.y + r.height,
        ];
        let a = self.area.unwrap_or([s.x0, s.y0, s.width, s.height]);
        let b = [
            tb[0].max(a[0]),
            tb[1].max(a[1]),
            tb[2].min(a[2]),
            tb[3].min(a[3]),
        ];
        Ok((b[0] < b[2] && b[1] < b[3]).then_some(b))
    }

    fn tile_size(&self, b: [u32; 4]) -> Result<usize, String> {
        let doc = self.doc()?;
        Ok(doc
            .codestream
            .siz
            .components
            .iter()
            .map(|z| {
                let (dx, dy) = (z.dx as u32, z.dy as u32);
                let w = ceil_pow2(ceil_div(b[2], dx), self.reduce)
                    - ceil_pow2(ceil_div(b[0], dx), self.reduce);
                let h = ceil_pow2(ceil_div(b[3], dy), self.reduce)
                    - ceil_pow2(ceil_div(b[1], dy), self.reduce);
                w as usize * h as usize * bytes_per(z.precision as u32)
            })
            .sum())
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_read_tile_header(
    p: *mut c_void,
    _s: *mut c_void,
    index: *mut u32,
    size: *mut u32,
    x0: *mut i32,
    y0: *mut i32,
    x1: *mut i32,
    y1: *mut i32,
    ncomps: *mut u32,
    go_on: *mut c_int,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return 0;
    };
    if go_on.is_null() {
        return 0;
    }
    guard(c, |c| {
        let doc = c.dec.doc()?;
        let n = doc.codestream.siz.components.len() as u32;
        if c.dec.order.is_empty() {
            let count = doc.codestream.siz.tile_count().min(u32::MAX as u64) as u32;
            let mut order: Vec<u32> = Vec::new();
            for t in doc.codestream.tile_parts.iter().map(|p| p.tile as u32) {
                if t < count && !order.contains(&t) {
                    order.push(t);
                }
            }
            c.dec.order = order;
        }
        while (c.dec.next_tile as usize) < c.dec.order.len() {
            let t = c.dec.order[c.dec.next_tile as usize];
            c.dec.next_tile += 1;
            let Some(b) = c.dec.tile_box(t)? else {
                continue;
            };
            let bytes = u32::try_from(c.dec.tile_size(b)?).map_err(|_| "tile too large")?;
            if bytes == 0 {
                continue;
            }
            // SAFETY: each pointer is null or the caller's place for one number; `go_on` was
            // checked not null on entry.
            unsafe {
                for (ptr, v) in [(index, t), (size, bytes), (ncomps, n)] {
                    if let Some(r) = ptr.as_mut() {
                        *r = v;
                    }
                }
                for (ptr, v) in [(x0, b[0]), (y0, b[1]), (x1, b[2]), (y1, b[3])] {
                    if let Some(r) = ptr.as_mut() {
                        *r = v as i32;
                    }
                }
                *go_on = 1;
            }
            return Ok(());
        }
        // SAFETY: `go_on` was checked not null on entry.
        unsafe { *go_on = 0 };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_decode_tile_data(
    p: *mut c_void,
    t: u32,
    buf: *mut u8,
    len: u32,
    _s: *mut c_void,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return 0;
    };
    if buf.is_null() {
        return 0;
    }
    guard(c, |c| {
        let b = c
            .dec
            .tile_box(t)?
            .ok_or("tile is outside the decode area")?;
        c.dec.check_damage(b)?;
        if (len as usize) < c.dec.tile_size(b)? {
            return Err("tile buffer is too small".into());
        }
        let saved = c.dec.picked.take();
        let outs = c.dec.components(b, false);
        c.dec.picked = saved;
        let outs = outs?;
        // SAFETY: `buf` is not null, and the caller says it holds `len` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(buf, len as usize) };
        let mut at = 0;
        let siz = &c.dec.doc()?.codestream.siz.components;
        let total: usize = outs
            .iter()
            .zip(siz)
            .map(|(o, z)| o.comp.data.len() * bytes_per(z.precision as u32))
            .sum();
        if total > out.len() {
            return Err(format!(
                "tile {t} decoded to {total} bytes, more than the {} announced",
                out.len()
            ));
        }
        for (o, z) in outs.iter().zip(siz) {
            let size = bytes_per(z.precision as u32);
            for &v in &o.comp.data {
                match size {
                    1 => out[at] = v as u8,
                    2 => out[at..at + 2].copy_from_slice(&(v as u16).to_ne_bytes()),
                    _ => out[at..at + 4].copy_from_slice(&v.to_ne_bytes()),
                }
                at += size;
            }
        }
        Ok(())
    })
}
