//! Decoding through the OpenJPEG API: header, whole image, area, reduced size, chosen components
//! and tile by tile, into images laid out as that API's.

use std::collections::HashSet;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::OnceLock;

use primejpeg::api::{Region, View};
use primejpeg::io::Source;
use primejpeg::jp2::{ChannelKind, Colour, Mapping};
use primejpeg::{Document, Threads, with_threads};
#[cfg(target_os = "linux")]
use rayon::prelude::*;

#[cfg(target_os = "linux")]
use crate::HUGE_PAGE;
use crate::stream::{HeaderPrefix, TileSpan, stream};
use crate::types::*;
use crate::{alloc, alloc_uninit, c_bytes, codec, free_comps, guard, release};

fn use_precise() -> bool {
    static PRECISE: OnceLock<bool> = OnceLock::new();
    *PRECISE.get_or_init(|| std::env::var_os("PRIMEJPEG_OPJ_PRECISE").is_some())
}

#[derive(Debug)]
struct LazyHeader {
    prefix: HeaderPrefix,
    spans: Option<Vec<TileSpan>>,
}

#[derive(Debug, Default)]
pub(crate) struct Decoder {
    data: Option<Source>,
    lazy: Option<LazyHeader>,
    pub(crate) threads: Option<usize>,
    pub(crate) doc: Option<Document>,
    reduce: u32,
    layers: u32,
    flags: u32,
    lenient: bool,
    checked: bool,
    area: Option<[u32; 4]>,
    picked: Option<Vec<usize>>,
    next_tile: u32,
    order: Vec<u32>,
    /// A COD segment named a progression order there is none of: whether the main header's
    /// did. OpenJPEG reads such a header and refuses to decode it.
    pub(crate) unknown_order: Option<bool>,
}

#[derive(Clone, Copy)]
struct CompSpec {
    dx: u32,
    dy: u32,
    w: u32,
    h: u32,
    prec: u8,
    signed: bool,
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
    fn threads_mode(&self) -> Threads<'_> {
        match self.threads {
            Some(n) if n > 1 => Threads::Count(n),
            _ => Threads::Serial,
        }
    }

    fn check_damage(&mut self) -> Result<(), String> {
        if self.lenient {
            return Ok(());
        }
        if !self.checked {
            self.check_stream()?;
            self.checked = true;
        }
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
        if let Some(spans) = self.lazy.as_ref().and_then(|l| l.spans.as_ref()) {
            return check_tp_order(spans.iter().map(|p| (p.tile, p.part)));
        }
        check_tp_order(doc.codestream.tile_parts.iter().map(|p| (p.tile, p.part)))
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
}

fn check_tp_order(parts: impl Iterator<Item = (u16, u8)>) -> Result<(), String> {
    let mut next: std::collections::HashMap<u16, u8> = std::collections::HashMap::new();
    for (tile, part) in parts {
        let entry = next.entry(tile).or_insert(0);
        if part != *entry {
            return Err(format!(
                "Invalid tile part index for tile number {tile}. Got {part}, expected {entry}"
            ));
        }
        *entry = entry.wrapping_add(1);
    }
    Ok(())
}

/// Clears `cod.mct` on a cloned header when any COD marker enables MCT, avoiding copying the
/// entire codestream bytes or re-parsing.
fn untransformed_doc(doc: &Document, strict: bool) -> Option<Document> {
    let has_mct = doc.codestream.main.cod.as_ref().is_some_and(|c| c.mct != 0)
        || doc
            .codestream
            .tile_parts
            .iter()
            .any(|p| p.header.cod.as_ref().is_some_and(|c| c.mct != 0));
    if !has_mct {
        return None;
    }
    let mut cloned = doc.clone();
    cloned.codestream.strict = strict;
    if let Some(c) = &mut cloned.codestream.main.cod {
        c.mct = 0;
    }
    for tp in &mut cloned.codestream.tile_parts {
        if let Some(c) = &mut tp.header.cod {
            c.mct = 0;
        }
    }
    Some(cloned)
}

fn palette_header(doc: &Document, flags: u32) -> Option<&primejpeg::jp2::CodestreamHeader> {
    if flags & IGNORE_PCLR_CMAP_CDEF != 0 {
        return None;
    }
    let jp2 = doc.jp2.as_ref()?;
    let index = jp2.layers[0].codestreams(0)[0] as usize;
    let h = jp2.codestream_headers.get(index)?;
    h.palette.as_ref()?;
    Some(h)
}

fn channel_defs(doc: &Document, flags: u32) -> Option<&[primejpeg::jp2::ChannelDef]> {
    if flags & IGNORE_PCLR_CMAP_CDEF != 0 {
        return None;
    }
    doc.jp2.as_ref()?.layers[0].channels.as_deref()
}

fn channels_image(comps: &mut [ImageComp], defs: &[primejpeg::jp2::ChannelDef]) {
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
        if cn >= comps.len() {
            continue;
        }
        if asoc == 0 || asoc == 65535 {
            comps[cn].alpha = typ;
            continue;
        }
        let acn = asoc - 1;
        if acn >= comps.len() {
            continue;
        }
        // Only a colour channel moves to the place of its colour; the definitions after it
        // follow the two components that changed places.
        if cn != acn && typ == 0 {
            comps.swap(cn, acn);
            for e in table.iter_mut().skip(i + 1) {
                if e.0 == cn {
                    e.0 = acn;
                } else if e.0 == acn {
                    e.0 = cn;
                }
            }
        }
        comps[cn].alpha = typ;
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

fn colour(doc: &Document, data: &[u8], image: &mut Image) {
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
    image.color_space = space;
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

enum DecodeSource {
    Full,
    Subset { doc: Box<Document>, bytes: Vec<u8> },
}

fn alloc_image_comps(
    image: &mut Image,
    specs: &[CompSpec],
    area: [u32; 4],
    reduce: u32,
) -> Result<Vec<(*mut i32, usize)>, String> {
    if image.numcomps as usize != specs.len() || image.comps.is_null() {
        // SAFETY: the components are the image's own, from this library's allocator.
        unsafe { free_comps(image) };
        image.comps = alloc(specs.len());
        if image.comps.is_null() {
            return Err("out of memory".into());
        }
    } else {
        for i in 0..specs.len() {
            // SAFETY: an image's `comps` holds `numcomps` entries, whether this library or
            // `opj_image_create` made it.
            let k = unsafe { &mut *image.comps.add(i) };
            // SAFETY: the samples are null or from this library's allocator, and are not used
            // again.
            unsafe { release(k.data) };
            k.data = ptr::null_mut();
        }
    }
    image.numcomps = specs.len() as u32;
    [image.x0, image.y0, image.x1, image.y1] = area;
    let mut ptrs = Vec::with_capacity(specs.len());
    for (i, s) in specs.iter().enumerate() {
        let count = (s.w as usize)
            .checked_mul(s.h as usize)
            .ok_or("image dimensions overflow")?;
        let data: *mut i32 = alloc_uninit(count);
        if data.is_null() {
            // SAFETY: frees only the buffers allocated so far cleanly without leaking.
            unsafe { free_comps(image) };
            return Err("out of memory".into());
        }
        // SAFETY: `i` is below the count `comps` was allocated for above.
        let k = unsafe { &mut *image.comps.add(i) };
        *k = ImageComp {
            dx: s.dx,
            dy: s.dy,
            w: s.w,
            h: s.h,
            x0: ceil_div(area[0], s.dx),
            y0: ceil_div(area[1], s.dy),
            prec: s.prec as u32,
            bpp: s.prec as u32,
            sgnd: s.signed as u32,
            resno_decoded: s.levels.saturating_sub(reduce),
            factor: reduce,
            data,
            alpha: 0,
        };
        ptrs.push((data, count));
    }
    Ok(ptrs)
}

fn free_image_data(image: &mut Image) {
    if image.comps.is_null() {
        return;
    }
    for i in 0..image.numcomps as usize {
        // SAFETY: `image.comps` holds `numcomps` initialized entries.
        let k = unsafe { &mut *image.comps.add(i) };
        // SAFETY: `k.data` is null or allocated by this library.
        unsafe { release(k.data) };
        k.data = ptr::null_mut();
    }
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
        let (mut data, mut doc, mut lazy, mut unknown_order) = (None, None, None, None);
        // SAFETY: the stream callbacks are the caller's, used as the stream was set up.
        if let Some(hp) = unsafe { s.read_header_prefix() }? {
            check_boxes(&hp.bytes)?;
            let mut parse_buf = hp.bytes.clone();
            if let Some((box_off, ext)) = hp.jp2c_box {
                if ext {
                    let len = (parse_buf.len() - box_off) as u64;
                    parse_buf[box_off + 8..box_off + 16].copy_from_slice(&len.to_be_bytes());
                } else {
                    parse_buf[box_off..box_off + 4].copy_from_slice(&[0; 4]);
                }
            }
            if known_orders(&parse_buf).is_none()
                && let Ok(mut parsed) = Document::parse(&parse_buf)
                && parsed.codestream.ppm.is_empty()
                && check_header(&parsed, c.dec.flags).is_ok()
            {
                if hp.first_sot.is_some() {
                    parsed.codestream.warnings.retain(|w| {
                        !matches!(
                            w,
                            primejpeg::Error::Invalid {
                                what: "codestream",
                                detail,
                            } if detail == "no tile-parts"
                        )
                    });
                }
                let src = Source::from(hp.bytes.clone());
                data = Some(src);
                doc = Some(parsed);
                lazy = Some(LazyHeader {
                    prefix: hp,
                    spans: None,
                });
            }
        }
        if doc.is_none() {
            // SAFETY: the stream's callbacks are the caller's, used as the stream was set up.
            let mut full = unsafe { s.read_all() }?;
            check_boxes(&full)?;
            let parsed = match Document::parse(&full) {
                Ok(doc) => doc,
                Err(e) if known_orders(&full).is_some() => {
                    let (fixed, main) = known_orders(&full).ok_or_else(|| e.to_string())?;
                    let doc = Document::parse(&fixed).map_err(|_| e.to_string())?;
                    if main {
                        c.say(2, "Unknown progression order in COD marker");
                    }
                    unknown_order = Some(main);
                    full = Source::from(fixed);
                    doc
                }
                Err(e) => {
                    let fixed = open_ended(&full).ok_or_else(|| e.to_string())?;
                    let doc = Document::parse(&fixed).map_err(|_| e.to_string())?;
                    c.say(
                        1,
                        &format!("{e}; reading the codestream box to the end of the stream"),
                    );
                    full = Source::from(fixed);
                    doc
                }
            };
            check_header(&parsed, c.dec.flags)?;
            data = Some(full);
            doc = Some(parsed);
        }
        let mut doc = doc.expect("header parsed above");
        let data = data.expect("stream read above");
        // Use fast 16-bit fixed-point synthesis by default unless `PRIMEJPEG_OPJ_PRECISE` forces f64.
        doc.codestream.precise = use_precise();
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
        colour(&doc, &data, im);
        for i in 0..n {
            // SAFETY: `i` is below the `n` components allocated above.
            let k = unsafe { &mut *comps.add(i) };
            k.w = ceil_pow2(k.w, c.dec.reduce);
            k.h = ceil_pow2(k.h, c.dec.reduce);
            k.factor = c.dec.reduce;
        }
        c.dec.data = Some(data);
        c.dec.lazy = lazy;
        c.dec.threads = c.threads;
        c.dec.doc = Some(doc);
        c.dec.area = None;
        c.dec.picked = None;
        c.dec.next_tile = 0;
        c.dec.order.clear();
        c.dec.checked = false;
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

impl Decoder {
    fn materialize(&mut self, sp: *mut c_void) -> Result<(), String> {
        if self.lazy.is_none() {
            return Ok(());
        }
        // SAFETY: `sp` is null or a caller-provided stream handle.
        let s = unsafe { stream(sp) }.ok_or("missing input stream for lazy decode")?;
        // SAFETY: `s` has valid callbacks as configured on stream creation.
        let mut data = unsafe { s.read_all() }?;
        check_boxes(&data)?;
        let doc = match Document::parse(&data) {
            Ok(doc) => doc,
            Err(e) if known_orders(&data).is_some() => {
                let (fixed, _) = known_orders(&data).ok_or_else(|| e.to_string())?;
                let doc = Document::parse(&fixed).map_err(|_| e.to_string())?;
                data = Source::from(fixed);
                doc
            }
            Err(e) => {
                let fixed = open_ended(&data).ok_or_else(|| e.to_string())?;
                let doc = Document::parse(&fixed).map_err(|_| e.to_string())?;
                data = Source::from(fixed);
                doc
            }
        };
        let mut doc = doc;
        doc.codestream.precise = use_precise();
        check_header(&doc, self.flags)?;
        self.data = Some(data);
        self.doc = Some(doc);
        self.lazy = None;
        self.checked = false;
        Ok(())
    }

    fn ensure_spans(&mut self, sp: *mut c_void) -> Result<bool, String> {
        let Some(first_sot) = self.lazy.as_ref().and_then(|l| l.prefix.first_sot) else {
            return Ok(false);
        };
        if self.lazy.as_ref().is_some_and(|l| l.spans.is_some()) {
            return Ok(true);
        }
        // SAFETY: `sp` is null or a caller-provided stream handle.
        let Some(s) = (unsafe { stream(sp) }) else {
            return Ok(false);
        };
        // SAFETY: `s` is a valid seekable stream.
        let Some(spans) = (unsafe { s.scan_tile_parts(first_sot) })? else {
            return Ok(false);
        };
        if let Some(lazy) = self.lazy.as_mut() {
            lazy.spans = Some(spans);
        }
        Ok(true)
    }

    fn prepare_decode(
        &mut self,
        sp: *mut c_void,
        area: [u32; 4],
        tile: Option<u32>,
    ) -> Result<DecodeSource, String> {
        if self.lazy.is_none() {
            return Ok(DecodeSource::Full);
        }
        let full = self.full()?;
        let whole_image = tile.is_none() && area == full;
        let has_ppm = !self.doc()?.codestream.ppm.is_empty();
        // SAFETY: `sp` is null or a caller-provided stream handle.
        let seekable = unsafe { stream(sp) }.is_some_and(|s| s.is_seekable());
        if whole_image || has_ppm || !seekable || !self.ensure_spans(sp)? {
            self.materialize(sp)?;
            return Ok(DecodeSource::Full);
        }
        let (total_bytes, need_bytes, want_spans): (u64, u64, Vec<TileSpan>) = {
            let doc = self.doc()?;
            let s = &doc.codestream.siz;
            let (tw, th) = (s.tile_width.max(1), s.tile_height.max(1));
            let across = s.tiles_across();
            let (i0, j0, i1, j1) = match tile {
                Some(t) => {
                    let i = t % across.max(1);
                    let j = t / across.max(1);
                    (i, j, i, j)
                }
                None => (
                    (area[0].saturating_sub(s.tile_x0)) / tw,
                    (area[1].saturating_sub(s.tile_y0)) / th,
                    (area[2].saturating_sub(1).saturating_sub(s.tile_x0)) / tw,
                    (area[3].saturating_sub(1).saturating_sub(s.tile_y0)) / th,
                ),
            };
            let spans = self
                .lazy
                .as_ref()
                .and_then(|l| l.spans.as_ref())
                .expect("scanned");
            let mut total = 0u64;
            let mut need = 0u64;
            let mut selected = Vec::new();
            for &tp in spans {
                total += tp.len;
                let t = tp.tile as u32;
                let (i, j) = (t % across.max(1), t / across.max(1));
                if i >= i0 && i <= i1 && j >= j0 && j <= j1 {
                    need += tp.len;
                    selected.push(tp);
                }
            }
            (total, need, selected)
        };
        if total_bytes <= (16 << 10) || (tile.is_none() && need_bytes * 4 >= total_bytes * 3) {
            self.materialize(sp)?;
            return Ok(DecodeSource::Full);
        }
        if !self.lenient {
            self.check_damage()?;
        }
        let main_len = {
            let prefix = &self.lazy.as_ref().expect("lazy").prefix;
            prefix.bytes.len() - prefix.cs_offset
        };
        let mut mini = Vec::with_capacity(main_len + need_bytes as usize + 2);
        {
            let prefix = &self.lazy.as_ref().expect("lazy").prefix;
            mini.extend_from_slice(&prefix.bytes[prefix.cs_offset..]);
        }
        // SAFETY: `sp` was checked seekable above.
        let s = unsafe { stream(sp) }.expect("seekable stream");
        for tp in &want_spans {
            let start = mini.len();
            let len = usize::try_from(tp.len).map_err(|_| "tile-part too large")?;
            mini.resize(start + len, 0);
            // SAFETY: reading exact span bytes into `mini`.
            let n = unsafe { s.read_at(tp.offset, &mut mini[start..start + len]) }?;
            mini.truncate(start + n);
            if n < len {
                break;
            }
        }
        mini.extend_from_slice(&[0xFF, 0xD9]);
        let strict = !self.lenient;
        let mut mini_doc = match strict && !want_spans.is_empty() {
            true => Document::parse_strict(&mini),
            false => Document::parse(&mini),
        }
        .map_err(|e| e.to_string())?;
        mini_doc.codestream.strict = strict;
        mini_doc.codestream.precise = use_precise();
        Ok(DecodeSource::Subset {
            doc: Box::new(mini_doc),
            bytes: mini,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_to_image(
    decode_doc: &Document,
    decode_bytes: &[u8],
    meta_doc: &Document,
    meta_bytes: &[u8],
    im: &mut Image,
    area: [u32; 4],
    view: &View,
    threads: Threads,
    reduce: u32,
    flags: u32,
    strict: bool,
    picked: Option<&[usize]>,
) -> Result<(), String> {
    let siz = &decode_doc.codestream.siz.components;
    if let Some(picked) = picked {
        if picked.iter().any(|&i| i >= siz.len()) {
            return Err("bad component".into());
        }
        let altered = untransformed_doc(decode_doc, strict);
        let active = altered.as_ref().unwrap_or(decode_doc);
        let image = with_threads(threads, || active.decode_view(decode_bytes, view))
            .map_err(|e| e.to_string())?;
        let specs: Vec<CompSpec> = picked
            .iter()
            .map(|&i| {
                let comp = &image.components[i];
                let z = &siz[i];
                CompSpec {
                    dx: z.dx as u32,
                    dy: z.dy as u32,
                    w: comp.width,
                    h: comp.height,
                    prec: comp.precision,
                    signed: comp.signed,
                    levels: meta_doc.codestream.coding_for(None, i as u16).levels as u32,
                }
            })
            .collect();
        let ptrs = alloc_image_comps(im, &specs, area, reduce)?;
        for (slot, &i) in picked.iter().enumerate() {
            let src = &image.components[i].data;
            debug_assert_eq!(src.len(), ptrs[slot].1);
            // SAFETY: `ptrs[slot].0` was allocated for `src.len()` samples.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), ptrs[slot].0, src.len()) };
        }
        colour(meta_doc, meta_bytes, im);
        return Ok(());
    }

    if flags & IGNORE_PCLR_CMAP_CDEF == 0 {
        check_channels(meta_doc)?;
    }

    if let Some(h) = palette_header(meta_doc, flags) {
        let p = h.palette.as_ref().expect("checked");
        let default: Vec<Mapping> = (0..p.columns.len())
            .map(|i| Mapping {
                component: 0,
                palette_column: Some(i as u8),
            })
            .collect();
        let cmap = h.mapping.as_deref().unwrap_or(&default);
        let mut specs = Vec::with_capacity(cmap.len());
        for m in cmap {
            let comp_idx = m.component as usize;
            let z = siz
                .get(comp_idx)
                .ok_or_else(|| format!("cmap names missing component {comp_idx}"))?;
            let (w, h_px) = decode_doc
                .view_size(view, Some(comp_idx))
                .map_err(|e| e.to_string())?;
            let (prec, signed) = match m.palette_column {
                Some(col) => {
                    p.values
                        .get(col as usize)
                        .ok_or_else(|| format!("no palette column {col}"))?;
                    let depth = p.columns[col as usize];
                    (depth.bits, depth.signed)
                }
                None => (z.precision, z.signed),
            };
            specs.push(CompSpec {
                dx: z.dx as u32,
                dy: z.dy as u32,
                w,
                h: h_px,
                prec,
                signed,
                levels: meta_doc.codestream.coding_for(None, comp_idx as u16).levels as u32,
            });
        }
        let ptrs = alloc_image_comps(im, &specs, area, reduce)?;
        let mut dsts: Vec<&mut [i32]> = ptrs
            .iter()
            .map(|&(ptr, len)| {
                // SAFETY: `alloc_image_comps` allocated `len` elements at `ptr` for each component.
                unsafe { std::slice::from_raw_parts_mut(ptr, len) }
            })
            .collect();
        let mut at = vec![0usize; cmap.len()];
        let res = with_threads(threads, || {
            decode_doc.decode_view_stripes(decode_bytes, view, &mut |stripe| {
                for (j, m) in cmap.iter().enumerate() {
                    let src = &stripe.components[m.component as usize].data;
                    let end = at[j] + src.len();
                    if end > dsts[j].len() {
                        return Err(primejpeg::Error::Invalid {
                            what: "palette",
                            detail: "stripe exceeded component plane bounds".into(),
                        });
                    }
                    let dst = &mut dsts[j][at[j]..end];
                    match m.palette_column {
                        None => dst.copy_from_slice(src),
                        Some(col) => {
                            let values = &p.values[col as usize];
                            let last = values.len() as i64 - 1;
                            for (d, &v) in dst.iter_mut().zip(src) {
                                *d = values[(v as i64).clamp(0, last.max(0)) as usize];
                            }
                        }
                    }
                    at[j] = end;
                }
                Ok(())
            })
        });
        if let Err(e) = res {
            free_image_data(im);
            return Err(e.to_string());
        }
        if let Some(defs) = channel_defs(meta_doc, flags) {
            // SAFETY: `im.comps` holds `im.numcomps` initialized entries.
            channels_image(
                unsafe { std::slice::from_raw_parts_mut(im.comps, im.numcomps as usize) },
                defs,
            );
        }
        colour(meta_doc, meta_bytes, im);
        return Ok(());
    }

    let mut specs = Vec::with_capacity(siz.len());
    for (i, z) in siz.iter().enumerate() {
        let (w, h) = decode_doc
            .view_size(view, Some(i))
            .map_err(|e| e.to_string())?;
        specs.push(CompSpec {
            dx: z.dx as u32,
            dy: z.dy as u32,
            w,
            h,
            prec: z.precision,
            signed: z.signed,
            levels: meta_doc.codestream.coding_for(None, i as u16).levels as u32,
        });
    }
    let ptrs = alloc_image_comps(im, &specs, area, reduce)?;
    let mut slices: Vec<&mut [i32]> = ptrs
        .iter()
        .map(|&(ptr, len)| {
            // SAFETY: `alloc_image_comps` allocated `len` elements at `ptr` for each component.
            unsafe { std::slice::from_raw_parts_mut(ptr, len) }
        })
        .collect();
    if let Err(e) = with_threads(threads, || {
        #[cfg(target_os = "linux")]
        if rayon::current_num_threads() > 1 {
            for plane in &mut slices {
                let first_page = plane.as_ptr().align_offset(HUGE_PAGE);
                if let Some(pages) = plane.get_mut(first_page..) {
                    // linux clears a new huge page once for every thread that writes to it at the same time.
                    pages
                        .par_chunks_mut(HUGE_PAGE / size_of::<i32>())
                        .for_each(|page| page[0] = 0);
                }
            }
        }
        decode_doc.decode_view_planes(decode_bytes, view, &mut slices)
    }) {
        free_image_data(im);
        return Err(e.to_string());
    }
    if let Some(defs) = channel_defs(meta_doc, flags) {
        // SAFETY: `im.comps` holds `im.numcomps` initialized entries.
        channels_image(
            unsafe { std::slice::from_raw_parts_mut(im.comps, im.numcomps as usize) },
            defs,
        );
    }
    colour(meta_doc, meta_bytes, im);
    Ok(())
}

unsafe fn decode_into(
    p: *mut c_void,
    sp: *mut c_void,
    image: *mut Image,
    tile: Option<u32>,
) -> c_int {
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
        let source = c.dec.prepare_decode(sp, area, tile)?;
        c.dec.check_damage()?;
        let strict = !c.dec.lenient;
        let reduce = c.dec.reduce;
        let flags = c.dec.flags;
        let view = c.dec.view(area)?;
        let picked = c.dec.picked.clone();
        if let DecodeSource::Full = &source
            && let Some(doc) = c.dec.doc.as_mut()
        {
            doc.codestream.strict = strict;
        }
        let threads = c.dec.threads_mode();
        match source {
            DecodeSource::Full => {
                let doc = c.dec.doc.as_ref().expect("doc");
                let bytes = c.dec.bytes();
                decode_to_image(
                    doc,
                    bytes,
                    doc,
                    bytes,
                    im,
                    area,
                    &view,
                    threads,
                    reduce,
                    flags,
                    strict,
                    picked.as_deref(),
                )
            }
            DecodeSource::Subset { doc, bytes } => {
                let meta_doc = c.dec.doc.as_ref().expect("doc");
                let meta_bytes = c.dec.bytes();
                decode_to_image(
                    &doc,
                    &bytes,
                    meta_doc,
                    meta_bytes,
                    im,
                    area,
                    &view,
                    threads,
                    reduce,
                    flags,
                    strict,
                    picked.as_deref(),
                )
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_decode(p: *mut c_void, s: *mut c_void, image: *mut Image) -> c_int {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { decode_into(p, s, image, None) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_get_decoded_tile(
    p: *mut c_void,
    s: *mut c_void,
    image: *mut Image,
    tile: u32,
) -> c_int {
    // SAFETY: the arguments are the caller's, under this function's own contract.
    unsafe { decode_into(p, s, image, Some(tile)) }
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
    s: *mut c_void,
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
        if c.dec.order.is_empty() {
            if c.dec.lazy.is_some() && !c.dec.ensure_spans(s)? {
                c.dec.materialize(s)?;
            }
            let doc = c.dec.doc()?;
            let count = doc.codestream.siz.tile_count().min(u32::MAX as u64) as u32;
            let mut order: Vec<u32> = Vec::new();
            let mut seen = HashSet::new();
            let mut push_tile = |t: u32| {
                if t < count && seen.insert(t) {
                    order.push(t);
                }
            };
            if let Some(spans) = c.dec.lazy.as_ref().and_then(|l| l.spans.as_ref()) {
                for tp in spans {
                    push_tile(tp.tile as u32);
                }
            } else {
                for tp in &doc.codestream.tile_parts {
                    push_tile(tp.tile as u32);
                }
            }
            c.dec.order = order;
        }
        let n = c.dec.doc()?.codestream.siz.components.len() as u32;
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
    s: *mut c_void,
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
        let source = c.dec.prepare_decode(s, b, Some(t))?;
        c.dec.check_damage()?;
        let need = c.dec.tile_size(b)?;
        if (len as usize) < need {
            return Err("tile buffer is too small".into());
        }
        let strict = !c.dec.lenient;
        let view = c.dec.view(b)?;
        if let DecodeSource::Full = &source
            && let Some(doc) = c.dec.doc.as_mut()
        {
            doc.codestream.strict = strict;
        }
        let threads = c.dec.threads_mode();
        let (decode_doc, decode_bytes): (&Document, &[u8]) = match &source {
            DecodeSource::Full => (c.dec.doc.as_ref().expect("doc"), c.dec.bytes()),
            DecodeSource::Subset { doc, bytes } => (doc, bytes),
        };
        let comps = &decode_doc.codestream.siz.components;
        let mut sizes = Vec::with_capacity(comps.len());
        let mut offs = Vec::with_capacity(comps.len());
        let mut total = 0usize;
        for (j, z) in comps.iter().enumerate() {
            let (w, h) = decode_doc
                .view_size(&view, Some(j))
                .map_err(|e| e.to_string())?;
            let bpc = bytes_per(z.precision as u32);
            let comp_bytes = w as usize * h as usize * bpc;
            offs.push(total);
            sizes.push(bpc);
            total = total.checked_add(comp_bytes).ok_or("tile too large")?;
        }
        // SAFETY: `buf` is not null, and the caller says it holds `len` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(buf, len as usize) };
        if total > out.len() {
            return Err(format!(
                "tile {t} decoded to {total} bytes, more than the {} announced",
                out.len()
            ));
        }
        let mut cursors = offs;
        with_threads(threads, || {
            decode_doc.decode_view_stripes(decode_bytes, &view, &mut |stripe| {
                for (j, comp) in stripe.components.iter().enumerate() {
                    let bpc = sizes[j];
                    let mut at = cursors[j];
                    for &v in &comp.data {
                        match bpc {
                            1 => out[at] = v as u8,
                            2 => out[at..at + 2].copy_from_slice(&(v as u16).to_ne_bytes()),
                            _ => out[at..at + 4].copy_from_slice(&v.to_ne_bytes()),
                        }
                        at += bpc;
                    }
                    cursors[j] = at;
                }
                Ok(())
            })
        })
        .map_err(|e| e.to_string())?;
        Ok(())
    })
}
