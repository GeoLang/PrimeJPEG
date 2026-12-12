//! The OpenJPEG API's codestream information and index structures, and its dump of a codec's state.

use std::ffi::c_void;
use std::fmt::Write as _;
use std::ptr;

use primejpeg::Document;
use primejpeg::codestream::{Progression, QuantStyle};

use crate::types::*;
use crate::{alloc, codec, release};

unsafe extern "C" {
    fn fwrite(p: *const c_void, size: usize, n: usize, f: *mut c_void) -> usize;
}

fn order(p: Progression) -> i32 {
    match p {
        Progression::Lrcp => 0,
        Progression::Rlcp => 1,
        Progression::Rpcl => 2,
        Progression::Pcrl => 3,
        Progression::Cprl => 4,
    }
}

fn tccp(doc: &Document, c: usize) -> TccpInfo {
    let cs = &doc.codestream;
    let main = &cs.main;
    let coding = cs.coding_for(None, c as u16);
    let numres = coding.levels as u32 + 1;
    let q = main
        .qcc
        .get(&(c as u16))
        .map(|q| &q.quantization)
        .or(main.qcd.as_ref());
    let mut t = TccpInfo {
        compno: c as u32,
        csty: main.coc.get(&(c as u16)).map_or_else(
            || main.cod.as_ref().map_or(0, |d| d.style as u32 & 1),
            |x| x.style as u32,
        ),
        numresolutions: numres,
        cblkw: coding.block_width_exp as u32,
        cblkh: coding.block_height_exp as u32,
        cblksty: coding.block_style.0 as u32,
        qmfbid: coding.transform as u32,
        qntsty: q.map_or(0, |q| match q.style {
            QuantStyle::None => 0,
            QuantStyle::ScalarDerived => 1,
            QuantStyle::ScalarExpounded => 2,
        }),
        stepsizes_mant: [0; MAXBANDS],
        stepsizes_expn: [0; MAXBANDS],
        numgbits: q.map_or(0, |q| q.guard_bits as u32),
        roishift: main.rgn.get(&(c as u16)).map_or(0, |r| r.shift as i32),
        prcw: [0; MAXRLVLS],
        prch: [0; MAXRLVLS],
    };
    for (i, s) in q
        .map_or(&[][..], |q| &q.steps)
        .iter()
        .take(MAXBANDS)
        .enumerate()
    {
        t.stepsizes_mant[i] = s.mantissa as u32;
        t.stepsizes_expn[i] = s.exponent as u32;
    }
    for r in 0..(numres as usize).min(MAXRLVLS) {
        let (w, h) = coding.precincts.get(r).copied().unwrap_or((15, 15));
        t.prcw[r] = w as u32;
        t.prch[r] = h as u32;
    }
    t
}

fn tile_info(doc: &Document, unknown: bool, tccps: *mut TccpInfo) -> TileInfoV2 {
    let cod = doc.codestream.main.cod.as_ref();
    TileInfoV2 {
        tileno: 0,
        csty: cod.map_or(0, |d| d.style as u32),
        prg: match unknown {
            true => -1,
            false => cod.map_or(0, |d| order(d.progression)),
        },
        numlayers: cod.map_or(1, |d| d.layers as u32),
        mct: cod.map_or(0, |d| d.mct as u32),
        tccp_info: tccps,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_get_cstr_info(p: *mut c_void) -> *mut CodestreamInfoV2 {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(dec) = (unsafe { codec(p) }).map(|c| &c.dec) else {
        return ptr::null_mut();
    };
    let Some(doc) = dec.doc.as_ref() else {
        return ptr::null_mut();
    };
    let unknown = dec.unknown_order == Some(true);
    let s = &doc.codestream.siz;
    let n = s.components.len();
    let tccps: *mut TccpInfo = alloc(n);
    let info: *mut CodestreamInfoV2 = alloc(1);
    if tccps.is_null() || info.is_null() {
        // SAFETY: both are null or just allocated.
        unsafe {
            release(tccps);
            release(info);
        }
        return ptr::null_mut();
    }
    for c in 0..n {
        // SAFETY: `c` is below the `n` entries allocated above.
        unsafe { *tccps.add(c) = tccp(doc, c) };
    }
    // SAFETY: `info` was just allocated and checked not null.
    unsafe {
        *info = CodestreamInfoV2 {
            tx0: s.tile_x0,
            ty0: s.tile_y0,
            tdx: s.tile_width,
            tdy: s.tile_height,
            tw: s.tiles_across(),
            th: s.tiles_down(),
            nbcomps: n as u32,
            m_default_tile_info: tile_info(doc, unknown, tccps),
            tile_info: ptr::null_mut(),
        }
    };
    info
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_destroy_cstr_info(p: *mut *mut CodestreamInfoV2) {
    // SAFETY: the caller gives the place of its pointer or null.
    let Some(slot) = (unsafe { p.as_mut() }) else {
        return;
    };
    // SAFETY: the pointer is null or what `opj_get_cstr_info` returned.
    if let Some(info) = unsafe { slot.as_mut() } {
        // SAFETY: all three came from this library's allocator and are not used again.
        unsafe {
            release(info.m_default_tile_info.tccp_info);
            release(info.tile_info);
            release(*slot);
        }
    }
    *slot = ptr::null_mut();
}

fn main_markers(doc: &Document, data: &[u8]) -> (Vec<MarkerInfo>, i64) {
    let cs = doc.codestream_bytes(data);
    let base = if doc.assembled.is_some() {
        0
    } else {
        doc.codestream_offset as i64
    };
    let mut out = vec![MarkerInfo {
        kind: 0xFF4F,
        pos: base,
        len: 2,
    }];
    let mut at = 2usize;
    while let Some(b) = cs.get(at..at + 4) {
        let marker = u16::from_be_bytes([b[0], b[1]]);
        if marker == 0xFF90 || marker >> 8 != 0xFF {
            break;
        }
        if (0xFF30..=0xFF3F).contains(&marker) {
            at += 2;
            continue;
        }
        let len = u16::from_be_bytes([b[2], b[3]]) as usize;
        out.push(MarkerInfo {
            kind: marker,
            pos: base + at as i64,
            len: len as i32 + 2,
        });
        at += 2 + len;
    }
    (out, base + at as i64)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_get_cstr_index(p: *mut c_void) -> *mut CodestreamIndex {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return ptr::null_mut();
    };
    let Some(doc) = c.dec.doc.as_ref() else {
        return ptr::null_mut();
    };
    let (markers, end) = main_markers(doc, c.dec.bytes());
    let tiles = doc.codestream.siz.tile_count().min(u32::MAX as u64) as u32;
    let index: *mut CodestreamIndex = alloc(1);
    let marks: *mut MarkerInfo = alloc(markers.len());
    let tile_index: *mut TileIndex = alloc(tiles as usize);
    if index.is_null() || marks.is_null() || tile_index.is_null() {
        // SAFETY: each is null or just allocated.
        unsafe {
            release(index);
            release(marks);
            release(tile_index);
        }
        return ptr::null_mut();
    }
    // SAFETY: `marks` was allocated for as many markers as are copied.
    unsafe { ptr::copy_nonoverlapping(markers.as_ptr(), marks, markers.len()) };
    let base = markers[0].pos;
    for t in 0..tiles {
        let parts: Vec<TpIndex> = doc
            .codestream
            .tile_parts
            .iter()
            .filter(|tp| tp.tile as u32 == t)
            .map(|tp| TpIndex {
                start_pos: base + tp.offset as i64,
                end_header: base + tp.data.start as i64,
                end_pos: base + tp.data.end as i64,
            })
            .collect();
        let tp: *mut TpIndex = alloc(parts.len());
        if !tp.is_null() {
            // SAFETY: `tp` was allocated for as many tile-parts as are copied.
            unsafe { ptr::copy_nonoverlapping(parts.as_ptr(), tp, parts.len()) };
        }
        // SAFETY: `t` is below the tiles `tile_index` was allocated for.
        unsafe {
            *tile_index.add(t as usize) = TileIndex {
                tileno: t,
                nb_tps: parts.len() as u32,
                current_nb_tps: parts.len() as u32,
                current_tpsno: 0,
                tp_index: tp,
                marknum: 0,
                marker: ptr::null_mut(),
                maxmarknum: 0,
                nb_packet: 0,
                packet_index: ptr::null_mut(),
            }
        };
    }
    // SAFETY: `index` was just allocated and checked not null.
    unsafe {
        *index = CodestreamIndex {
            main_head_start: base,
            main_head_end: end,
            codestream_size: doc.codestream_bytes(c.dec.bytes()).len() as u64,
            marknum: markers.len() as u32,
            marker: marks,
            maxmarknum: markers.len() as u32,
            nb_of_tiles: tiles,
            tile_index,
        }
    };
    index
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_destroy_cstr_index(p: *mut *mut CodestreamIndex) {
    // SAFETY: the caller gives the place of its pointer or null.
    let Some(slot) = (unsafe { p.as_mut() }) else {
        return;
    };
    // SAFETY: the pointer is null or what `opj_get_cstr_index` returned.
    if let Some(index) = unsafe { slot.as_mut() } {
        for t in 0..index.nb_of_tiles as usize {
            if index.tile_index.is_null() {
                break;
            }
            // SAFETY: `tile_index` is not null and holds `nb_of_tiles` entries, as this library
            // filled it.
            let ti = unsafe { &*index.tile_index.add(t) };
            // SAFETY: all three are null or from this library's allocator, and are not used again.
            unsafe {
                release(ti.tp_index);
                release(ti.marker);
                release(ti.packet_index);
            }
        }
        // SAFETY: all three came from this library's allocator and are not used again.
        unsafe {
            release(index.marker);
            release(index.tile_index);
            release(*slot);
        }
    }
    *slot = ptr::null_mut();
}

fn hex(v: u32) -> String {
    if v == 0 {
        "0".into()
    } else {
        format!("{v:#x}")
    }
}

fn dump(doc: &Document, data: &[u8], flag: i32, unknown: bool) -> String {
    let mut o = String::new();
    if flag & (JP2_INFO | JP2_IND) != 0 {
        return "Wrong flag\n".into();
    }
    let s = &doc.codestream.siz;
    let n = s.components.len();
    if flag & IMG_INFO != 0 {
        let _ = writeln!(
            o,
            "Image info {{\n\t x0={}, y0={}\n\t x1={}, y1={}\n\t numcomps={n}",
            s.x0, s.y0, s.width, s.height
        );
        for (i, c) in s.components.iter().enumerate() {
            let _ = writeln!(
                o,
                "\t\t component {i} {{\n\t\t dx={}, dy={}\n\t\t prec={}\n\t\t sgnd={}\n\t}}",
                c.dx, c.dy, c.precision, c.signed as u32
            );
        }
        o.push_str("}\n");
    }
    let tile = |o: &mut String| {
        let t = tile_info(doc, unknown, ptr::null_mut());
        let _ = writeln!(
            o,
            "\t default tile {{\n\t\t csty={}\n\t\t prg={}\n\t\t numlayers={}\n\t\t mct={:x}",
            hex(t.csty),
            hex(t.prg as u32),
            t.numlayers,
            t.mct
        );
        for c in 0..n {
            let k = tccp(doc, c);
            let _ = writeln!(
                o,
                "\t\t comp {c} {{\n\t\t\t csty={}\n\t\t\t numresolutions={}\n\t\t\t cblkw=2^{}\n\t\t\t cblkh=2^{}\n\t\t\t cblksty={}\n\t\t\t qmfbid={}",
                hex(k.csty),
                k.numresolutions,
                k.cblkw,
                k.cblkh,
                hex(k.cblksty),
                k.qmfbid
            );
            o.push_str("\t\t\t preccintsize (w,h)=");
            for r in 0..k.numresolutions as usize {
                let _ = write!(o, "({},{}) ", k.prcw[r], k.prch[r]);
            }
            let _ = write!(
                o,
                "\n\t\t\t qntsty={}\n\t\t\t numgbits={}\n\t\t\t stepsizes (m,e)=",
                k.qntsty, k.numgbits
            );
            let bands = if k.qntsty == 1 {
                1
            } else {
                k.numresolutions as usize * 3 - 2
            };
            for b in 0..bands.min(MAXBANDS) {
                let _ = write!(o, "({},{}) ", k.stepsizes_mant[b], k.stepsizes_expn[b]);
            }
            let _ = writeln!(o, "\n\t\t\t roishift={}\n\t\t }}", k.roishift);
        }
        o.push_str("\t }\n");
    };
    if flag & J2K_MH_INFO != 0 {
        let _ = writeln!(
            o,
            "Codestream info from main header: {{\n\t tx0={}, ty0={}\n\t tdx={}, tdy={}\n\t tw={}, th={}",
            s.tile_x0,
            s.tile_y0,
            s.tile_width,
            s.tile_height,
            s.tiles_across(),
            s.tiles_down()
        );
        tile(&mut o);
        o.push_str("}\n");
    }
    if flag & J2K_TCH_INFO != 0 {
        for _ in 0..s.tile_count() {
            tile(&mut o);
        }
    }
    if flag & J2K_MH_IND != 0 {
        let (markers, end) = main_markers(doc, data);
        let _ = writeln!(
            o,
            "Codestream index from main header: {{\n\t Main header start position={}\n\t Main header end position={end}\n\t Marker list: {{",
            markers[0].pos
        );
        for m in &markers {
            let _ = writeln!(o, "\t\t type={:#x}, pos={}, len={}", m.kind, m.pos, m.len);
        }
        o.push_str("\t }\n");
        // OpenJPEG knows the tile-parts at this point only from a TLM marker, and lists them then.
        let listed = !doc.codestream.tlm.is_empty()
            && std::env::var_os("OJP_DO_NOT_DISPLAY_TILE_INDEX_IF_TLM").is_none();
        if listed {
            o.push_str("\t Tile index: {\n");
            for t in 0..s.tile_count() {
                let of = |p: &&primejpeg::codestream::TilePart| u64::from(p.tile) == t;
                let parts: Vec<_> = doc.codestream.tile_parts.iter().filter(of).collect();
                let _ = writeln!(o, "\t\t nb of tile-part in tile [{t}]={}", parts.len());
                for (i, p) in parts.iter().enumerate() {
                    let (from, to) = (
                        markers[0].pos + p.offset as i64,
                        markers[0].pos + p.data.end as i64,
                    );
                    let _ = writeln!(
                        o,
                        "\t\t\t tile-part[{i}]: star_pos={from}, end_header=0, end_pos={to}."
                    );
                }
            }
            o.push_str("\t }\n");
        }
        o.push_str("}\n");
    }
    o
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_dump_codec(p: *mut c_void, flag: i32, out: *mut c_void) {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return;
    };
    let Some(doc) = c.dec.doc.as_ref() else {
        return;
    };
    if out.is_null() {
        return;
    }
    let text = dump(doc, c.dec.bytes(), flag, c.dec.unknown_order == Some(true));
    // SAFETY: `out` is not null and by the caller's word an open `FILE`; the text holds the bytes
    // written.
    unsafe { fwrite(text.as_ptr().cast(), 1, text.len(), out) };
}
