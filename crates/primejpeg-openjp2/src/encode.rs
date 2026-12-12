//! Encoding through the OpenJPEG API: its compression parameters mapped onto this encoder's
//! options, whole images and tiles written one at a time.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

use primejpeg::codestream::{BlockStyle, PocEntry, Progression};
use primejpeg::decode::{Component, Image as Raster};
use primejpeg::encode::{self, Layer, Mct, MctKind, Options, Roi, Shape, TilePartSplit};
use primejpeg::profile::{self, Profile};
use primejpeg::{Threads, with_threads};

use crate::stream::stream;
use crate::types::*;
use crate::{Codec, codec, guard, release};

#[derive(Debug, Default)]
pub(crate) struct Encoder {
    params: Option<Box<CParameters>>,
    fixed: Vec<Vec<[u8; 3]>>,
    plt: bool,
    tlm: bool,
    guard_bits: Option<u8>,
    /// Forward matrix and offsets from `opj_set_MCT`.
    mct: Option<(Vec<Vec<f64>>, Vec<i32>)>,
    image: Option<*mut Image>,
    planes: Vec<Vec<i32>>,
    done: bool,
}

fn log2(v: i32) -> u8 {
    (v.max(1) as u32).ilog2() as u8
}

fn order(v: i32) -> Result<Progression, String> {
    Ok(match v {
        0 => Progression::Lrcp,
        1 => Progression::Rlcp,
        2 => Progression::Rpcl,
        3 => Progression::Pcrl,
        4 => Progression::Cprl,
        _ => return Err(format!("unknown progression order {v}")),
    })
}

fn bytes_per(prec: u32) -> usize {
    match prec {
        0..=8 => 1,
        9..=16 => 2,
        _ => 4,
    }
}

fn precincts(p: &CParameters, levels: u8) -> Vec<(u8, u8)> {
    if p.csty & 1 == 0 || p.res_spec <= 0 {
        return Vec::new();
    }
    let spec = (p.res_spec as usize).min(MAXRLVLS);
    let last = spec - 1;
    (0..=levels as usize)
        .map(|k| {
            let (w, h) = if k < spec {
                (p.prcw_init[k], p.prch_init[k])
            } else {
                let shift = (k - last) as u32;
                (
                    p.prcw_init[last].checked_shr(shift).unwrap_or(0),
                    p.prch_init[last].checked_shr(shift).unwrap_or(0),
                )
            };
            let min = (k < levels as usize) as u8;
            (log2(w).max(min), log2(h).max(min))
        })
        .collect()
}

fn profile_name(rsiz: u16, cinema: i32) -> Option<String> {
    let main = rsiz & 0xF;
    let sub = (rsiz >> 4) & 0xF;
    Some(match (rsiz, cinema) {
        (_, 2) => "cinema2k-48".into(),
        (3, _) | (_, 1) => "cinema2k".into(),
        (4, _) | (_, 3) => "cinema4k".into(),
        (5, _) => "cinema2k-scalable".into(),
        (6, _) => "cinema4k-scalable".into(),
        (7, _) => "cinema-lts".into(),
        (0x0100..=0x03FF, _) => {
            let base = [
                "broadcast-single",
                "broadcast-multi",
                "broadcast-reversible",
            ][(rsiz >> 8) as usize - 1];
            if main == 0 {
                base.to_string()
            } else {
                format!("{base}@{main}")
            }
        }
        (0x0400..=0x09FF, _) => {
            let base = [
                "imf2k",
                "imf4k",
                "imf8k",
                "imf2k-rev",
                "imf4k-rev",
                "imf8k-rev",
            ][(rsiz >> 8) as usize - 4];
            format!("{base}@{main}.{sub}")
        }
        _ => return None,
    })
}

/// `cs` with its main header segments in the order OpenJPEG writes them, the order of each kind
/// kept; nothing in a codestream points into its main header, so they may move.
fn laid_out(cs: Vec<u8>) -> Vec<u8> {
    const ORDER: [u16; 14] = [
        0xFF51, 0xFF50, 0xFF52, 0xFF5C, 0xFF53, 0xFF5D, 0xFF55, 0xFF5F, 0xFF5E, 0xFF64, 0xFF78,
        0xFF74, 0xFF75, 0xFF77,
    ];
    let mut segments: Vec<(usize, &[u8])> = Vec::new();
    let mut at = 2;
    while let Some(h) = cs.get(at..at + 4) {
        let marker = u16::from_be_bytes([h[0], h[1]]);
        if marker == 0xFF90 {
            break;
        }
        let end = at + 2 + usize::from(u16::from_be_bytes([h[2], h[3]]));
        let Some(seg) = cs.get(at..end) else {
            return cs;
        };
        let rank = ORDER
            .iter()
            .position(|&m| m == marker)
            .unwrap_or(ORDER.len());
        segments.push((rank, seg));
        at = end;
    }
    segments.sort_by_key(|s| s.0);
    let mut out = Vec::with_capacity(cs.len());
    out.extend_from_slice(&cs[..2]);
    segments.iter().for_each(|s| out.extend_from_slice(s.1));
    out.extend_from_slice(&cs[at..]);
    out
}

/// Frames a second at which no level's sample or bit rate binds.
const NO_RATE: f64 = 1e-9;

const NORMS: [[f64; 10]; 4] = [
    [
        1.000, 1.965, 4.177, 8.403, 16.90, 33.84, 67.69, 135.3, 270.6, 540.9,
    ],
    [
        2.022, 3.989, 8.355, 17.04, 34.27, 68.63, 137.3, 274.6, 549.0, 549.0,
    ],
    [
        2.022, 3.989, 8.355, 17.04, 34.27, 68.63, 137.3, 274.6, 549.0, 549.0,
    ],
    [
        2.080, 3.865, 8.307, 17.18, 34.71, 69.59, 139.3, 278.6, 557.2, 557.2,
    ],
];

fn opj_steps(resolutions: u32, prec: u32) -> Vec<(u8, u16)> {
    (0..3 * resolutions - 2)
        .map(|band| {
            let res = if band == 0 { 0 } else { (band - 1) / 3 + 1 };
            let orient = if band == 0 { 0 } else { (band - 1) % 3 + 1 } as usize;
            let level = (resolutions - 1 - res) as usize;
            let level = level.min(if orient == 0 { 9 } else { 8 });
            let step = (8192.0 / NORMS[orient][level]).floor() as i32;
            let log = step.max(1).ilog2() as i32;
            let n = 11 - log;
            let mant = (if n < 0 { step >> -n } else { step << n }) & 0x7FF;
            ((prec as i32 - (log - 13)).clamp(0, 31) as u8, mant as u16)
        })
        .collect()
}

fn layers(p: &CParameters) -> Vec<Layer> {
    let n = p.tcp_numlayers.clamp(1, 100) as usize;
    let mut v: Vec<Layer> = (0..n)
        .map(|i| {
            if p.cp_fixed_quality != 0 {
                match p.tcp_distoratio[i] {
                    d if d > 0.0 => Layer::Psnr(d as f64),
                    _ => Layer::All,
                }
            } else {
                match p.tcp_rates[i] {
                    r if r > 1.0 => Layer::Ratio(r as f64),
                    _ => Layer::All,
                }
            }
        })
        .collect();
    if p.max_cs_size > 0
        && let Some(l @ Layer::All) = v.last_mut()
    {
        *l = Layer::Bytes(p.max_cs_size as u64);
    }
    v
}

/// Progression changes by tile; OpenJPEG writes each tile's in the tile's own header, and
/// passes over those of tiles the image does not have.
fn pocs(p: &CParameters, im: &Image) -> Result<Vec<(u32, Vec<PocEntry>)>, String> {
    let comps = im.numcomps;
    let mut out: Vec<(u32, Vec<PocEntry>)> = Vec::new();
    for (i, e) in p.poc.iter().take(p.numpocs as usize).enumerate() {
        let Some(tile) = e
            .tile
            .checked_sub(1)
            .filter(|&t| tile_rect(p, im, t).is_some())
        else {
            continue;
        };
        if e.compno0 >= comps {
            return Err(format!("invalid compno0 for POC {i}"));
        }
        let entry = PocEntry {
            resolution_start: e.resno0.min(32) as u8,
            component_start: e.compno0 as u16,
            layer_end: e.layno1.min(p.tcp_numlayers.max(1) as u32) as u16,
            resolution_end: e.resno1.min(p.numresolution as u32) as u8,
            component_end: e.compno1.min(comps) as u16,
            progression: order(e.prg1)?,
        };
        match out.iter_mut().find(|t| t.0 == tile) {
            Some(t) => t.1.push(entry),
            None => out.push((tile, vec![entry])),
        }
    }
    Ok(out)
}

fn options(c: &Codec, p: &CParameters, im: &Image) -> Result<(Options, Option<Profile>), String> {
    let mut o = Options {
        reversible: p.irreversible == 0,
        levels: (p.numresolution - 1).clamp(0, 32) as u8,
        block: (log2(p.cblockw_init), log2(p.cblockh_init)),
        progression: order(p.prog_order)?,
        modes: BlockStyle(p.mode as u8),
        sop: p.csty & 2 != 0,
        eph: p.csty & 4 != 0,
        origin: (im.x0, im.y0),
        tlm: c.enc.tlm,
        plt: c.enc.plt,
        layers: layers(p),
        ..Options::default()
    };
    if !c.enc.fixed.is_empty() {
        o.layers = vec![Layer::All; c.enc.fixed.len()];
        o.fixed_planes = c.enc.fixed.clone();
        o.fixed_from_depth = true;
    }
    o.precincts = precincts(p, o.levels);
    o.extent = Some((im.x1, im.y1));
    if let Some(g) = c.enc.guard_bits {
        o.guard_bits = g;
    }
    if p.tile_size_on != 0 {
        o.tile_size = Some((p.cp_tdx.max(1) as u32, p.cp_tdy.max(1) as u32));
        o.tile_origin = (p.cp_tx0.max(0) as u32, p.cp_ty0.max(0) as u32);
    }
    // SAFETY: an image's `comps` holds `numcomps` entries, whether this library or
    // `opj_image_create` made it.
    let comps = unsafe { std::slice::from_raw_parts(im.comps, im.numcomps as usize) };
    if comps.iter().any(|k| (k.dx, k.dy) != (1, 1)) {
        o.subsampling = comps.iter().map(|k| (k.dx as u8, k.dy as u8)).collect();
    }
    o.mct = match (p.tcp_mct.to_ne_bytes(), &c.enc.mct) {
        ([0], _) => Some(false),
        ([1], _) => Some(comps.len() >= 3),
        (_, Some((matrix, shifts))) => {
            o.part2.mct = Some(Mct {
                kind: MctKind::Matrix(matrix.clone()),
                components: Vec::new(),
            });
            o.part2.dco = shifts.clone();
            Some(false)
        }
        (_, None) => return Err("a custom MCT needs opj_set_MCT".into()),
    };
    o.tile_poc = pocs(p, im)?;
    // OpenJPEG names itself in a comment when the caller gives none; this one is as long, so
    // that every marker and tile-part stands where OpenJPEG would put it.
    o.comment = Some("Created by PrimeJPEG (as openjp2)".into());
    if !p.cp_comment.is_null() {
        o.comment = Some(
            // SAFETY: the comment is not null here, and by the caller's word a string ending in a
            // NUL.
            unsafe { CStr::from_ptr(p.cp_comment) }
                .to_string_lossy()
                .into(),
        );
    }
    if p.tp_on != 0 {
        o.tile_parts = match p.tp_flag.to_ne_bytes() {
            [b'R'] => Some(TilePartSplit::Resolution),
            [b'L'] => Some(TilePartSplit::Layer),
            [b'C'] => Some(TilePartSplit::Component),
            _ => None,
        };
    }
    if p.roi_compno >= 0 {
        o.roi = Some(Roi {
            shapes: vec![Shape::Rect {
                x: 0,
                y: 0,
                width: im.x1 - im.x0,
                height: im.y1 - im.y0,
            }],
            components: vec![p.roi_compno as usize],
            shift: p.roi_shift.clamp(0, 37) as u8,
            ..Roi::default()
        });
    }
    o.colour_space = match im.color_space {
        CLRSPC_SRGB => Some(16),
        CLRSPC_GRAY => Some(17),
        CLRSPC_SYCC => Some(18),
        CLRSPC_EYCC => Some(24),
        CLRSPC_CMYK => Some(12),
        _ => None,
    };
    if !im.icc_profile_buf.is_null() && im.icc_profile_len > 0 {
        o.icc = Some(
            // SAFETY: the profile is not null here, and the image says how many bytes it holds.
            unsafe { std::slice::from_raw_parts(im.icc_profile_buf, im.icc_profile_len as usize) }
                .to_vec(),
        );
    }
    o.alpha = comps.iter().any(|k| k.alpha != 0);
    let profile = profile_name(p.rsiz, p.cp_cinema)
        .map(|n| Profile::parse(&n))
        .transpose()
        .map_err(|e| e.to_string())?;
    Ok((o, profile))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_set_default_encoder_parameters(p: *mut CParameters) {
    // SAFETY: the caller gives its parameters or null.
    if let Some(p) = unsafe { p.as_mut() } {
        // SAFETY: `p` is one whole parameter set, and all zeros is a valid one: plain numbers,
        // arrays and null pointers.
        unsafe { ptr::write_bytes(p as *mut CParameters, 0, 1) };
        p.numresolution = 6;
        p.cblockw_init = 64;
        p.cblockh_init = 64;
        p.roi_compno = -1;
        p.subsampling_dx = 1;
        p.subsampling_dy = 1;
        p.decod_format = -1;
        p.cod_format = -1;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_setup_encoder(
    p: *mut c_void,
    params: *mut CParameters,
    image: *mut Image,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed, and `params`
    // null or the caller's parameters.
    let (Some(c), Some(params)) = (unsafe { codec(p) }, unsafe { params.as_mut() }) else {
        return 0;
    };
    if !c.compress {
        return c.error("codec is a decompressor");
    }
    // SAFETY: the caller gives an image or null.
    let Some(im) = (unsafe { image.as_ref() }) else {
        return c.error("opj_setup_encoder needs an image");
    };
    // The matrix is taken over here, as OpenJPEG does: the parameters are left without it.
    let mut mct = None;
    if !params.mct_data.is_null() {
        let n = im.numcomps as usize;
        // SAFETY: `opj_set_MCT` stored an `n` by `n` matrix of floats and then `n` offsets,
        // for the component count the caller gave it, which by its word is the image's.
        let (floats, shifts) = unsafe {
            let at = params.mct_data.cast::<u8>();
            (
                std::slice::from_raw_parts(at.cast::<f32>(), n * n),
                std::slice::from_raw_parts(at.add(n * n * 4).cast::<i32>(), n),
            )
        };
        let rows = floats.chunks(n.max(1));
        let matrix = rows.map(|r| r.iter().map(|&v| f64::from(v)).collect());
        mct = Some((matrix.collect(), shifts.to_vec()));
        // SAFETY: the buffer came from `opj_set_MCT` and is not read again.
        unsafe { release(params.mct_data) };
        params.mct_data = ptr::null_mut();
    }
    if params.numresolution < 1 || params.numresolution > 33 {
        return c.error(&format!(
            "invalid number of resolutions {}",
            params.numresolution
        ));
    }
    if params.tcp_numlayers > 100 {
        return c.error("more than 100 quality layers");
    }
    let mut fixed = Vec::new();
    if params.cp_fixed_alloc != 0 && !params.cp_matrice.is_null() {
        let row = params.numresolution as usize * 3;
        let n = params.tcp_numlayers.max(1) as usize;
        // SAFETY: an image's `comps` holds `numcomps` entries, whether this library or
        // `opj_image_create` made it.
        let comps = unsafe { std::slice::from_raw_parts(im.comps, im.numcomps as usize) };
        let prec = comps.first().map_or(8, |k| k.prec);
        if comps.iter().any(|k| k.prec != prec) {
            return c.error("fixed allocation needs components of one bit depth");
        }
        // SAFETY: with cp_fixed_alloc set, cp_matrice holds tcp_numlayers rows of numresolution
        // band triples, and both counts were range-checked above.
        let m = unsafe { std::slice::from_raw_parts(params.cp_matrice, n * row) };
        // OpenJPEG reads the matrix as written for 16-bit samples and scales it to the depth.
        let planes = |v: i32| (v as f32 * (prec as f64 / 16.0) as f32) as i32;
        fixed = m
            .chunks(row)
            .map(|l| {
                l.chunks(3)
                    .map(|e| [e[0], e[1], e[2]].map(|v| planes(v).clamp(0, 255) as u8))
                    .collect()
            })
            .collect();
    }
    c.enc = Encoder {
        params: Some(Box::new(*params)),
        fixed,
        mct,
        ..Encoder::default()
    };
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_encoder_set_extra_options(
    p: *mut c_void,
    options: *const *const c_char,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return 0;
    };
    let mut at = options;
    // SAFETY: `at` is not null and points into the caller's list of strings, which ends in a null.
    while !at.is_null() && !unsafe { *at }.is_null() {
        // SAFETY: the entry is not null, and by the caller's word a string ending in a NUL.
        let opt = unsafe { CStr::from_ptr(*at) }
            .to_string_lossy()
            .into_owned();
        let yes = |v: &str| v.eq_ignore_ascii_case("YES");
        match opt.split_once('=') {
            Some(("PLT", v)) => c.enc.plt = yes(v),
            Some(("TLM", v)) => c.enc.tlm = yes(v),
            Some(("GUARD_BITS", v)) => match v.parse::<u8>() {
                Ok(g) if g <= 7 => c.enc.guard_bits = Some(g),
                _ => return c.error(&format!("invalid value for GUARD_BITS: {v}")),
            },
            _ => return c.error(&format!("invalid option: {opt}")),
        }
        // SAFETY: the list ends in a null, which has not been reached.
        at = unsafe { at.add(1) };
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_start_compress(
    p: *mut c_void,
    image: *mut Image,
    _s: *mut c_void,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed, and `image`
    // null or an image the caller holds.
    let (Some(c), Some(im)) = (unsafe { codec(p) }, unsafe { image.as_ref() }) else {
        return 0;
    };
    if c.enc.params.is_none() {
        return c.error("opj_start_compress needs opj_setup_encoder first");
    }
    // SAFETY: an image's `comps` holds `numcomps` entries, whether this library or
    // `opj_image_create` made it.
    let comps = unsafe { std::slice::from_raw_parts(im.comps, im.numcomps as usize) };
    c.enc.planes = comps
        .iter()
        .map(|k| vec![0; k.w as usize * k.h as usize])
        .collect();
    c.enc.image = Some(image);
    c.enc.done = false;
    1
}

fn tile_rect(p: &CParameters, im: &Image, t: u32) -> Option<[u32; 4]> {
    if p.tile_size_on == 0 {
        return (t == 0).then_some([im.x0, im.y0, im.x1, im.y1]);
    }
    let (tx0, ty0) = (p.cp_tx0.max(0) as u32, p.cp_ty0.max(0) as u32);
    let (tdx, tdy) = (p.cp_tdx.max(1) as u32, p.cp_tdy.max(1) as u32);
    let across = (im.x1 - tx0).div_ceil(tdx);
    let down = (im.y1 - ty0).div_ceil(tdy);
    if t >= across.checked_mul(down)? {
        return None;
    }
    let (i, j) = (t % across, t / across);
    Some([
        (tx0 + i * tdx).max(im.x0),
        (ty0 + j * tdy).max(im.y0),
        (tx0 + (i + 1) * tdx).min(im.x1),
        (ty0 + (j + 1) * tdy).min(im.y1),
    ])
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_write_tile(
    p: *mut c_void,
    t: u32,
    data: *mut u8,
    len: u32,
    _s: *mut c_void,
) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return 0;
    };
    let (Some(params), Some(image)) = (c.enc.params.as_deref(), c.enc.image) else {
        return c.error("opj_write_tile needs opj_start_compress first");
    };
    // SAFETY: the image is the one `opj_start_compress` was given, which the caller keeps alive
    // until compression ends.
    let im = unsafe { &*image };
    let Some(r) = tile_rect(params, im, t) else {
        return c.error(&format!("no tile {t}"));
    };
    if data.is_null() {
        return 0;
    }
    // SAFETY: an image's `comps` holds `numcomps` entries, whether this library or
    // `opj_image_create` made it.
    let comps = unsafe { std::slice::from_raw_parts(im.comps, im.numcomps as usize) };
    let boxes: Vec<[u32; 4]> = comps
        .iter()
        .map(|k| {
            let (cx0, cy0) = (im.x0.div_ceil(k.dx.max(1)), im.y0.div_ceil(k.dy.max(1)));
            [
                r[0].div_ceil(k.dx.max(1)) - cx0,
                r[1].div_ceil(k.dy.max(1)) - cy0,
                r[2].div_ceil(k.dx.max(1)) - cx0,
                r[3].div_ceil(k.dy.max(1)) - cy0,
            ]
        })
        .collect();
    let need: usize = boxes
        .iter()
        .zip(comps)
        .map(|(b, k)| (b[2] - b[0]) as usize * (b[3] - b[1]) as usize * bytes_per(k.prec))
        .sum();
    if need != len as usize {
        return c.error(&format!("tile {t} needs {need} bytes, got {len}"));
    }
    // SAFETY: `data` is not null, and `len`, which the caller gives as its size, equals `need`.
    let src = unsafe { std::slice::from_raw_parts(data, need) };
    let mut at = 0;
    for ((b, k), plane) in boxes.iter().zip(comps).zip(&mut c.enc.planes) {
        let size = bytes_per(k.prec);
        let signed = k.sgnd != 0;
        for y in b[1]..b[3] {
            for x in b[0]..b[2] {
                let s = &src[at..at + size];
                let v = match (size, signed) {
                    (1, false) => s[0] as i32,
                    (1, true) => s[0] as i8 as i32,
                    (2, false) => u16::from_ne_bytes([s[0], s[1]]) as i32,
                    (2, true) => i16::from_ne_bytes([s[0], s[1]]) as i32,
                    _ => i32::from_ne_bytes([s[0], s[1], s[2], s[3]]),
                };
                if let Some(d) = plane.get_mut(y as usize * k.w as usize + x as usize) {
                    *d = v;
                }
                at += size;
            }
        }
    }
    1
}

fn run(c: &mut Codec, s: *mut c_void, from_image: bool) -> Result<(), String> {
    let params = c.enc.params.as_deref().ok_or("encoder is not set up")?;
    let image = c.enc.image.ok_or("opj_start_compress was not called")?;
    // SAFETY: the image is the one `opj_start_compress` was given, which the caller keeps alive
    // until compression ends.
    let im = unsafe { &*image };
    // SAFETY: an image's `comps` holds `numcomps` entries, whether this library or
    // `opj_image_create` made it.
    let comps = unsafe { std::slice::from_raw_parts(im.comps, im.numcomps as usize) };
    let raster = Raster {
        components: comps
            .iter()
            .zip(&c.enc.planes)
            .map(|(k, plane)| {
                let n = k.w as usize * k.h as usize;
                let data = if from_image && !k.data.is_null() {
                    // SAFETY: a component's samples are `w` by `h` of them.
                    unsafe { std::slice::from_raw_parts(k.data, n) }.to_vec()
                } else {
                    plane.clone()
                };
                Component {
                    width: k.w,
                    height: k.h,
                    precision: k.prec.clamp(1, 31) as u8,
                    signed: k.sgnd != 0,
                    data,
                }
            })
            .collect(),
    };
    let (mut o, mut profile) = options(c, params, im)?;
    if let Some(pr) = &mut profile {
        // The API carries no frame rate: OpenJPEG leaves a level's rates to max_cs_size.
        // Cinema frames keep the sizes of their own frame rates.
        if !((3..=7).contains(&params.rsiz) || params.cp_cinema != 0) {
            pr.fps.get_or_insert(NO_RATE);
        }
        // A profile leaves the colour transform as the caller set it, as in OpenJPEG.
        let mct = o.mct;
        pr.apply(&mut o, &raster);
        o.mct = mct;
        o.levels = o.levels.min((params.numresolution - 1).clamp(0, 32) as u8);
        o.precincts.clear();
        o.poc.clear();
        pr.finish(&mut o);
    }
    if !o.reversible && !o.derived && o.part2.is_empty() {
        let prec = comps.first().map_or(8, |k| k.prec);
        o.steps = Some(opj_steps(o.levels as u32 + 1, prec));
    }
    if params.rsiz == 3 && c.enc.guard_bits.is_none() {
        o.guard_bits = 1;
    }
    let threads = match c.threads {
        Some(n) if n > 1 => Threads::Count(n),
        _ => Threads::Serial,
    };
    let plain = || {
        encode::encode(
            &raster,
            &Options {
                rsiz: 0,
                ..o.clone()
            },
        )
    };
    // As OpenJPEG does, what cannot keep the profile is written without its label.
    let coded = with_threads(threads, || match &profile {
        None => encode::encode(&raster, &o).map(|cs| (cs, None)),
        Some(pr) => match profile::encode(&raster, &o, pr) {
            Ok(cs) => Ok((cs, None)),
            Err(e) => plain().map(|cs| (cs, Some(e))),
        },
    });
    let (codestream, outside) = coded.map_err(|e| e.to_string())?;
    let codestream = laid_out(codestream);
    if let Some(why) = outside {
        c.say(
            1,
            &format!("{why}: a codestream outside the profile is written"),
        );
    }
    let bytes = match (c.format == CODEC_JP2, params.jpip_on != 0) {
        (false, _) => codestream,
        (true, index) => {
            let file = encode::wrap_jp2(&raster, &codestream, &o).map_err(|e| e.to_string())?;
            match index {
                true => primejpeg::index::append(&file).map_err(|e| e.to_string())?,
                false => file,
            }
        }
    };
    // SAFETY: the handle is null or a stream from `opj_stream_create*` that has not been destroyed.
    let s = unsafe { stream(s) }.ok_or("no output stream")?;
    // SAFETY: the stream's callbacks are the caller's, used as the stream was set up.
    unsafe { s.write_all(&bytes) }?;
    c.enc.done = true;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_encode(p: *mut c_void, s: *mut c_void) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return 0;
    };
    guard(c, |c| run(c, s, true))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn opj_end_compress(p: *mut c_void, s: *mut c_void) -> c_int {
    // SAFETY: `p` is null or a codec from `opj_create_*` that has not been destroyed.
    let Some(c) = (unsafe { codec(p) }) else {
        return 0;
    };
    if c.enc.done {
        return 1;
    }
    guard(c, |c| run(c, s, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_follow_openjpeg_norm_table() {
        let s = opj_steps(6, 12);
        assert_eq!(s.len(), 16);
        assert_eq!(s[0], (18, 1824));
        assert_eq!(&s[1..4], [(18, 1776), (18, 1776), (18, 1728)]);
        assert_eq!(s[15], (14, 1890));
    }
}
