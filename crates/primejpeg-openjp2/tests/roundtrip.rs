use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr;

use openjp2::*;

struct Mem {
    data: Vec<u8>,
    at: usize,
}

unsafe extern "C" fn write(buf: *mut c_void, n: usize, user: *mut c_void) -> usize {
    // SAFETY: the stream was given a `Mem` as its user pointer.
    let m = unsafe { &mut *user.cast::<Mem>() };
    m.data
        // SAFETY: the library hands a buffer of `n` bytes.
        .extend_from_slice(unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), n) });
    n
}

unsafe extern "C" fn read(buf: *mut c_void, n: usize, user: *mut c_void) -> usize {
    // SAFETY: the stream was given a `Mem` as its user pointer.
    let m = unsafe { &mut *user.cast::<Mem>() };
    let k = n.min(m.data.len() - m.at);
    if k == 0 {
        return usize::MAX;
    }
    // SAFETY: the library's buffer holds `n` bytes, and `k` is no more.
    unsafe { ptr::copy_nonoverlapping(m.data[m.at..].as_ptr(), buf.cast(), k) };
    m.at += k;
    k
}

fn sample(c: u32, x: u32, y: u32) -> i32 {
    ((x * (c + 1) + y * 3) % 251) as i32
}

unsafe fn encode(format: i32, tiles: bool, fixed: bool) -> Vec<u8> {
    // SAFETY: as the caller's.
    unsafe { encode_with(format, tiles, fixed, |_| {}) }
}

unsafe fn encode_with(
    format: i32,
    tiles: bool,
    fixed: bool,
    set: impl FnOnce(&mut CParameters),
) -> Vec<u8> {
    let (w, h) = (45u32, 30u32);
    let parms: Vec<ComptParm> = (0..3)
        .map(|_| ComptParm {
            dx: 1,
            dy: 1,
            w,
            h,
            x0: 0,
            y0: 0,
            prec: 8,
            bpp: 8,
            sgnd: 0,
        })
        .collect();
    let mut out = Mem {
        data: Vec::new(),
        at: 0,
    };
    // SAFETY: the API is used as its header describes; every pointer is to a live local or comes
    // from the library.
    unsafe {
        let image = if tiles {
            opj_image_tile_create(3, parms.as_ptr(), CLRSPC_SRGB)
        } else {
            opj_image_create(3, parms.as_ptr(), CLRSPC_SRGB)
        };
        (*image).x1 = w;
        (*image).y1 = h;
        let mut p = MaybeUninit::<CParameters>::uninit();
        opj_set_default_encoder_parameters(p.as_mut_ptr());
        let mut p = p.assume_init();
        p.tcp_numlayers = 1;
        p.cp_disto_alloc = 1;
        let mut planes = vec![40i32; 2 * 6 * 3];
        planes[..18].fill(2);
        if fixed {
            p.tcp_numlayers = 2;
            p.cp_disto_alloc = 0;
            p.cp_fixed_alloc = 1;
            p.cp_matrice = planes.as_mut_ptr();
        }
        if tiles {
            p.tile_size_on = 1;
            p.cp_tdx = 16;
            p.cp_tdy = 16;
        } else {
            for c in 0..3 {
                let comp = &*(*image).comps.add(c);
                for i in 0..(w * h) {
                    *comp.data.add(i as usize) = sample(c as u32, i % w, i / w);
                }
            }
        }
        set(&mut p);
        let codec = opj_create_compress(format);
        let s = opj_stream_create(1 << 16, 0);
        opj_stream_set_write_function(s, Some(write));
        opj_stream_set_user_data(s, (&mut out as *mut Mem).cast(), None);
        assert_eq!(opj_setup_encoder(codec, &mut p, image), 1);
        assert_eq!(opj_start_compress(codec, image, s), 1);
        if tiles {
            for t in 0..6u32 {
                let (tx, ty) = (t % 3 * 16, t / 3 * 16);
                let (tw, th) = ((tx + 16).min(w) - tx, (ty + 16).min(h) - ty);
                let mut buf = Vec::new();
                for c in 0..3 {
                    for y in ty..ty + th {
                        for x in tx..tx + tw {
                            buf.push(sample(c, x, y) as u8);
                        }
                    }
                }
                assert_eq!(
                    opj_write_tile(codec, t, buf.as_mut_ptr(), buf.len() as u32, s),
                    1
                );
            }
        } else {
            assert_eq!(opj_encode(codec, s), 1);
        }
        assert_eq!(opj_end_compress(codec, s), 1);
        opj_stream_destroy(s);
        opj_destroy_codec(codec);
        opj_image_destroy(image);
    }
    out.data
}

#[test]
fn encodes_and_decodes_through_the_openjpeg_api() {
    for (format, tiles, fixed) in [
        (CODEC_J2K, false, false),
        (CODEC_JP2, true, false),
        (CODEC_J2K, false, true),
    ] {
        // SAFETY: as inside `encode`.
        let bytes = unsafe { encode(format, tiles, fixed) };
        let cod = bytes.windows(2).position(|w| w == [0xFF, 0x52]).unwrap();
        let layers = u16::from_be_bytes([bytes[cod + 6], bytes[cod + 7]]);
        assert_eq!(layers, if fixed { 2 } else { 1 });
        let mut input = Mem { data: bytes, at: 0 };
        // SAFETY: the API is used as its header describes; every pointer is to a live local or
        // comes from the library.
        unsafe {
            let codec = opj_create_decompress(format);
            let mut p = MaybeUninit::<DParameters>::uninit();
            opj_set_default_decoder_parameters(p.as_mut_ptr());
            assert_eq!(opj_setup_decoder(codec, p.as_mut_ptr()), 1);
            let s = opj_stream_create(1 << 16, 1);
            opj_stream_set_read_function(s, Some(read));
            opj_stream_set_user_data(s, (&mut input as *mut Mem).cast(), None);
            let mut image: *mut Image = ptr::null_mut();
            assert_eq!(opj_read_header(s, codec, &mut image), 1);
            assert_eq!(((*image).x1, (*image).y1, (*image).numcomps), (45, 30, 3));
            assert_eq!(opj_decode(codec, s, image), 1);
            assert_eq!(opj_end_decompress(codec, s), 1);
            for c in 0..3 {
                let comp = &*(*image).comps.add(c);
                let data = std::slice::from_raw_parts(comp.data, 45 * 30);
                for (i, &v) in data.iter().enumerate() {
                    assert_eq!(v, sample(c as u32, i as u32 % 45, i as u32 / 45));
                }
            }
            assert_eq!(opj_set_decode_area(codec, image, 10, 5, 20, 25), 1);
            assert_eq!(opj_decode(codec, s, image), 1);
            let comp = &*(*image).comps;
            assert_eq!((comp.w, comp.h, comp.x0, comp.y0), (10, 20, 10, 5));
            assert_eq!(*comp.data, sample(0, 10, 5));
            opj_image_destroy(image);
            opj_stream_destroy(s);
            opj_destroy_codec(codec);
        }
    }
}

/// Every sample of a 45 by 30 picture of three components, decoded whole.
unsafe fn decode(format: i32, bytes: Vec<u8>) -> Vec<Vec<i32>> {
    let mut input = Mem { data: bytes, at: 0 };
    // SAFETY: the API is used as its header describes; every pointer is to a live local or comes
    // from the library.
    unsafe {
        let codec = opj_create_decompress(format);
        let mut p = MaybeUninit::<DParameters>::uninit();
        opj_set_default_decoder_parameters(p.as_mut_ptr());
        assert_eq!(opj_setup_decoder(codec, p.as_mut_ptr()), 1);
        let s = opj_stream_create(1 << 16, 1);
        opj_stream_set_read_function(s, Some(read));
        opj_stream_set_user_data(s, (&mut input as *mut Mem).cast(), None);
        let mut image: *mut Image = ptr::null_mut();
        assert_eq!(opj_read_header(s, codec, &mut image), 1);
        assert_eq!(opj_decode(codec, s, image), 1);
        let planes = (0..3)
            .map(|c| std::slice::from_raw_parts((*(*image).comps.add(c)).data, 45 * 30).to_vec())
            .collect();
        opj_image_destroy(image);
        opj_stream_destroy(s);
        opj_destroy_codec(codec);
        planes
    }
}

/// The colour space is known once the header is read, as in OpenJPEG from 2.5.1: programs size
/// their output from it before they decode.
#[test]
fn the_header_reports_the_colour_space() {
    // SAFETY: as inside `encode`.
    let mut bytes = unsafe { encode(CODEC_JP2, false, false) };
    let colr = bytes.windows(4).position(|w| w == b"colr").unwrap();
    // An enumerated space this API has no name for.
    bytes[colr + 7..colr + 11].copy_from_slice(&19u32.to_be_bytes());
    let mut input = Mem { data: bytes, at: 0 };
    // SAFETY: the API is used as its header describes; every pointer is to a live local or comes
    // from the library.
    unsafe {
        let codec = opj_create_decompress(CODEC_JP2);
        let mut p = MaybeUninit::<DParameters>::uninit();
        opj_set_default_decoder_parameters(p.as_mut_ptr());
        assert_eq!(opj_setup_decoder(codec, p.as_mut_ptr()), 1);
        let s = opj_stream_create(1 << 16, 1);
        opj_stream_set_read_function(s, Some(read));
        opj_stream_set_user_data(s, (&mut input as *mut Mem).cast(), None);
        let mut image: *mut Image = ptr::null_mut();
        assert_eq!(opj_read_header(s, codec, &mut image), 1);
        assert_eq!((*image).color_space, CLRSPC_UNKNOWN);
        opj_image_destroy(image);
        opj_stream_destroy(s);
        opj_destroy_codec(codec);
    }
}

/// Where marker `m` first stands in `bytes`, after `from`.
fn marker(bytes: &[u8], m: u8, from: usize) -> Option<usize> {
    let at = bytes[from..].windows(2).position(|w| w == [0xFF, m])?;
    Some(from + at)
}

fn exact(planes: &[Vec<i32>]) -> bool {
    let same =
        |c: usize, (i, &v): (usize, &i32)| v == sample(c as u32, i as u32 % 45, i as u32 / 45);
    (0..3).all(|c| planes[c].iter().enumerate().all(|s| same(c, s)))
}

#[test]
fn progression_changes_go_in_the_header_of_their_tile() {
    let set = |p: &mut CParameters| {
        p.numpocs = 2;
        for (e, (res, order)) in p.poc.iter_mut().zip([(2, 2), (6, 4)]) {
            (e.tile, e.resno0, e.compno0) = (1, 0, 0);
            (e.layno1, e.resno1, e.compno1, e.prg1) = (1, res, 3, order);
        }
    };
    // SAFETY: as inside `encode`.
    let bytes = unsafe { encode_with(CODEC_J2K, false, false, set) };
    let sot = marker(&bytes, 0x90, 0).unwrap();
    assert!(marker(&bytes[..sot], 0x5F, 0).is_none());
    let poc = marker(&bytes, 0x5F, sot).unwrap();
    // Lpoc, then seven bytes an entry: RS, CS, LYE (two), RE, CE, P.
    assert_eq!(bytes[poc + 2..poc + 4], [0, 16]);
    assert_eq!(bytes[poc + 4..poc + 11], [0, 0, 0, 1, 2, 3, 2]);
    assert_eq!(bytes[poc + 11..poc + 18], [0, 0, 0, 1, 6, 3, 4]);
    // SAFETY: as inside `encode`.
    assert!(exact(&unsafe { decode(CODEC_J2K, bytes) }));
}

#[test]
fn a_matrix_from_opj_set_mct_is_coded_and_undone() {
    let matrix: [f32; 9] = [
        0.299, 0.587, 0.114, -0.169, -0.331, 0.5, 0.5, -0.419, -0.081,
    ];
    let shifts = [128i32, 120, 100];
    let set = |p: &mut CParameters| {
        // SAFETY: the matrix holds three by three floats and there are three shifts.
        assert_eq!(
            unsafe { opj_set_MCT(p, matrix.as_ptr(), shifts.as_ptr(), 3) },
            1
        );
        assert_eq!(p.irreversible, 1);
    };
    // SAFETY: as inside `encode`.
    let bytes = unsafe { encode_with(CODEC_J2K, false, false, set) };
    let sot = marker(&bytes, 0x90, 0).unwrap();
    for m in [0x74, 0x75, 0x77] {
        assert!(marker(&bytes[..sot], m, 0).is_some(), "marker {m:02X}");
    }
    // SAFETY: as inside `encode`.
    let planes = unsafe { decode(CODEC_J2K, bytes) };
    for (c, plane) in planes.iter().enumerate() {
        for (i, &v) in plane.iter().enumerate() {
            let want = sample(c as u32, i as u32 % 45, i as u32 / 45);
            assert!(
                (v - want).abs() <= 2,
                "component {c} sample {i}: {v} for {want}"
            );
        }
    }
}

#[test]
fn a_region_shift_and_a_jpip_index_are_written() {
    let set = |p: &mut CParameters| {
        (p.roi_compno, p.roi_shift, p.jpip_on) = (1, 9, 1);
    };
    // SAFETY: as inside `encode`.
    let bytes = unsafe { encode_with(CODEC_JP2, false, false, set) };
    assert!(bytes.windows(4).any(|w| w == b"cidx"));
    let soc = marker(&bytes, 0x4F, 0).unwrap();
    let rgn = marker(&bytes, 0x5E, soc).unwrap();
    // Lrgn, component, style, shift.
    assert_eq!(bytes[rgn + 2..rgn + 7], [0, 5, 1, 0, 9]);
    // SAFETY: as inside `encode`.
    assert!(exact(&unsafe { decode(CODEC_JP2, bytes) }));
}

struct CountingSeekMem {
    data: Vec<u8>,
    at: usize,
    bytes_read: usize,
}

unsafe extern "C" fn counting_read(buf: *mut c_void, n: usize, user: *mut c_void) -> usize {
    // SAFETY: caller passes a `CountingSeekMem` pointer.
    let m = unsafe { &mut *user.cast::<CountingSeekMem>() };
    let k = n.min(m.data.len().saturating_sub(m.at));
    if k == 0 {
        return usize::MAX;
    }
    // SAFETY: `buf` is valid for `k <= n` bytes.
    unsafe { ptr::copy_nonoverlapping(m.data[m.at..].as_ptr(), buf.cast(), k) };
    m.at += k;
    m.bytes_read += k;
    k
}

unsafe extern "C" fn counting_skip(n: i64, user: *mut c_void) -> i64 {
    // SAFETY: caller passes a `CountingSeekMem` pointer.
    let m = unsafe { &mut *user.cast::<CountingSeekMem>() };
    if n < 0 {
        return -1;
    }
    let next = m.at.saturating_add(n as usize);
    if next > m.data.len() {
        return -1;
    }
    m.at = next;
    n
}

unsafe extern "C" fn counting_seek(pos: i64, user: *mut c_void) -> i32 {
    // SAFETY: caller passes a `CountingSeekMem` pointer.
    let m = unsafe { &mut *user.cast::<CountingSeekMem>() };
    if pos < 0 || (pos as usize) > m.data.len() {
        return 0;
    }
    m.at = pos as usize;
    1
}

unsafe fn encode_big_tiled(format: i32, reversible: bool) -> Vec<u8> {
    let (w, h) = (256u32, 256u32);
    let img = primejpeg::decode::Image {
        components: (0..3)
            .map(|c| primejpeg::decode::Component {
                width: w,
                height: h,
                precision: 8,
                signed: false,
                data: (0..w * h)
                    .map(|i| {
                        let x = i % w;
                        let y = i / w;
                        ((x.wrapping_mul(37 + c * 13) ^ y.wrapping_mul(53 + c * 7) ^ (x * y / 11))
                            & 255) as i32
                    })
                    .collect(),
            })
            .collect(),
    };
    let opts = primejpeg::encode::Options {
        reversible,
        tile_size: Some((64, 64)),
        levels: 2,
        ..Default::default()
    };
    let cs = primejpeg::encode::encode(&img, &opts).unwrap();
    if format == CODEC_J2K {
        return cs;
    }
    let _ = img;
    let mut mem = Mem {
        data: Vec::new(),
        at: 0,
    };
    let parms: Vec<ComptParm> = (0..3)
        .map(|_| ComptParm {
            dx: 1,
            dy: 1,
            w,
            h,
            x0: 0,
            y0: 0,
            prec: 8,
            bpp: 8,
            sgnd: 0,
        })
        .collect();
    // SAFETY: OpenJPEG API used with valid buffers.
    unsafe {
        let image = opj_image_create(3, parms.as_ptr(), CLRSPC_SRGB);
        (*image).x1 = w;
        (*image).y1 = h;
        for c in 0..3 {
            let comp = &*(*image).comps.add(c);
            for y in 0..h {
                for x in 0..w {
                    let v = ((x.wrapping_mul(37 + c as u32 * 13)
                        ^ y.wrapping_mul(53 + c as u32 * 7)
                        ^ (x * y / 11))
                        & 255) as i32;
                    *comp.data.add((y * w + x) as usize) = v;
                }
            }
        }
        let mut p = MaybeUninit::<CParameters>::uninit();
        opj_set_default_encoder_parameters(p.as_mut_ptr());
        let mut p = p.assume_init();
        p.tile_size_on = 1;
        p.cp_tdx = 64;
        p.cp_tdy = 64;
        p.tcp_numlayers = 1;
        p.cp_disto_alloc = 1;
        p.irreversible = i32::from(!reversible);
        let codec = opj_create_compress(format);
        let s = opj_stream_create(1 << 16, 0);
        opj_stream_set_write_function(s, Some(write));
        opj_stream_set_user_data(s, (&mut mem as *mut Mem).cast(), None);
        assert_eq!(opj_setup_encoder(codec, &mut p, image), 1);
        assert_eq!(opj_start_compress(codec, image, s), 1);
        assert_eq!(opj_encode(codec, s), 1);
        assert_eq!(opj_end_compress(codec, s), 1);
        opj_stream_destroy(s);
        opj_destroy_codec(codec);
        opj_image_destroy(image);
    }
    mem.data
}

#[test]
fn seekable_stream_opens_header_and_single_tile_lazily() {
    for format in [CODEC_J2K, CODEC_JP2] {
        // SAFETY: `encode_big_tiled` uses valid OpenJPEG API calls.
        let bytes = unsafe { encode_big_tiled(format, true) };
        let total_len = bytes.len();
        let mut mem = CountingSeekMem {
            data: bytes,
            at: 0,
            bytes_read: 0,
        };
        // SAFETY: OpenJPEG decoder API with live callbacks and buffers.
        unsafe {
            let codec = opj_create_decompress(format);
            let mut p = MaybeUninit::<DParameters>::uninit();
            opj_set_default_decoder_parameters(p.as_mut_ptr());
            assert_eq!(opj_setup_decoder(codec, p.as_mut_ptr()), 1);
            let s = opj_stream_create(1 << 16, 1);
            opj_stream_set_read_function(s, Some(counting_read));
            opj_stream_set_skip_function(s, Some(counting_skip));
            opj_stream_set_seek_function(s, Some(counting_seek));
            opj_stream_set_user_data(s, (&mut mem as *mut CountingSeekMem).cast(), None);
            opj_stream_set_user_data_length(s, total_len as u64);

            let mut image: *mut Image = ptr::null_mut();
            assert_eq!(opj_read_header(s, codec, &mut image), 1);
            assert!(
                mem.bytes_read < total_len / 2,
                "header read {} of {} bytes",
                mem.bytes_read,
                total_len
            );

            // Decode only tile 5 (second row, second column: x=[64..128), y=[64..128)).
            let before_tile = mem.bytes_read;
            assert_eq!(opj_get_decoded_tile(codec, s, image, 5), 1);
            assert!(
                mem.bytes_read - before_tile < total_len / 2,
                "single tile read {} of {} bytes",
                mem.bytes_read - before_tile,
                total_len
            );
            let comp0 = &*(*image).comps;
            assert_eq!((comp0.w, comp0.h, comp0.x0, comp0.y0), (64, 64, 64, 64));
            let got = std::slice::from_raw_parts(comp0.data, 64 * 64);
            let want = ((64u32.wrapping_mul(37) ^ 64u32.wrapping_mul(53) ^ (64 * 64 / 11)) & 255)
                as i32;
            assert_eq!(got[0], want);

            // Also verify `opj_decode_tile_data` on tile 6.
            let mut tile_buf = vec![0u8; 64 * 64 * 3];
            assert_eq!(
                opj_decode_tile_data(codec, 6, tile_buf.as_mut_ptr(), tile_buf.len() as u32, s),
                1
            );
            let want6 = ((128u32.wrapping_mul(37) ^ 64u32.wrapping_mul(53) ^ (128 * 64 / 11))
                & 255) as u8;
            assert_eq!(tile_buf[0], want6);

            opj_image_destroy(image);
            opj_stream_destroy(s);
            opj_destroy_codec(codec);
        }
    }
}

#[test]
fn strict_mode_rejects_corrupt_packet_and_lenient_tolerates() {
    // SAFETY: `encode_big_tiled` uses valid OpenJPEG API calls.
    let mut bytes = unsafe { encode_big_tiled(CODEC_J2K, true) };
    // Truncate inside the first tile's packet stream so packet reading hits EOF mid-tile.
    let sod = bytes.windows(2).position(|w| w == [0xFF, 0x93]).unwrap();
    bytes.truncate(sod + 20);

    let run = |strict: i32| -> i32 {
        let mut mem = Mem {
            data: bytes.clone(),
            at: 0,
        };
        // SAFETY: valid OpenJPEG API calls on local structs.
        unsafe {
            let codec = opj_create_decompress(CODEC_J2K);
            let mut p = MaybeUninit::<DParameters>::uninit();
            opj_set_default_decoder_parameters(p.as_mut_ptr());
            assert_eq!(opj_setup_decoder(codec, p.as_mut_ptr()), 1);
            assert_eq!(opj_decoder_set_strict_mode(codec, strict), 1);
            let s = opj_stream_create(1 << 16, 1);
            opj_stream_set_read_function(s, Some(read));
            opj_stream_set_user_data(s, (&mut mem as *mut Mem).cast(), None);
            let mut image: *mut Image = ptr::null_mut();
            let ok = if opj_read_header(s, codec, &mut image) == 1 {
                opj_decode(codec, s, image)
            } else {
                0
            };
            opj_image_destroy(image);
            opj_stream_destroy(s);
            opj_destroy_codec(codec);
            ok
        }
    };
    assert_eq!(run(1), 0, "strict mode must reject damaged packet");
    assert_eq!(run(0), 1, "lenient mode must recover");
}

#[test]
fn concurrent_host_threads_decode_with_opj_set_threads() {
    // SAFETY: `encode_big_tiled` uses valid OpenJPEG API calls.
    let bytes = std::sync::Arc::new(unsafe { encode_big_tiled(CODEC_JP2, true) });
    let mut handles = Vec::new();
    for _ in 0..8 {
        let bytes = bytes.clone();
        handles.push(std::thread::spawn(move || {
            let mut mem = Mem {
                data: (*bytes).clone(),
                at: 0,
            };
            // SAFETY: each worker owns its independent OpenJPEG decoder and image.
            unsafe {
                let codec = opj_create_decompress(CODEC_JP2);
                assert_eq!(opj_codec_set_threads(codec, 8), 1);
                let mut p = MaybeUninit::<DParameters>::uninit();
                opj_set_default_decoder_parameters(p.as_mut_ptr());
                assert_eq!(opj_setup_decoder(codec, p.as_mut_ptr()), 1);
                let s = opj_stream_create(1 << 16, 1);
                opj_stream_set_read_function(s, Some(read));
                opj_stream_set_user_data(s, (&mut mem as *mut Mem).cast(), None);
                let mut image: *mut Image = ptr::null_mut();
                assert_eq!(opj_read_header(s, codec, &mut image), 1);
                assert_eq!(opj_decode(codec, s, image), 1);
                let comp0 = &*(*image).comps;
                let data = std::slice::from_raw_parts(comp0.data, 256 * 256);
                assert_eq!(
                    data[0],
                    ((0u32.wrapping_mul(37) ^ 0u32.wrapping_mul(53)) & 255) as i32
                );
                assert_eq!(
                    data[256 * 255 + 255],
                    ((255u32.wrapping_mul(37) ^ 255u32.wrapping_mul(53) ^ (255 * 255 / 11))
                        & 255) as i32
                );
                opj_image_destroy(image);
                opj_stream_destroy(s);
                opj_destroy_codec(codec);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

