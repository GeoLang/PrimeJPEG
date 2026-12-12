#![no_main]
use libfuzzer_sys::fuzz_target;
use openjp2::*;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr;

struct Mem<'a> {
    data: &'a [u8],
    at: usize,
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

// The OpenJPEG library as `opj_decompress` drives it: a stream, the header, an area, a decode.
fuzz_target!(|data: &[u8]| {
    let [reduce, layers, x, y, w, h, out, file @ ..] = data else {
        return;
    };
    let format = if file.starts_with(&[0, 0, 0, 12, b'j', b'P']) {
        CODEC_JP2
    } else {
        CODEC_J2K
    };
    let mut input = Mem { data: file, at: 0 };
    // SAFETY: the API is used as its header describes; every pointer is to a live local or comes
    // from the library, and each handle is destroyed once.
    unsafe {
        let codec = opj_create_decompress(format);
        let mut p = MaybeUninit::<DParameters>::uninit();
        opj_set_default_decoder_parameters(p.as_mut_ptr());
        (*p.as_mut_ptr()).cp_reduce = (reduce % 8) as u32;
        (*p.as_mut_ptr()).cp_layer = *layers as u32;
        opj_setup_decoder(codec, p.as_mut_ptr());
        let s = opj_stream_create(1 << 16, 1);
        opj_stream_set_read_function(s, Some(read));
        opj_stream_set_user_data(s, (&mut input as *mut Mem).cast(), None);
        opj_stream_set_user_data_length(s, file.len() as u64);
        let mut image: *mut Image = ptr::null_mut();
        if opj_read_header(s, codec, &mut image) == 1 && !image.is_null() {
            let i = &*image;
            let samples = i.x1.saturating_sub(i.x0) as u64
                * i.y1.saturating_sub(i.y0) as u64
                * i.numcomps as u64;
            if samples <= 1 << 20 {
                if out & 1 != 0 {
                    let (x, y, w, h) = (*x as i32 * 4, *y as i32 * 4, *w as i32 * 4, *h as i32 * 4);
                    opj_set_decode_area(codec, image, x, y, x + w, y + h);
                }
                opj_decode(codec, s, image);
                opj_end_decompress(codec, s);
            }
        }
        opj_image_destroy(image);
        opj_stream_destroy(s);
        opj_destroy_codec(codec);
    }
});
