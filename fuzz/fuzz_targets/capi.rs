#![no_main]
use libfuzzer_sys::fuzz_target;
use primejpeg_capi::*;
use std::mem::MaybeUninit;
use std::ptr;

// The C library as a C program drives it: open, describe, list markers, size and decode.
fuzz_target!(|data: &[u8]| {
    let [reduce, layers, x, y, w, h, out, file @ ..] = data else {
        return;
    };
    // SAFETY: every pointer is to a live local sized as the library asks, and the document is
    // closed once.
    unsafe {
        let mut doc = ptr::null_mut();
        if pj_open_memory(file.as_ptr(), file.len(), &mut doc) != PJ_OK {
            return;
        }
        let mut info = MaybeUninit::<PjInfo>::zeroed();
        if pj_get_info(doc, info.as_mut_ptr()) == PJ_OK {
            let info = info.assume_init();
            let mut component = MaybeUninit::<PjComponentInfo>::zeroed();
            for i in 0..info.num_components.min(8) {
                pj_get_component(doc, i, component.as_mut_ptr());
            }
            let mut markers = Vec::<PjMarker>::with_capacity(64);
            let mut count = 0;
            pj_get_markers(doc, markers.as_mut_ptr(), 64, &mut count);
            let samples = info.width as u64 * info.height as u64 * info.num_components as u64;
            if samples <= 1 << 20 {
                let mut o = MaybeUninit::<PjDecodeOptions>::zeroed();
                pj_decode_options_default(o.as_mut_ptr());
                let mut o = o.assume_init();
                o.reduce = (reduce % 8) as u32;
                o.max_layers = *layers as u32;
                if out & 1 != 0 {
                    o.region_x = *x as u32 * 4;
                    o.region_y = *y as u32 * 4;
                    o.region_width = *w as u32 * 4;
                    o.region_height = *h as u32 * 4;
                }
                let only = [(out >> 4) as u32 % 4];
                if out & 2 != 0 {
                    o.components = only.as_ptr();
                    o.num_components = 1;
                }
                o.bits = if out & 4 != 0 { 16 } else { 8 };
                o.interleaved = out & 8 != 0;
                o.colour = out & 0x80 != 0;
                let mut image = MaybeUninit::<PjImage>::zeroed();
                let mut bytes = 0;
                if pj_decode_size(doc, &o, image.as_mut_ptr(), &mut bytes) == PJ_OK
                    && bytes <= 1 << 24
                {
                    let mut buf = vec![0u8; bytes];
                    pj_decode(doc, &o, buf.as_mut_ptr(), bytes, image.as_mut_ptr());
                }
            }
        }
        pj_close(doc);
    }
});
