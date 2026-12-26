#![no_main]
use excalibur::Document;
use excalibur::api::{Output, Region, View};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let [reduce, layers, x, y, w, h, out, file @ ..] = data else {
        return;
    };
    let Ok(mut doc) = Document::parse_main_header(file) else {
        return;
    };
    let info = doc.info();
    if info.width as u64 * info.height as u64 * info.components.len() as u64 > 1 << 20 {
        return;
    }
    let view = View {
        reduce: (reduce % 8) as u32,
        layers: (*layers != 0).then_some(*layers as u16),
        region: (out & 1 != 0).then(|| Region {
            x: *x as u32 * 4,
            y: *y as u32 * 4,
            width: *w as u32 * 4,
            height: *h as u32 * 4,
        }),
    };
    if doc.walk_view(file, &view).is_err() {
        return;
    }
    let output = Output {
        components: (out & 2 != 0).then(|| vec![(out >> 4) as usize % 4]),
        bits: if out & 4 != 0 { 16 } else { 8 },
        interleaved: out & 8 != 0,
        colour: out & 0x80 != 0,
    };
    let _ = doc.pixels(file, &view, &output);
});
