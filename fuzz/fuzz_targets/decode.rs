#![no_main]
use libfuzzer_sys::fuzz_target;
use primejpeg::Document;

fuzz_target!(|data: &[u8]| {
    let Ok(doc) = Document::parse(data) else {
        return;
    };
    let siz = &doc.codestream.siz;
    let samples: u64 = (0..siz.components.len())
        .map(|c| siz.component_width(c) as u64 * siz.component_height(c) as u64)
        .sum();
    // Tiles are bounded too: components sampled coarsely leave room for hundreds of thousands,
    // each a few allocations that the sanitizer makes slow.
    if samples > 1 << 22 || siz.tile_count() > 1 << 16 {
        return;
    }
    let _ = doc.decode(data);
    let _ = doc.decode_reduced(data, 1);
});
