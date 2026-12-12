#![no_main]
use libfuzzer_sys::fuzz_target;
use primejpeg::Document;

fuzz_target!(|data: &[u8]| {
    let Ok(doc) = Document::parse(data) else {
        return;
    };
    let siz = &doc.codestream.siz;
    if siz.width as u64 * siz.height as u64 * siz.components.len() as u64 > 1 << 22 {
        return;
    }
    let _ = doc.render(data);
    let _ = doc.render_native(data);
});
