#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(doc) = excalibur::Document::parse(data) {
        let cs = &doc.codestream;
        let _ = cs.siz.tile_count();
        for c in 0..cs.siz.components.len() {
            let _ = cs.coding_for(cs.tile_parts.first().map(|p| p.tile), c as u16);
            let _ = (cs.siz.component_width(c), cs.siz.component_height(c));
        }
        let s = &cs.siz;
        let tile = s.tile_width.min(s.width) as u64 * s.tile_height.min(s.height) as u64;
        if tile * s.components.len() as u64 > 1 << 20 {
            return;
        }
        for t in 0..cs.siz.tile_count().min(4) as u32 {
            let _ = excalibur::decode::t2::read_tile(cs, doc.codestream_bytes(data), t);
        }
    }
});
