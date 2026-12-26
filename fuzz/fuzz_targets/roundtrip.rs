#![no_main]
use excalibur::Document;
use excalibur::codestream::{BlockStyle, Progression};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Options};
use libfuzzer_sys::fuzz_target;

const ORDERS: [Progression; 5] = [
    Progression::Lrcp,
    Progression::Rlcp,
    Progression::Rpcl,
    Progression::Pcrl,
    Progression::Cprl,
];

fuzz_target!(|data: &[u8]| {
    let [w, h, comps, depth, coding, tiles, samples @ ..] = data else {
        return;
    };
    let (w, h) = (1 + *w as u32 % 48, 1 + *h as u32 % 48);
    let precision = 1 + depth % 16;
    let signed = depth & 0x80 != 0;
    let n = (w * h) as usize;
    let components = (0..1 + comps % 4)
        .map(|c| Component {
            width: w,
            height: h,
            precision,
            signed,
            data: (0..n)
                .map(|i| {
                    let b = samples.get(i + c as usize * n).copied().unwrap_or(i as u8) as i32;
                    let v = (b * 257) & ((1 << precision) - 1);
                    if signed {
                        v - (1 << (precision - 1))
                    } else {
                        v
                    }
                })
                .collect(),
        })
        .collect();
    let image = Image { components };
    let o = Options {
        levels: coding % 6,
        block: (2 + (coding >> 3) % 5, 2 + (tiles >> 5) % 5),
        progression: ORDERS[(tiles % 5) as usize],
        modes: BlockStyle(if coding & 0x80 != 0 {
            0x40
        } else {
            (coding >> 1) & 0x3F
        }),
        tile_size: (tiles & 8 != 0).then_some((8 + w / 2, 8 + h / 2)),
        threads: Some(1),
        ..Options::default()
    };
    let Ok(cs) = encode::encode(&image, &o) else {
        return;
    };
    let doc = Document::parse(&cs).expect("encoder output parses");
    assert_eq!(doc.decode(&cs).expect("encoder output decodes"), image);
});
