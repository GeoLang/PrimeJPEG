#[path = "common/rng.rs"]
mod rng;

use excalibur::Document;
use excalibur::codestream::{BlockStyle, Progression};
use excalibur::decode::Image;
use excalibur::encode::{self, Options, Packed, TilePartSplit};
use rng::Rng;

const ORDERS: [Progression; 5] = [
    Progression::Lrcp,
    Progression::Rlcp,
    Progression::Rpcl,
    Progression::Pcrl,
    Progression::Cprl,
];

const SPLITS: [Option<TilePartSplit>; 4] = [
    None,
    Some(TilePartSplit::Resolution),
    Some(TilePartSplit::Layer),
    Some(TilePartSplit::Component),
];

fn decode(cs: &[u8]) -> Image {
    Document::parse(cs).unwrap().decode(cs).unwrap()
}

fn too_many_parts(e: &excalibur::Error) -> bool {
    e.to_string().ends_with("tile-parts")
}

fn encode(image: &Image, o: &Options) -> Option<Vec<u8>> {
    match encode::encode(image, o) {
        Err(e) if too_many_parts(&e) => None,
        r => Some(r.unwrap_or_else(|e| panic!("{e}\n{o:?}"))),
    }
}

fn random_image(rng: &mut Rng) -> Image {
    let (w, h) = (rng.range(1, 48), rng.range(1, 48));
    let comps = rng.range(1, 5) as usize;
    let precision = if rng.chance(8) {
        rng.range(17, 24)
    } else {
        rng.range(1, 16)
    } as u8;
    let signed = rng.chance(3);
    rng.image(w, h, comps, precision, signed)
}

fn random_options(rng: &mut Rng) -> Options {
    let levels = rng.range(0, 5) as u8;
    let xcb = rng.range(2, 6) as u8;
    let ycb = rng.range(2, 6) as u8;
    let ht = false;
    Options {
        levels,
        block: (xcb, ycb),
        precincts: if rng.chance(2) {
            (0..=levels)
                .map(|_| (rng.range(2, 7) as u8, rng.range(2, 7) as u8))
                .collect()
        } else {
            Vec::new()
        },
        tile_size: rng.chance(2).then(|| (rng.range(5, 40), rng.range(5, 40))),
        progression: ORDERS[rng.below(5) as usize],
        modes: BlockStyle(if ht {
            0x40 | (rng.below(2) as u8 * 0x08)
        } else {
            rng.below(0x40) as u8
        }),
        sop: rng.chance(3),
        eph: rng.chance(3),
        tlm: rng.chance(3),
        plt: rng.chance(3),
        tile_parts: SPLITS[rng.below(4) as usize],
        packed: [None, Some(Packed::Main), Some(Packed::Tile)][rng.below(3) as usize],
        threads: Some(1),
        ..Options::default()
    }
}

#[test]
fn lossless_round_trips_bit_exact_across_random_settings() {
    let mut rng = Rng::new(0x5EED);
    for case in 0..1000 {
        let image = random_image(&mut rng);
        let o = random_options(&mut rng);
        let Some(cs) = encode(&image, &o) else {
            continue;
        };
        assert_eq!(decode(&cs), image, "case {case}\n{o:?}");
    }
}

#[test]
fn reduced_decodes_keep_lower_resolutions_consistent() {
    let mut rng = Rng::new(0x12ED);
    for case in 0..150 {
        let image = random_image(&mut rng);
        let o = Options {
            levels: rng.range(1, 4) as u8,
            ..random_options(&mut rng)
        };
        let Some(cs) = encode(&image, &o) else {
            continue;
        };
        let doc = Document::parse(&cs).unwrap();
        for reduce in 0..=o.levels as u32 {
            let r = doc.decode_reduced(&cs, reduce).unwrap();
            for (c, full) in r.components.iter().zip(&image.components) {
                assert_eq!(c.width, full.width.div_ceil(1 << reduce), "case {case}");
                assert_eq!(c.height, full.height.div_ceil(1 << reduce), "case {case}");
            }
        }
    }
}
