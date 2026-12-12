use primejpeg::decode::{Component, Image};
use primejpeg::encode::{self, Layer, Options};
use primejpeg::{Codestream, Document};

const SIDE: u32 = 64;
const TILE: u32 = 32;

type Damage<'a> = Box<dyn Fn(&mut Vec<u8>) + 'a>;

fn tiled() -> Vec<u8> {
    let image = Image {
        components: vec![Component {
            width: SIDE,
            height: SIDE,
            precision: 8,
            signed: false,
            data: (0..SIDE * SIDE).map(|i| ((i * 7) % 251) as i32).collect(),
        }],
    };
    let opts = Options {
        tile_size: Some((TILE, TILE)),
        layers: vec![Layer::Fraction(0.3), Layer::All],
        ..Options::default()
    };
    encode::encode(&image, &opts).unwrap()
}

fn tile(image: &Image, t: u32) -> Vec<i32> {
    let (tx, ty) = (t % (SIDE / TILE) * TILE, t / (SIDE / TILE) * TILE);
    let c = &image.components[0];
    (ty..ty + TILE)
        .flat_map(|y| (tx..tx + TILE).map(move |x| c.data[(y * SIDE + x) as usize]))
        .collect()
}

#[test]
fn damaged_codestreams_decode_the_undamaged_tiles() {
    let clean = tiled();
    let reference = Document::parse(&clean).unwrap().decode(&clean).unwrap();
    let parts = Codestream::parse(&clean).unwrap().tile_parts;
    let (sot2, last) = (parts[2].offset, parts[3].data.clone());
    let cases: [(&str, Damage, &[u32]); 3] = [
        (
            "truncated",
            Box::new(|f| f.truncate(last.start + last.len() / 2)),
            &[0, 1, 2],
        ),
        (
            "garbage for an SOT",
            Box::new(|f| f[sot2..sot2 + 2].copy_from_slice(&[0x12, 0x34])),
            &[0, 1, 3],
        ),
        (
            "corrupt packet headers",
            Box::new(|f| f[last.clone()].fill(0xFF)),
            &[0, 1, 2],
        ),
    ];
    for (what, damage, intact) in cases {
        let mut file = clean.clone();
        damage(&mut file);
        let strict = Document::parse_strict(&file).and_then(|d| d.decode(&file));
        assert!(strict.is_err(), "{what}: strict decode succeeded");
        let doc = Document::parse(&file).unwrap();
        let image = doc.decode(&file).unwrap();
        assert!(!doc.warnings(&file).is_empty(), "{what}: no warnings");
        assert_eq!(doc.render(&file).unwrap().warnings, doc.warnings(&file));
        for &t in intact {
            assert_eq!(tile(&image, t), tile(&reference, t), "{what}: tile {t}");
        }
    }
}

#[test]
fn a_codestream_cut_after_its_main_header_is_a_picture_of_no_tiles() {
    let clean = tiled();
    let cut = &clean[..Codestream::parse(&clean).unwrap().tile_parts[0].offset];
    let doc = Document::parse(cut).unwrap();
    assert!(!doc.codestream.warnings.is_empty());
    let image = doc.decode(cut).unwrap();
    let c = &image.components[0];
    assert_eq!((c.width, c.height), (SIDE, SIDE));
    assert!(c.data.iter().all(|&v| v == c.data[0]));
    assert!(Document::parse_strict(cut).is_err());
    // Without a COD or a QCD there is no picture to speak of.
    let qcd = clean.windows(2).position(|w| w == [0xFF, 0x5C]).unwrap();
    assert!(Document::parse(&clean[..qcd]).is_err());
}
