use primejpeg::decode::{Component, Image};
use primejpeg::encode::{self, Options};
use primejpeg::{Document, Error, io};

#[test]
fn allocations_over_the_memory_limit_are_errors() {
    let image = Image {
        components: vec![Component {
            width: 64,
            height: 64,
            precision: 8,
            signed: false,
            data: (0..4096).map(|i| i % 251).collect(),
        }],
    };
    let file = encode::encode_jp2(&image, &Options::default()).unwrap();
    let doc = Document::parse(&file).unwrap();
    let raster = io::from_rendered(&doc, &file, doc.render(&file).unwrap()).unwrap();
    primejpeg::set_memory_limit(1 << 10);
    assert!(matches!(doc.decode(&file), Err(Error::Memory { .. })));
    assert!(matches!(doc.render(&file), Err(Error::Memory { .. })));
    assert!(matches!(
        io::write("out.tif", &raster, Default::default()),
        Err(Error::Memory { .. })
    ));
    primejpeg::set_memory_limit(u64::MAX);
    assert_eq!(doc.decode(&file).unwrap(), image);

    // A picture decoded in stripes: its rows of output fit the limit, the band rows and the
    // rings of the levels that worker threads would make for it do not.
    let wide = Image {
        components: vec![Component {
            width: 1 << 14,
            height: 1,
            precision: 8,
            signed: false,
            data: (0..1 << 14).map(|i| i % 251).collect(),
        }],
    };
    let file = encode::encode(&wide, &Options::default()).unwrap();
    let doc = Document::parse(&file).unwrap();
    let stripes = || doc.decode_view_stripes(&file, &Default::default(), &mut |_| Ok(()));
    primejpeg::set_memory_limit(96 << 10);
    assert!(matches!(stripes(), Err(Error::Memory { .. })));
    primejpeg::set_memory_limit(u64::MAX);
    assert!(stripes().is_ok());
}
