#[path = "common/boxes.rs"]
mod boxes;

use boxes::{boxed, jpx, repeated};
use excalibur::decode::{Component, Image};
use excalibur::encode::{self, Options};
use excalibur::{Document, Error, io};

static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn allocations_over_the_memory_limit_are_errors() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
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
    excalibur::set_memory_limit(1 << 10);
    assert!(matches!(doc.decode(&file), Err(Error::Memory { .. })));
    assert!(matches!(doc.render(&file), Err(Error::Memory { .. })));
    assert!(matches!(
        io::write("out.tif", &raster, Default::default()),
        Err(Error::Memory { .. })
    ));
    excalibur::set_memory_limit(u64::MAX);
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
    excalibur::set_memory_limit(96 << 10);
    assert!(matches!(stripes(), Err(Error::Memory { .. })));
    excalibur::set_memory_limit(u64::MAX);
    assert!(stripes().is_ok());
}

fn refused_over<T>(bytes: u64, run: impl Fn() -> excalibur::Result<T>) -> bool {
    excalibur::set_memory_limit(bytes);
    let limited = run();
    excalibur::set_memory_limit(u64::MAX);
    matches!(limited, Err(Error::Memory { .. })) && run().is_ok()
}

fn grey_codestream() -> Vec<u8> {
    let image = Image {
        components: vec![Component {
            width: 256,
            height: 256,
            precision: 8,
            signed: false,
            data: vec![9; 1 << 16],
        }],
    };
    encode::encode(&image, &Options::default()).unwrap()
}

#[test]
fn repeated_headers_count_towards_the_memory_limit() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    for child in [b"jpch", b"jplh"] {
        let mut rest = boxed(b"jp2c", &grey_codestream());
        rest.extend(repeated(1 << 18, &boxed(child, &[])));
        let file = jpx(&[], &rest);
        assert!(refused_over(8 << 20, || Document::parse(&file)));
    }
}

#[test]
fn overlapping_fragments_count_towards_the_memory_limit() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let codestream = grey_codestream();
    let start = jpx(&[], &boxed(b"mdat", &[])).len() as u64;
    let mut rest = boxed(b"mdat", &[codestream.clone(), vec![0; 1 << 16]].concat());
    let mut list = 201u16.to_be_bytes().to_vec();
    let whole = (start, codestream.len() as u32);
    let padding = (start + codestream.len() as u64, 1 << 16);
    for (offset, length) in std::iter::once(whole).chain([padding; 200]) {
        list.extend(offset.to_be_bytes());
        list.extend(length.to_be_bytes());
        list.extend([0, 0]);
    }
    rest.extend(boxed(b"ftbl", &boxed(b"flst", &list)));
    let file = jpx(&[], &rest);
    assert!(refused_over(8 << 20, || Document::parse(&file)));
}

#[test]
fn mapped_channels_count_towards_the_memory_limit() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let header = boxed(b"cmap", &[0; 4 * 100]);
    let file = jpx(&header, &boxed(b"jp2c", &grey_codestream()));
    let doc = Document::parse(&file).unwrap();
    assert!(refused_over(8 << 20, || doc.render(&file)));
}

#[test]
fn registered_codestreams_count_towards_the_memory_limit() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut registration = vec![0, 1, 0, 1];
    registration.extend([0, 0, 1, 1, 0, 0].repeat(100));
    let header = boxed(b"creg", &registration);
    let file = jpx(&header, &boxed(b"jp2c", &grey_codestream()));
    let doc = Document::parse(&file).unwrap();
    assert!(refused_over(8 << 20, || doc.render(&file)));
}
