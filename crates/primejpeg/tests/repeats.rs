#[path = "common/boxes.rs"]
mod boxes;

use boxes::{boxed, jpx, repeated};
use primejpeg::Jp2;

/// A layer header box registering codestreams `numbers`.
fn registered(numbers: &[u16]) -> Vec<u8> {
    let mut body = vec![0, 1, 0, 1];
    for n in numbers {
        body.extend(n.to_be_bytes());
        body.extend([1, 1, 0, 0]);
    }
    boxed(b"jplh", &boxed(b"creg", &body))
}

#[test]
fn repeated_layers_register_the_codestreams_of_their_repetition() {
    // Codestream 0 has a header box of its own and stays the same in every repetition. The
    // first layer is the one of a file without layer boxes at the top level.
    let top = boxed(b"jpch", &[]);
    let two = [boxed(b"jpch", &[]).repeat(2), registered(&[0, 1, 2])].concat();
    let one = [boxed(b"jpch", &[]), registered(&[1]), registered(&[0])].concat();
    let file = jpx(&[], &[top, repeated(2, &two), repeated(3, &one)].concat());
    let layers: Vec<Vec<u16>> = Jp2::parse(&file)
        .unwrap()
        .layers
        .iter()
        .map(|l| l.codestreams(0))
        .collect();
    let want: [&[u16]; 9] = [
        &[0],
        &[0, 1, 2],
        &[0, 3, 4],
        &[5],
        &[0],
        &[6],
        &[0],
        &[7],
        &[0],
    ];
    assert_eq!(layers, want);
}

#[test]
fn a_repetition_past_codestream_65535_is_refused() {
    let children = [boxed(b"jpch", &[]), registered(&[1])].concat();
    let file = |repeats| jpx(&[], &repeated(repeats, &children));
    let last = Jp2::parse(&file(65_535)).unwrap();
    assert_eq!(last.layers[65_535].codestreams(0), [65_535]);
    assert!(Jp2::parse(&file(65_536)).is_err());
}
