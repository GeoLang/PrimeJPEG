use primejpeg::api;
use primejpeg::decode::Image;
use primejpeg::encode::{self, Options};
use primejpeg::{Document, Threads, with_threads};

fn sample() -> (Vec<u8>, Image) {
    let v: Vec<i32> = (0..300 * 200 * 3).map(|i| (i * 37 + i / 7) % 256).collect();
    let image = api::image_from_samples(300, 200, 3, 8, false, true, &v).unwrap();
    let opts = Options {
        reversible: true,
        ..Options::default()
    };
    let bytes = encode::encode(&image, &opts).unwrap();
    let decoded = Document::parse(&bytes).unwrap().decode(&bytes).unwrap();
    (bytes, decoded)
}

fn decode(bytes: &[u8]) -> Image {
    Document::parse(bytes).unwrap().decode(bytes).unwrap()
}

#[test]
fn every_mode_decodes_the_same() {
    let (bytes, want) = sample();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for t in [
        Threads::Shared,
        Threads::Count(2),
        Threads::Pool(&pool),
        Threads::Serial,
    ] {
        assert_eq!(with_threads(t, || decode(&bytes)), want, "{t:?}");
    }
}

#[test]
fn serial_runs_on_the_calling_thread() {
    let (bytes, want) = sample();
    let id = std::thread::current().id();
    let (got, here, n) = with_threads(Threads::Serial, || {
        (
            decode(&bytes),
            std::thread::current().id(),
            rayon::current_num_threads(),
        )
    });
    assert_eq!((got, here, n), (want.clone(), id, 1));
    assert_eq!(decode(&bytes), want);
}

#[test]
fn nested_use_in_a_busy_caller_pool_finishes() {
    let (bytes, want) = sample();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let got: Vec<Image> = pool.install(|| {
        use rayon::prelude::*;
        (0..8)
            .into_par_iter()
            .map(|i| match i % 3 {
                0 => decode(&bytes),
                1 => with_threads(Threads::Serial, || decode(&bytes)),
                _ => with_threads(Threads::Count(2), || decode(&bytes)),
            })
            .collect()
    });
    assert!(got.iter().all(|g| *g == want));
}
