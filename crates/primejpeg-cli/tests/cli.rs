use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_primejpeg");
const ORDERS: [&str; 5] = ["LRCP", "RLCP", "RPCL", "PCRL", "CPRL"];

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "primejpeg-cli-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }

    fn write(&self, name: &str, bytes: &[u8]) -> String {
        let p = self.path(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.path(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN).args(args).output().unwrap()
}

fn ok(args: &[&str]) -> String {
    let out = run(args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn fails(args: &[&str], code: i32) -> String {
    let out = run(args);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(code), "{args:?}: {err}");
    let prefix = if code == 64 { "usage:" } else { "primejpeg: " };
    assert!(err.starts_with(prefix), "{args:?}: {err}");
    err
}

fn noise(n: usize, max: u32, mut seed: u64) -> Vec<u32> {
    seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let smooth = (i as u64 * 7 % (max as u64 + 1)) as u32;
            if seed.is_multiple_of(4) {
                (seed >> 20) as u32 % (max + 1)
            } else {
                smooth
            }
        })
        .collect()
}

fn pnm(w: u32, h: u32, channels: usize, max: u32, seed: u64) -> Vec<u8> {
    let magic = if channels == 3 { "P6" } else { "P5" };
    let mut v = format!("{magic}\n{w} {h}\n{max}\n").into_bytes();
    for s in noise((w * h) as usize * channels, max, seed) {
        if max > 255 {
            v.extend((s as u16).to_be_bytes());
        } else {
            v.push(s as u8);
        }
    }
    v
}

fn pgx(w: u32, h: u32, precision: u8, signed: bool, seed: u64) -> Vec<u8> {
    let sign = if signed { '-' } else { '+' };
    let mut v = format!("PG ML {sign}{precision} {w} {h}\n").into_bytes();
    let bytes = if precision <= 8 { 1 } else { 2 };
    let max = (1u32 << precision) - 1;
    let half = if signed { 1i32 << (precision - 1) } else { 0 };
    for s in noise((w * h) as usize, max, seed) {
        let s = s as i32 - half;
        v.extend_from_slice(&s.to_be_bytes()[4 - bytes..]);
    }
    v
}

fn yuv420(w: usize, h: usize, frames: usize, seed: u64) -> Vec<u8> {
    let n = frames * (w * h + 2 * w.div_ceil(2) * h.div_ceil(2));
    noise(n, 255, seed).into_iter().map(|s| s as u8).collect()
}

fn header(pnm: &[u8]) -> String {
    let text = String::from_utf8_lossy(&pnm[..pnm.len().min(24)]).into_owned();
    text.split_whitespace()
        .take(4)
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn version_and_usage() {
    let v = ok(&["--version"]);
    assert_eq!(v.trim(), format!("primejpeg {}", env!("CARGO_PKG_VERSION")));
    assert_eq!(ok(&["-V"]), v);
    for args in [
        &[][..],
        &["help"],
        &["info"],
        &["info", "a", "b"],
        &["decode", "a"],
        &["encode", "a"],
        &["--version", "x"],
    ] {
        fails(args, 64);
    }
}

#[test]
fn failed_encodes_leave_no_file() {
    let s = Scratch::new();
    let src = s.write("in.ppm", &pnm(40, 30, 3, 255, 7));
    for out in ["out.j2c", "out.jp2"] {
        let out = s.path(out);
        fails(&["encode", &src, &out, "--poc", "0,0,1,1,1,LRCP"], 1);
        assert!(!std::path::Path::new(&out).exists(), "{out}");
    }
}

#[test]
fn lossless_encode_round_trips_bit_exact() {
    let s = Scratch::new();
    let images = [
        ("one.pgm", pnm(1, 1, 1, 255, 1)),
        ("one.ppm", pnm(1, 1, 3, 255, 2)),
        ("odd.ppm", pnm(37, 23, 3, 255, 3)),
        ("deep.pgm", pnm(29, 31, 1, 65535, 4)),
        ("twelve.ppm", pnm(18, 9, 3, 4095, 5)),
        ("two.pgm", pnm(70, 50, 1, 3, 6)),
    ];
    let orders: Vec<[&str; 4]> = ORDERS
        .iter()
        .map(|o| ["--order", o, "--precincts", "32x32,16x16"])
        .collect();
    let mut cases: Vec<&[&str]> = orders.iter().map(|o| &o[..]).collect();
    cases.extend([
        &[][..],
        &["--lossless", "--threads", "3"],
        &["--tiles", "16x8"],
        &["--tiles", "16x8", "--tile-origin", "3,2", "--origin", "5,4"],
        &["--blocks", "16x8", "--levels", "2"],
        &["--levels", "0"],
        &["--modes", "BYPASS,RESET,RESTART,CAUSAL,ERTERM,SEGMARK"],
        &["--sop", "--eph", "--tlm", "--plt"],
        &["--tile-parts", "R", "--tiles", "16x16"],
        &["--tile-parts", "L", "--layers", "3"],
        &["--tile-parts", "C"],
        &["--ppm"],
        &["--ppt", "--tiles", "16x16"],
        &["--layers", "4", "--spacing", "slope"],
        &["--no-mct", "--guard", "3"],
        &["--comment", "hello"],
        &["--poc", "0,0,1,6,4,CPRL"],
        &["--poc", "t0:0,0,1,6,4,RLCP", "--tiles", "16x16"],
        &["--set", "c0:blocks=16x16:levels=3"],
        &["--set", "t0:order=RPCL:modes=CAUSAL", "--tiles", "16x16"],
    ]);
    for (k, opts) in cases.iter().enumerate() {
        for (name, bytes) in &images {
            let input = s.write(name, bytes);
            let ext = ["j2k", "jp2", "j2c"][k % 3];
            let coded = s.path(&format!("c.{ext}"));
            let back = s.path(&format!("back.{}", &name[name.len() - 3..]));
            let mut args = vec!["encode", &input, &coded];
            args.extend_from_slice(opts);
            ok(&args);
            ok(&["decode", &coded, &back]);
            assert!(std::fs::read(&back).unwrap() == *bytes, "{name} {opts:?}");
        }
    }
}

#[test]
fn pgx_components_round_trip_bit_exact() {
    let s = Scratch::new();
    for (precision, signed, sizes, opts) in [
        (8, false, &[(13, 7)][..], &[][..]),
        (12, true, &[(13, 7)], &[]),
        (16, false, &[(13, 7); 5], &[]),
        (
            8,
            false,
            &[(13, 7), (7, 4), (7, 4)],
            &["--subsampling", "1x1,2x2,2x2"],
        ),
        (8, false, &[(13, 7), (7, 7), (7, 7)], &[]),
    ] {
        let inputs: Vec<String> = sizes
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| {
                s.write(
                    &format!("in{i}.pgx"),
                    &pgx(w, h, precision, signed, i as u64),
                )
            })
            .collect();
        let joined = inputs.join(",");
        let coded = s.path("c.j2k");
        let mut args = vec!["encode", &joined, &coded];
        args.extend_from_slice(opts);
        ok(&args);
        let info = ok(&["info", &coded]);
        assert_eq!(info.matches("\ncomponent ").count(), sizes.len(), "{info}");
        ok(&["decode", &coded, &s.path("out.pgx")]);
        for (i, input) in inputs.iter().enumerate() {
            let out = if sizes.len() == 1 {
                "out.pgx".to_string()
            } else {
                format!("out_{i}.pgx")
            };
            assert!(
                s.read(&out) == std::fs::read(input).unwrap(),
                "{precision} {opts:?}"
            );
        }
    }
}

#[test]
fn decoded_formats_encode_back_to_the_same_image() {
    let s = Scratch::new();
    for (name, bytes, bits) in [
        ("rgb.ppm", pnm(37, 23, 3, 255, 7), "8"),
        ("deep.pgm", pnm(21, 11, 1, 65535, 8), "16"),
    ] {
        let input = s.write(name, &bytes);
        let coded = s.path("src.j2k");
        ok(&["encode", &input, &coded]);
        let back = s.path(&format!("back.{}", &name[4..]));
        for (out, flags) in [
            ("a.tif", &[][..]),
            ("b.tiff", &["--deflate"]),
            ("c.tif", &["--bigtiff", "--threads", "2"]),
            ("d.btf", &[]),
            ("e.png", &[]),
            ("h.bmp", &[]),
            ("i.tga", &[]),
            ("j.pam", &[]),
            ("k.pfm", &[]),
        ] {
            if bits == "16" && (out.ends_with("bmp") || out.ends_with("tga")) {
                continue;
            }
            let float = ["--float-range", "0,1", "--float-bits", bits];
            let path = s.path(out);
            let mut args = vec!["decode", &coded, &path];
            args.extend_from_slice(flags);
            ok(&args);
            let again = s.path("again.j2k");
            let mut args = vec!["encode", &path, &again];
            if out.ends_with("exr") || out.ends_with("pfm") {
                args.extend_from_slice(&float);
            }
            ok(&args);
            ok(&["decode", &again, &back]);
            assert!(std::fs::read(&back).unwrap() == bytes, "{name} via {out}");
        }
    }
}

#[test]
fn raw_yuv_round_trips_bit_exact() {
    let s = Scratch::new();
    for (pix, w, h, bytes) in [
        ("yuv420p", 17, 9, yuv420(17, 9, 1, 1)),
        ("gray", 8, 4, yuv420(8, 4, 1, 2)[..32].to_vec()),
        ("yuv444p", 4, 4, yuv420(8, 6, 1, 3)[..48].to_vec()),
    ] {
        let input = s.write("in.yuv", &bytes);
        let size = format!("{w}x{h}");
        let coded = s.path("c.j2k");
        let back = s.path("back.yuv");
        ok(&["encode", &input, &coded, "--size", &size, "--pix", pix]);
        ok(&["decode", &coded, &back]);
        assert!(std::fs::read(&back).unwrap() == bytes, "{pix}");
    }
}

#[test]
fn lossy_encodes_decode_and_respect_rates() {
    let s = Scratch::new();
    let bytes = pnm(96, 64, 3, 255, 9);
    let input = s.write("in.ppm", &bytes);
    for opts in [
        &["--rate", "1"][..],
        &["--rate", "0.5,1,2"],
        &["--rate", "1", "--layers", "4"],
        &["--rate", "0.25,2", "--layers", "5", "--spacing", "slope"],
        &["--irreversible"],
        &["--irreversible", "--step", "0.01", "--derived"],
        &["--quality", "40"],
        &["--quality", "80", "--visual"],
        &["--slope", "50000,30000"],
        &[
            "--roi",
            "rect:2,2,10,10",
            "--roi",
            "ellipse:5,5,3,2",
            "--roi-components",
            "0",
        ],
        &["--roi", "rect:0,0,40,40", "--rate", "1"],
    ] {
        let coded = s.path("c.j2k");
        let back = s.path("back.ppm");
        let mut args = vec!["encode", &input, &coded];
        args.extend_from_slice(opts);
        ok(&args);
        if let Some(r) = opts.iter().position(|o| *o == "--rate") {
            let top: f64 = opts[r + 1]
                .split(',')
                .map(|v| v.parse::<f64>().unwrap())
                .fold(0.0, f64::max);
            let len = std::fs::metadata(&coded).unwrap().len() as f64;
            assert!(len <= top * 96.0 * 64.0 / 8.0 + 16.0, "{opts:?}: {len}");
        }
        ok(&["decode", &coded, &back]);
        assert_eq!(
            header(&std::fs::read(&back).unwrap()),
            "P6 96 64 255",
            "{opts:?}"
        );
    }
}

#[test]
fn info_describes_codestreams_and_jp2_boxes() {
    let s = Scratch::new();
    let input = s.write("in.ppm", &pnm(70, 50, 3, 255, 13));
    let j2k = s.path("t.j2k");
    let jp2 = s.path("t.jp2");
    ok(&[
        "encode",
        &input,
        &j2k,
        "--tiles",
        "32x32",
        "--comment",
        "hi",
        "--tlm",
        "--sop",
        "--eph",
    ]);
    ok(&["encode", &input, &jp2]);
    let raw = ok(&["info", &j2k]);
    for want in [
        "file: raw codestream",
        "image: 70x50 at 0,0",
        "tiles: 3x2 grid of 32x32",
        "component 2: 8 bits",
        "comment: hi",
        "main header also has: TLM",
        ", SOP, EPH",
        "tile-parts: 6 across 6 of 6 tiles",
    ] {
        assert!(raw.contains(want), "missing {want:?} in\n{raw}");
    }
    let boxed = ok(&["info", &jp2]);
    for want in [
        "file: JP2 family",
        "'jp2c'",
        "image header: 70x50, 3 components",
    ] {
        assert!(boxed.contains(want), "missing {want:?} in\n{boxed}");
    }
}

#[test]
fn truncated_codestreams_decode_with_a_warning() {
    let s = Scratch::new();
    let ppm = s.write("in.ppm", &pnm(20, 10, 3, 255, 17));
    let good = s.path("good.j2k");
    ok(&["encode", &ppm, &good]);
    let full = std::fs::read(&good).unwrap();
    let cut = s.write("cut.j2k", &full[..full.len() * 2 / 3]);
    let out = run(&["decode", &cut, &s.path("out.ppm")]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("skipped"));
}

#[test]
fn bad_input_and_options_fail_with_a_message() {
    let s = Scratch::new();
    let ppm = s.write("in.ppm", &pnm(20, 10, 3, 255, 17));
    let good = s.path("good.j2k");
    ok(&["encode", &ppm, &good]);
    let full = std::fs::read(&good).unwrap();
    let truncated = s.write("cut.j2k", &full[..full.len() / 3]);
    let garbage = s.write("junk.j2k", b"\xff\x4f\xff\x51not a codestream at all");
    let text = s.write("junk.ppm", b"P6\n20 10\n255\nshort");
    let missing = s.path("missing.j2k");
    let out = s.path("out.ppm");
    let j2k = s.path("o.j2k");
    let yuv = s.write("in.yuv", &[0; 64]);
    let cases: Vec<Vec<&str>> = vec![
        vec!["info", &missing],
        vec!["info", &garbage],
        vec!["decode", &missing, &out],
        vec!["decode", &garbage, &out],
        vec!["decode", &truncated, &out, "--strict"],
        vec!["decode", &good, &out, "--bogus"],
        vec!["decode", &good, &out, "--threads"],
        vec!["decode", &good, &out, "--threads", "many"],
        vec!["encode", &missing, &j2k],
        vec!["encode", &text, &j2k],
        vec!["encode", &good, &j2k],
        vec!["encode", &yuv, &j2k],
        vec!["encode", &ppm, &j2k, "--bogus"],
        vec!["encode", &ppm, &j2k, "--levels"],
        vec!["encode", &ppm, &j2k, "--levels", "x"],
        vec!["encode", &ppm, &j2k, "--order", "XYZW"],
        vec!["encode", &ppm, &j2k, "--blocks", "12x12"],
        vec!["encode", &ppm, &j2k, "--blocks", "16"],
        vec!["encode", &ppm, &j2k, "--rate", "abc"],
        vec!["encode", &ppm, &j2k, "--modes", "FAST"],
        vec!["encode", &ppm, &j2k, "--tile-parts", "Q"],
        vec!["encode", &ppm, &j2k, "--spacing", "even"],
        vec!["encode", &ppm, &j2k, "--set", "z9:levels=2"],
        vec!["encode", &ppm, &j2k, "--set", "c0:speed=2"],
        vec!["encode", &ppm, &j2k, "--set", "c0:order=LRCP"],
        vec!["encode", &ppm, &j2k, "--poc", "0,0,1"],
        vec!["encode", &ppm, &j2k, "--roi", "circle:1,2,3,4"],
        vec!["encode", &ppm, &j2k, "--roi", "rect:1,2,-3,4"],
        vec!["encode", &ppm, &j2k, "--profile", "cinema3k"],
        vec!["encode", &ppm, &j2k, "--profile", "cinema2k"],
        vec!["encode", &ppm, &j2k, "--float-range", "1"],
    ];
    for args in &cases {
        fails(args, 1);
    }
}

#[test]
fn part2_options_round_trip_bit_exact() {
    let s = Scratch::new();
    let bytes = pnm(45, 31, 3, 255, 21);
    let input = s.write("in.ppm", &bytes);
    let lifting = s.write("lift.csv", b"1,-1,1\n0,2,1\n1,1,0\n0,0,-1\n");
    let atk = s.write("k.atk", b"reversible\n2 2 1\n1 1 -1\n");
    let table: String = (0..256).rev().map(|v| format!("{v}\n")).collect();
    let lut = s.write("lut.txt", table.as_bytes());
    let mct = format!("matrix:{lifting}");
    let nlt = format!("lut:{lut}");
    let back = s.path("back.ppm");
    let coded = s.path("c.jpx");
    for opts in [
        &["--mct", "dependency"][..],
        &["--mct", "dwt:2", "--mct-components", "2,0,1"],
        &["--mct", &mct],
        &["--nlt", &nlt],
        &["--dco", "1,-200,300"],
        &["--atk", &atk, "--levels", "3"],
        &["--splits", "B,H,V,H"],
        &["--modes", "BYPASS_E1|BYPASS_E2,CAUSAL"],
        &["--mct", "dependency", "--splits", "V,B", "--tiles", "16x16"],
    ] {
        let mut args = vec!["encode", &input, &coded];
        args.extend_from_slice(opts);
        ok(&args);
        assert!(ok(&["info", &coded]).contains("Part 2"), "{opts:?}");
        ok(&["decode", &coded, &back]);
        assert!(std::fs::read(&back).unwrap() == bytes, "{opts:?}");
    }
}

#[test]
fn rate_targets_shape_the_layers() {
    let s = Scratch::new();
    let input = s.write("in.ppm", &pnm(64, 48, 3, 255, 22));
    let coded = s.path("c.j2k");
    for opts in [
        &["--psnr", "30,38", "--rate-tolerance", "5"][..],
        &["--ratio", "20,5"],
        &["--target-bits", "6"],
    ] {
        let mut args = vec!["encode", &input, &coded];
        args.extend_from_slice(opts);
        ok(&args);
        ok(&["decode", &coded, &s.path("out.ppm")]);
    }
    let raw = 64 * 48 * 3;
    ok(&["encode", &input, &coded, "--ratio", "10"]);
    let size = std::fs::metadata(&coded).unwrap().len();
    assert!(size <= raw / 10, "{size}");
}

fn crop(
    bytes: &[u8],
    (w, h): (usize, usize),
    (x0, y0, cw, ch): (usize, usize, usize, usize),
) -> Vec<u8> {
    let head = bytes.len() - w * h * 3;
    let mut out = format!("P6\n{cw} {ch}\n255\n").into_bytes();
    for y in y0..y0 + ch {
        out.extend_from_slice(&bytes[head + (y * w + x0) * 3..][..cw * 3]);
    }
    out
}

fn plane(bytes: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    let head = bytes.len() - w * h * 3;
    let mut out = format!("P5\n{w} {h}\n255\n").into_bytes();
    out.extend(bytes[head..].iter().skip(k).step_by(3));
    out
}

#[test]
fn decode_options_shape_the_output() {
    let s = Scratch::new();
    let bytes = pnm(64, 48, 3, 255, 31);
    let input = s.write("in.ppm", &bytes);
    let src = s.path("src.jp2");
    ok(&[
        "encode",
        &input,
        &src,
        "--tiles",
        "32x32",
        "--levels",
        "3",
        "--layers",
        "4",
        "--lossless",
    ]);
    let out = s.path("out.ppm");
    let grey = s.path("out.pgm");
    for (opts, path, want) in [
        (&["--reduce", "1"][..], &out, "P6 32 24 255"),
        (&["--region", "3,4,20,10"], &out, "P6 20 10 255"),
        (&["--tile", "3"], &out, "P6 32 16 255"),
        (&["--tile", "2"], &out, "P6 32 16 255"),
        (&["--size", "10x7"], &out, "P6 16 12 255"),
        (&["--size", "64x48"], &out, "P6 64 48 255"),
        (&["--size", "500x500"], &out, "P6 64 48 255"),
        (&["--components", "1"], &grey, "P5 64 48 255"),
        (&["--bits", "4"], &out, "P6 64 48 15"),
        (&["--layers", "1", "--quiet"], &out, "P6 64 48 255"),
        (
            &["--reduce", "1", "--region", "8,8,32,16"],
            &out,
            "P6 16 8 255",
        ),
    ] {
        let mut args = vec!["decode", &src, path];
        args.extend_from_slice(opts);
        ok(&args);
        assert_eq!(header(&std::fs::read(path).unwrap()), want, "{opts:?}");
    }
    ok(&["decode", &src, &out, "--region", "3,4,20,10"]);
    assert!(std::fs::read(&out).unwrap() == crop(&bytes, (64, 48), (3, 4, 20, 10)));
    ok(&["decode", &src, &out, "--tile", "3"]);
    assert!(std::fs::read(&out).unwrap() == crop(&bytes, (64, 48), (32, 32, 32, 16)));
    ok(&["decode", &src, &grey, "--components", "1"]);
    assert!(std::fs::read(&grey).unwrap() == plane(&bytes, 64, 48, 1));
    ok(&["decode", &src, &out, "--layers", "1"]);
    assert!(std::fs::read(&out).unwrap() != bytes);
    ok(&["decode", &src, &out, "--split"]);
    for k in 0..3 {
        assert!(s.read(&format!("out_{k}.ppm")) == plane(&bytes, 64, 48, k));
    }
    ok(&["decode", &src, &s.path("o.pgx"), "--bits", "4,7c"]);
    for (k, want) in [
        (0, "PG ML +4 64 48"),
        (1, "PG ML +7 64 48"),
        (2, "PG ML +7 64 48"),
    ] {
        let f = s.read(&format!("o_{k}.pgx"));
        assert!(f.starts_with(want.as_bytes()), "{k}");
        if k > 0 {
            let src = plane(&bytes, 64, 48, k);
            let clipped: Vec<u8> = src[src.len() - 64 * 48..]
                .iter()
                .map(|&v| v.min(127))
                .collect();
            assert!(f.ends_with(&clipped), "{k}");
        }
    }
    let g = s.write("g.pgm", &plane(&bytes, 64, 48, 0));
    ok(&["encode", &g, &src]);
    ok(&["decode", &src, &out, "--force-rgb"]);
    assert_eq!(header(&s.read("out.ppm")), "P6 64 48 255");
}

#[test]
fn upsample_expands_sub_sampled_components() {
    let s = Scratch::new();
    let input = s.write("in.yuv", &yuv420(64, 48, 1, 5));
    let src = s.path("src.j2k");
    ok(&[
        "encode", &input, &src, "--size", "64x48", "--pix", "yuv420p",
    ]);
    let out = s.path("out.ppm");
    fails(&["decode", &src, &out, "--components", "0,1,2"], 1);
    ok(&["decode", &src, &out, "--upsample"]);
    assert_eq!(header(&s.read("out.ppm")), "P6 64 48 255");
    ok(&["decode", &src, &out, "--upsample", "--components", "2,0"]);
    let tif = s.path("out.tif");
    ok(&["decode", &src, &tif, "--upsample", "--components", "2,0"]);
}

#[test]
fn new_formats_and_raw_layouts_round_trip() {
    let s = Scratch::new();
    let bytes = pnm(37, 23, 3, 255, 41);
    let input = s.write("in.ppm", &bytes);
    let src = s.path("src.j2k");
    ok(&["encode", &input, &src]);
    let back = s.path("back.ppm");
    for (out, decode, encode) in [
        ("a.bmp", &[][..], &[][..]),
        ("b.tga", &[], &[]),
        ("c.pam", &[], &[]),
        ("d.pfm", &[], &["--float-range", "0,1", "--float-bits", "8"]),
        (
            "e.raw",
            &["--raw", "37,23,3,8,u"],
            &["--raw", "37,23,3,8,u"],
        ),
    ] {
        let path = s.path(out);
        let mut args = vec!["decode", &src, &path];
        args.extend_from_slice(decode);
        ok(&args);
        let again = s.path("again.j2k");
        let mut args = vec!["encode", &path, &again];
        args.extend_from_slice(encode);
        ok(&args);
        ok(&["decode", &again, &back]);
        assert!(std::fs::read(&back).unwrap() == bytes, "{out}");
    }
    let wide = s.path("f.bin");
    ok(&["decode", &src, &wide, "--raw", "37,23,3,12,u,le"]);
    assert_eq!(std::fs::metadata(&wide).unwrap().len(), 37 * 23 * 3 * 2);
}

#[test]
fn bad_decode_options_fail_and_leave_no_output() {
    let s = Scratch::new();
    let input = s.write("in.ppm", &pnm(40, 30, 3, 255, 3));
    let src = s.path("src.j2k");
    ok(&["encode", &input, &src, "--tiles", "32x32"]);
    let out = s.path("out.ppm");
    for opts in [
        &["--region", "500,0,4,4"][..],
        &["--region", "1,2,3"],
        &["--tile", "4"],
        &["--bits", "0"],
        &["--bits", "17"],
        &["--size", "10"],
        &["--components", "3"],
        &["--raw", "40,30,3"],
        &["--raw", "41,30,3,8,u"],
        &["--raw", "40,30,3,8,s"],
        &["--reduce"],
        &["--bogus"],
    ] {
        let mut args = vec!["decode", &src, &out];
        args.extend_from_slice(opts);
        fails(&args, 1);
        assert!(!std::path::Path::new(&out).exists(), "{opts:?}");
    }
}

#[test]
fn metadata_follows_the_image_unless_dropped() {
    use primejpeg::io::{self, Metadata, Raster};
    let s = Scratch::new();
    let r = io::read("x.ppm", &pnm(20, 10, 3, 255, 9), None).unwrap();
    let meta = Metadata {
        icc: Some(b"an unknown profile".repeat(4)),
        resolution: Some(primejpeg::jp2::Resolution::from_per_metre(2835.0, 2835.0)),
        xmp: Some(b"<x:xmpmeta/>".to_vec()),
        ..Metadata::default()
    };
    let tagged = Raster { meta, ..r };
    let png = s.write(
        "in.png",
        &io::write("x.png", &tagged, Default::default()).unwrap(),
    );
    let meta = |path: &str| {
        io::read(path, &std::fs::read(path).unwrap(), None)
            .unwrap()
            .meta
    };
    for (encode, decode, kept) in [
        (&[][..], &[][..], true),
        (&["--no-metadata"], &[], false),
        (&[], &["--no-metadata"], false),
    ] {
        let jp2 = s.path("m.jp2");
        let mut args = vec!["encode", &png, &jp2];
        args.extend_from_slice(encode);
        ok(&args);
        for ext in ["png", "tif"] {
            let out = s.path(&format!("out.{ext}"));
            let mut args = vec!["decode", &jp2, &out];
            args.extend_from_slice(decode);
            ok(&args);
            let want = if kept {
                tagged.meta.clone()
            } else {
                Metadata::default()
            };
            assert_eq!(meta(&out), want, "{encode:?} {decode:?} {ext}");
        }
    }
}

#[test]
fn batch_mode_runs_every_file_and_reports_failures() {
    let s = Scratch::new();
    let dir = s.path("in");
    std::fs::create_dir(&dir).unwrap();
    for (name, seed) in [("a.ppm", 1), ("b.ppm", 2), ("c.ppm", 3)] {
        std::fs::write(format!("{dir}/{name}"), pnm(24, 16, 3, 255, seed)).unwrap();
    }
    let (coded, decoded) = (s.path("j2k"), s.path("ppm"));
    ok(&[
        "encode",
        "--in-dir",
        &dir,
        "--out-dir",
        &coded,
        "--format",
        "j2k",
        "--layers",
        "2",
        "--lossless",
    ]);
    ok(&[
        "decode",
        "--in-dir",
        &coded,
        "--out-dir",
        &decoded,
        "--format",
        "ppm",
        "--memory",
        "1",
    ]);
    for name in ["a", "b", "c"] {
        let src = std::fs::read(format!("{dir}/{name}.ppm")).unwrap();
        assert!(
            std::fs::read(format!("{decoded}/{name}.ppm")).unwrap() == src,
            "{name}"
        );
    }
    std::fs::write(format!("{dir}/d.ppm"), b"P6\n").unwrap();
    let err = fails(
        &[
            "encode",
            "--in-dir",
            &dir,
            "--out-dir",
            &coded,
            "--format",
            "j2k",
        ],
        1,
    );
    assert!(
        err.contains("d.ppm") && err.contains("1 of 4 files failed"),
        "{err}"
    );
    assert!(std::path::Path::new(&format!("{coded}/c.j2k")).exists());
    for args in [
        &["encode", "--in-dir", &dir, "--format", "j2k"][..],
        &["encode", "--in-dir", &dir, "--out-dir", &coded],
        &[
            "decode",
            "--in-dir",
            &s.path("none"),
            "--out-dir",
            &coded,
            "--format",
            "ppm",
        ],
        &[
            "decode",
            "--in-dir",
            &coded,
            "--out-dir",
            &decoded,
            "--format",
            "ppm",
            "--bogus",
        ],
    ] {
        fails(args, 1);
    }
}

#[test]
fn index_lists_every_packet_where_it_is() {
    let s = Scratch::new();
    let input = s.write("in.ppm", &pnm(70, 50, 3, 255, 9));
    for (name, opts) in [
        (
            "a.j2k",
            &["--layers", "3", "--tiles", "32x32", "--tile-parts", "R"][..],
        ),
        (
            "b.jp2",
            &["--layers", "2", "--order", "RPCL", "--precincts", "64x64"],
        ),
    ] {
        let (out, saved, opened) = (s.path(name), s.path("save.idx"), s.path("open.idx"));
        let mut args = vec!["encode", &input, &out, "--sop", "--index", &saved];
        args.extend_from_slice(opts);
        ok(&args);
        ok(&["decode", &out, &s.path("o.ppm"), "--index", &opened]);
        let text = String::from_utf8(s.read("save.idx")).unwrap();
        assert_eq!(text.as_bytes(), s.read("open.idx"), "{name}");
        let file = s.read(name);
        let base: usize = text
            .lines()
            .find_map(|l| l.strip_prefix("codestream "))
            .and_then(|l| l.split(' ').next()?.parse().ok())
            .unwrap();
        let (mut packets, mut covered, mut bodies) = (0, 0, 0);
        for l in text.lines() {
            let v: Vec<&str> = l.split_whitespace().collect();
            let n = |i: usize| v[i].parse::<usize>().unwrap();
            match v[0] {
                "part" => bodies += n(6) - n(5),
                "packet" => {
                    assert_eq!(file[base + n(5)..base + n(5) + 2], [0xFF, 0x91], "{l}");
                    packets += 1;
                    covered += n(6) - n(5);
                }
                _ => {}
            }
        }
        assert_eq!(covered, bodies, "{name}");
        assert!(packets > 10, "{name}");
    }
}

#[test]
fn crop_and_420_shape_the_input() {
    let s = Scratch::new();
    let (w, h) = (61usize, 37usize);
    let mut smooth = format!("P6\n{w} {h}\n255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            smooth.extend([x * 4, y * 6, (x + y) * 2].map(|v| (v % 256) as u8));
        }
    }
    let input = s.write("in.ppm", &smooth);
    let (j2k, out) = (s.path("c.j2k"), s.path("o.ppm"));
    for (x, y, cw, ch) in [(5, 7, 20, 10), (0, 0, 61, 37), (60, 36, 1, 1)] {
        let area = format!("{x},{y},{cw},{ch}");
        ok(&["encode", &input, &j2k, "--lossless", "--crop", &area]);
        ok(&["decode", &j2k, &out]);
        assert!(
            s.read("o.ppm") == crop(&smooth, (w, h), (x, y, cw, ch)),
            "{area}"
        );
    }
    for bad in ["0,0,62,1", "1,1,0,4", "1,2,3"] {
        fails(&["encode", &input, &j2k, "--crop", bad], 1);
    }
    let jp2 = s.path("c.jp2");
    ok(&["encode", &input, &jp2, "--lossless", "--chroma", "420"]);
    assert!(ok(&["info", &jp2]).contains("sub-sampling 2x2, size 31x19"));
    ok(&["decode", &jp2, &out]);
    let got = s.read("o.ppm");
    let head = smooth.len() - w * h * 3;
    let se: f64 = got[got.len() - w * h * 3..]
        .iter()
        .zip(&smooth[head..])
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum();
    let psnr = 10.0 * (255.0f64.powi(2) * (w * h * 3) as f64 / se).log10();
    assert!(psnr > 35.0, "{psnr}");
    fails(
        &[
            "encode",
            &s.write("g.pgm", &plane(&smooth, w, h, 0)),
            &j2k,
            "--chroma",
            "420",
        ],
        1,
    );
}

#[test]
fn recorded_settings_code_the_same_way() {
    let s = Scratch::new();
    let input = s.write("in.ppm", &pnm(70, 50, 3, 255, 4));
    let (a, b) = (s.path("a.j2k"), s.path("b.j2k"));
    let made = [
        "--lossless --layers 3 --order RPCL --tiles 32x32 --blocks 16x32 --precincts 64x64,32x32",
        "--modes RESET+CAUSAL --sop --eph --set c1:levels=2 --set t1:order=LRCP --no-mct",
    ]
    .join(" ");
    let mut args = vec!["encode", &input, &a];
    args.extend(made.split(' '));
    ok(&args);
    let record = ok(&["info", &a, "--record"]);
    let mut args = vec!["encode", &input, &b];
    args.extend(record.split_whitespace());
    ok(&args);
    assert_eq!(ok(&["info", &b, "--record"]), record);
    let xml = ok(&["info", &b, "--xml", "--hex", "16"]);
    assert!(xml.starts_with("<?xml") && xml.contains("<coding order=\"RPCL\" layers=\"3\""));
    assert!(xml.trim_end().ends_with("</file>"), "{xml}");
    for want in [
        "--order RPCL",
        "--set c1:levels=2",
        "--set t1:order=LRCP",
        "--sop",
        "--no-mct",
    ] {
        assert!(record.contains(want), "{want} in {record}");
    }
}

#[test]
fn resolution_caps_hold_in_their_scope() {
    let s = Scratch::new();
    let input = s.write("in.ppm", &pnm(96, 80, 3, 255, 9));
    let (out, csv) = (s.path("c.j2k"), s.path("c.csv"));
    let bytes = |caps: &[&str]| {
        let mut args = vec!["encode", &input, &out, "--rate", "4", "--tiles", "48x40"];
        args.extend_from_slice(caps);
        args.extend(["--block-stats", &csv]);
        ok(&args);
        // Bytes of resolutions 0 and 1 in component 1, and in tile 0's component 0.
        let (mut c1, mut t0c0) = (0, 0);
        for row in String::from_utf8(s.read("c.csv")).unwrap().lines().skip(1) {
            let f: Vec<u64> = row.split(',').map(|v| v.parse().unwrap()).collect();
            if f[2] <= 1 {
                c1 += f[12] * u64::from(f[1] == 1);
                t0c0 += f[12] * u64::from(f[0] == 0 && f[1] == 0);
            }
        }
        (c1, t0c0)
    };
    let (c1, t0c0) = bytes(&[]);
    let (c1_cap, t0c0_cap) = (c1 / 2, t0c0 / 2);
    let caps = [
        format!("c1:{},{c1_cap}", c1_cap / 2),
        format!("t0c0:{},{t0c0_cap}", t0c0_cap / 2),
    ];
    let (a, b) = bytes(&["--resolution-caps", &caps[0], "--resolution-caps", &caps[1]]);
    assert!(
        a <= c1_cap && b <= t0c0_cap,
        "{a} of {c1_cap}, {b} of {t0c0_cap}"
    );
}

#[test]
fn aggregate_caps_hold_over_the_components_counted_together() {
    let s = Scratch::new();
    let input = s.write("in.ppm", &pnm(96, 80, 3, 255, 11));
    let (out, csv) = (s.path("a.j2k"), s.path("a.csv"));
    // Bytes of resolutions 0 to 1, by component.
    let bytes = |caps: &[&str]| {
        let mut args = vec!["encode", &input, &out, "--rate", "4"];
        args.extend_from_slice(caps);
        args.extend(["--block-stats", &csv]);
        ok(&args);
        let mut by = [0u64; 3];
        for row in String::from_utf8(s.read("a.csv")).unwrap().lines().skip(1) {
            let f: Vec<u64> = row.split(',').map(|v| v.parse().unwrap()).collect();
            if f[2] <= 1 {
                by[f[1] as usize] += f[12];
            }
        }
        by
    };
    let all: u64 = bytes(&[]).iter().sum();
    let cap = all / 2;
    let caps = format!("c0:{},{cap}", cap / 2);
    let by = bytes(&[
        "--resolution-caps",
        &caps,
        "--agg-caps",
        "1:0",
        "--agg-caps",
        "2:0",
    ]);
    assert!(by.iter().sum::<u64>() <= cap, "{by:?} over {cap}");
    // Without the aggregation only component 0 is held to it.
    let alone = bytes(&["--resolution-caps", &caps]);
    assert!(
        alone[0] <= cap && alone.iter().sum::<u64>() > cap,
        "{alone:?} {cap}"
    );
}

#[test]
fn settings_reports_and_block_stats() {
    let s = Scratch::new();
    let input = s.write("in.ppm", &pnm(70, 50, 3, 255, 4));
    let opts = s.write(
        "opts.txt",
        b"# shared\n--layers 2 --tiles 32x32 # trailing\n--lossless\n",
    );
    let (a, b) = (s.path("a.j2k"), s.path("b.j2k"));
    ok(&["encode", &input, &a, "--settings", &opts]);
    ok(&[
        "encode",
        &input,
        &b,
        "--layers",
        "2",
        "--tiles",
        "32x32",
        "--lossless",
    ]);
    assert!(s.read("a.j2k") == s.read("b.j2k"));
    fails(
        &["encode", &input, &a, "--settings", &s.path("none.txt")],
        1,
    );
    let out = run(&[
        "decode",
        &a,
        &s.path("o.ppm"),
        "--report",
        "--block-stats",
        &s.path("d.csv"),
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        // Peak memory is reported only where the system has `getrusage`.
        err.contains("s wall") && (!cfg!(unix) || err.contains("peak memory")),
        "{err}"
    );
    ok(&[
        "encode",
        &input,
        &a,
        "--settings",
        &opts,
        "--block-stats",
        &s.path("e.csv"),
    ]);
    let csv = String::from_utf8(s.read("e.csv")).unwrap();
    assert_eq!(csv.as_bytes(), s.read("d.csv"));
    let rows: Vec<Vec<usize>> = csv
        .lines()
        .skip(1)
        .map(|l| l.split(',').map(|v| v.parse().unwrap()).collect())
        .collect();
    assert_eq!(rows.iter().map(|r| r[0]).max(), Some(5));
    assert!(rows.iter().all(|r| r[8] > r[6] && r[9] > r[7]));
    assert!(rows.iter().map(|r| r[12]).sum::<usize>() > 1000);
}
