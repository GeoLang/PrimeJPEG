use std::path::PathBuf;

use excalibur::Document;

mod common;
use common::read_pgx;

const P0_PEAK: [&str; 16] = [
    "0",
    "0",
    "0",
    "5:4:6",
    "2:2:2:0",
    "635:403:378:0",
    "0:0:0",
    "0:0:0",
    "0",
    "0:0:0",
    "0",
    "0",
    "0:0:0:0",
    "0:0:0",
    "0",
    "0",
];
const P0_MSE: [&str; 16] = [
    "0",
    "0",
    "0",
    "0.776:0.626:1.070",
    "0.302:0.307:0.269:0",
    "11287:6124:3968:0",
    "0:0:0",
    "0:0:0",
    "0",
    "0:0:0",
    "0",
    "0",
    "0:0:0:0",
    "0:0:0",
    "0",
    "0",
];
const P1_PEAK: [&str; 7] = ["0", "5:4:6", "2:2:1:0", "624", "40:40:40", "2:2:2", "0:0"];
const P1_MSE: [&str; 7] = [
    "0",
    "0.765:0.616:1.051",
    "0.3:0.210:0.200:0",
    "3080",
    "8.458:9.816:10.154",
    "0.6:0.6:0.6",
    "0:0",
];

fn dir(sub: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/conformance")
        .join(sub)
        .join("conformance")
}

#[test]
fn class1_decodes_match_reference_images_in_both_precisions() {
    let input = dir("input");
    if !input.exists() {
        eprintln!("no conformance files; run scripts/fetch-conformance.sh");
        return;
    }
    let mut report = Vec::new();
    let mut failures = 0;
    for (profile, count, peaks, mses) in [
        (0usize, 16usize, &P0_PEAK[..], &P0_MSE[..]),
        (1, 7, &P1_PEAK[..], &P1_MSE[..]),
    ] {
        for (n, exact) in (1..=count).flat_map(|n| [(n, false), (n, true)]) {
            let file = format!("p{profile}_{n:02}.j2k");
            let name = format!("{file}{}", if exact { " exact" } else { "" });
            let data = std::fs::read(input.join(&file)).unwrap();
            let mut doc = Document::parse(&data).unwrap();
            doc.codestream.exact = exact;
            let reduce = if (profile, n) == (0, 8) { 1 } else { 0 };
            let image = match doc.decode_reduced(&data, reduce) {
                Ok(i) => i,
                Err(e) => {
                    report.push(format!("{name}: not decoded ({e})"));
                    failures += 1;
                    continue;
                }
            };
            let peak_lim: Vec<f64> = peaks[n - 1]
                .split(':')
                .map(|v| v.parse().unwrap())
                .collect();
            let mse_lim: Vec<f64> = mses[n - 1].split(':').map(|v| v.parse().unwrap()).collect();
            for (c, comp) in image.components.iter().enumerate() {
                let refp = dir("baseline").join(format!("c1p{profile}_{n:02}_{c}.pgx"));
                let Some((w, h, reference)) = read_pgx(&refp) else {
                    continue;
                };
                if (w, h) != (comp.width, comp.height) {
                    report.push(format!(
                        "{name} c{c}: size {}x{} vs reference {w}x{h}",
                        comp.width, comp.height
                    ));
                    failures += 1;
                    continue;
                }
                let mut peak = 0i64;
                let mut sq = 0f64;
                for (a, b) in comp.data.iter().zip(&reference) {
                    let d = (*a as i64 - b).abs();
                    peak = peak.max(d);
                    sq += (d * d) as f64;
                }
                let mse = sq / reference.len() as f64;
                let pl = peak_lim.get(c).copied().unwrap_or(0.0);
                let ml = mse_lim.get(c).copied().unwrap_or(0.0);
                let ok = peak as f64 <= pl && mse <= ml;
                if !ok {
                    failures += 1;
                }
                report.push(format!(
                    "{} {name} c{c}: peak {peak} (limit {pl}), mse {mse:.3} (limit {ml})",
                    if ok { "pass" } else { "FAIL" }
                ));
            }
        }
    }
    eprintln!("{}", report.join("\n"));
    assert_eq!(
        failures, 0,
        "{failures} component(s) outside the conformance limits"
    );
}
