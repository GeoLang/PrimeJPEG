//! Region decoding: code-blocks and resolutions that a reference-grid area depends on.

use super::dwt::Kernel;
use super::geom::{Band, Rect, Resolution, Synth, ceil_shift, split_dirs, split_rect};
use super::image::atk_kernel;
use crate::codestream::Codestream;
use crate::error::Result;

pub(crate) fn reach(kernel: &Kernel) -> u32 {
    match kernel {
        Kernel::Rev53 => 2,
        Kernel::Irr97 => 4,
        Kernel::Lifting(l) => l
            .steps
            .iter()
            .map(|s| {
                let first = 1 - 2 * s.odd as i64 + 2 * s.off;
                (0..s.coeffs.len() as i64)
                    .map(|k| (first + 2 * k).unsigned_abs() as u32)
                    .max()
                    .unwrap_or(0)
            })
            .sum(),
    }
}

/// Samples an artificial edge disturbs in one synthesis level of the tile's `transform`.
pub fn margin(cs: &Codestream, tile: u32, transform: u8) -> Result<u32> {
    atk_kernel(cs, tile, transform).map(|k| reach(&k))
}

fn grow(r: Rect, split: u8, margin: u32) -> Rect {
    let (h, v) = split_dirs(split);
    let (mx, my) = (margin * h, margin * v);
    Rect {
        x0: r.x0.saturating_sub(mx),
        y0: r.y0.saturating_sub(my),
        x1: r.x1.saturating_add(mx),
        y1: r.y1.saturating_add(my),
    }
}

fn window(node: &Synth, need: Rect, margin: u32, bands: &mut [Band], lower: &mut Rect) -> Synth {
    match node {
        Synth::Lower => {
            *lower = need;
            Synth::Lower
        }
        Synth::Band(i) => {
            bands[*i].rect = need;
            Synth::Band(*i)
        }
        Synth::Split(split, rect, kids) => {
            let sub = grow(need, *split, margin).intersect(rect);
            let kids = kids
                .iter()
                .enumerate()
                .map(|(j, k)| window(k, split_rect(sub, *split, j), margin, bands, lower))
                .collect();
            Synth::Split(*split, sub, kids)
        }
    }
}

/// Narrows `res` so that synthesis reproduces `need` in its last resolution exactly.
pub fn narrow(res: &[Resolution], need: Rect, margin: u32) -> Vec<Resolution> {
    // A window over the whole of the last resolution narrows nothing.
    match res.last().is_some_and(|r| r.rect == need) {
        true => res.to_vec(),
        false => narrowed(res, need, margin),
    }
}

fn narrowed(res: &[Resolution], need: Rect, margin: u32) -> Vec<Resolution> {
    let mut out = res.to_vec();
    let mut need = need;
    for res in out.iter_mut().skip(1).rev() {
        let mut lower = need;
        if let Some(node) = &res.synth {
            let node = window(node, need, margin, &mut res.bands, &mut lower);
            if let Synth::Split(_, rect, _) = &node {
                res.rect = *rect;
            }
            res.synth = Some(node);
        }
        need = lower;
    }
    if let Some(r0) = out.first_mut() {
        r0.rect = need;
        r0.bands[0].rect = need;
    }
    out
}

/// The samples of a tile-component inside the reference-grid `area` at resolution `keep - 1`,
/// with resolutions `0..keep` narrowed to reconstruct them; `None` when there are none.
pub fn plan(
    res: &[Resolution],
    keep: usize,
    (dx, dy): (u32, u32),
    area: Rect,
    margin: u32,
) -> Option<(Rect, Vec<Resolution>)> {
    let need = need(&res[keep - 1], (dx, dy), area);
    (!need.is_empty()).then(|| (need, narrow(&res[..keep], need, margin)))
}

/// The samples of resolution `top` inside the reference-grid `area`.
pub fn need(top: &Resolution, (dx, dy): (u32, u32), area: Rect) -> Rect {
    Rect {
        x0: ceil_shift(area.x0.div_ceil(dx), top.hshift),
        y0: ceil_shift(area.y0.div_ceil(dy), top.vshift),
        x1: ceil_shift(area.x1.div_ceil(dx), top.hshift),
        y1: ceil_shift(area.y1.div_ceil(dy), top.vshift),
    }
    .intersect(&top.rect)
}

/// Whether precinct `p` of `full` holds code-blocks that its narrowed form `cut` reads.
pub fn precinct_needed(full: &Resolution, cut: &Resolution, p: u32) -> bool {
    full.bands
        .iter()
        .zip(&cut.bands)
        .any(|(b, w)| !full.precinct_in_band(p, b).intersect(&w.rect).is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::geom::{CodingShape, decomposition, shaped_resolutions};

    fn rect(x0: u32, y0: u32, x1: u32, y1: u32) -> Rect {
        Rect { x0, y0, x1, y1 }
    }

    #[test]
    fn narrowing_grows_by_the_margin_toward_ll() {
        let levels = decomposition(3, &[], &[], &[]);
        let shape = CodingShape {
            anchor: (0, 0),
            levels: &levels,
            precincts: &[],
            xcb: 6,
            ycb: 6,
        };
        let res = shaped_resolutions(rect(3, 5, 1003, 805), &shape);
        let cut = narrow(&res, rect(500, 400, 510, 420), 4);
        assert_eq!(cut[3].rect, rect(496, 396, 514, 424));
        assert_eq!(cut[3].bands[0].rect, rect(248, 198, 257, 212));
        assert_eq!(cut[2].rect, rect(244, 194, 261, 216));
        assert_eq!(narrow(&res, res[3].rect, 4)[0].rect, res[0].rect);
    }

    #[test]
    fn a_window_over_the_whole_narrows_nothing() {
        for (levels, rect) in [(3, rect(3, 5, 1003, 805)), (5, rect(0, 0, 33, 33))] {
            let levels = decomposition(levels, &[], &[], &[]);
            let shape = CodingShape {
                anchor: (0, 0),
                levels: &levels,
                precincts: &[],
                xcb: 6,
                ycb: 6,
            };
            let res = shaped_resolutions(rect, &shape);
            for keep in 1..=res.len() {
                let cut = narrowed(&res[..keep], res[keep - 1].rect, 4);
                for (a, b) in cut.iter().zip(&res) {
                    assert_eq!(a.rect, b.rect);
                    let bands = |r: &Resolution| r.bands.iter().map(|b| b.rect).collect::<Vec<_>>();
                    assert_eq!(bands(a), bands(b));
                }
            }
        }
    }

    #[test]
    fn edge_samples_fit_one_tap_per_lifting_step() {
        assert_eq!(reach(&Kernel::Rev53), 2);
        assert_eq!(reach(&Kernel::Irr97), 4);
    }
}
