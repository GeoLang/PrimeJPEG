//! Tile, resolution, subband, precinct and code-block geometry.

use crate::codestream::{ComponentCoding, Siz};

/// Half-open rectangle `[x0, x1) x [y0, y1)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect {
    /// Left edge, inclusive.
    pub x0: u32,
    /// Top edge, inclusive.
    pub y0: u32,
    /// Right edge, exclusive.
    pub x1: u32,
    /// Bottom edge, exclusive.
    pub y1: u32,
}

impl Rect {
    /// Width; 0 when inverted.
    pub fn width(&self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }
    /// Height; 0 when inverted.
    pub fn height(&self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }
    /// Has no area.
    pub fn is_empty(&self) -> bool {
        self.width() == 0 || self.height() == 0
    }
    /// Overlap with `o`, empty when they do not meet.
    pub fn intersect(&self, o: &Rect) -> Rect {
        let (x0, y0) = (self.x0.max(o.x0), self.y0.max(o.y0));
        Rect {
            x0,
            y0,
            x1: self.x1.min(o.x1).max(x0),
            y1: self.y1.min(o.y1).max(y0),
        }
    }
}

/// Image area on the reference grid.
pub fn image_rect(siz: &Siz) -> Rect {
    Rect {
        x0: siz.x0,
        y0: siz.y0,
        x1: siz.width,
        y1: siz.height,
    }
}

/// `ceil(v / 2^s)`.
pub fn ceil_shift(v: u32, s: u32) -> u32 {
    if s >= 32 {
        return (v != 0) as u32;
    }
    ((v as u64 + (1u64 << s) - 1) >> s) as u32
}

/// `floor(v / 2^s)`.
pub fn floor_shift(v: u32, s: u32) -> u32 {
    if s >= 32 { 0 } else { v >> s }
}

/// Tile `tile` clipped to the image area, on the reference grid; a tile that overlaps its
/// neighbours (T.801 I.4.2) takes in the column and row it shares with them.
pub fn tile_rect(siz: &Siz, tile: u32) -> Rect {
    tile_span(siz, tile, true)
}

/// The part of tile `tile` whose samples go to the image: all of it, but for the column and
/// row it shares with an overlapping neighbour whose samples are taken there (T.801 I.4.3).
pub fn tile_owned(siz: &Siz, tile: u32) -> Rect {
    tile_span(siz, tile, false)
}

pub(crate) fn tiles_over(siz: &Siz, area: Rect) -> Vec<u32> {
    // SOT stores the tile index in 16 bits
    let codable = siz.tile_count().min(1 << 16) as u32;
    (0..codable)
        .filter(|&t| !tile_owned(siz, t).intersect(&area).is_empty())
        .collect()
}

fn tile_span(siz: &Siz, tile: u32, shared: bool) -> Rect {
    let (p, q) = (tile % siz.tiles_across(), tile / siz.tiles_across());
    let (right, down) = match siz.overlap {
        Some((h, v)) if shared => (Some(h), Some(v)),
        _ => (None, None),
    };
    let span = |o: u32, size: u32, i: u32, lo: u32, hi: u32, after: Option<bool>| {
        let (o, size, i) = (o as u64, size as u64, i as u64);
        let (before, after) = after.map_or((0, 0), |a| (u64::from(!a), u64::from(a)));
        let a = match i {
            0 => lo as u64,
            _ => (o + i * size - before).max(lo as u64),
        };
        (a as u32, (o + (i + 1) * size + after).min(hi as u64) as u32)
    };
    let (x0, x1) = span(siz.tile_x0, siz.tile_width, p, siz.x0, siz.width, right);
    let (y0, y1) = span(siz.tile_y0, siz.tile_height, q, siz.y0, siz.height, down);
    Rect { x0, y0, x1, y1 }
}

/// Least common multiple, of sub-sampling factors.
pub(crate) fn lcm(a: u64, b: u64) -> u64 {
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    a / gcd(a, b) * b
}

/// Tile-component rectangle for sub-sampling `dx`, `dy`.
pub fn tile_component_rect(tile: Rect, dx: u8, dy: u8) -> Rect {
    let dx = dx as u32;
    let dy = dy as u32;
    Rect {
        x0: tile.x0.div_ceil(dx),
        y0: tile.y0.div_ceil(dy),
        x1: tile.x1.div_ceil(dx),
        y1: tile.y1.div_ceil(dy),
    }
}

/// Subband orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// Low-pass in both directions.
    Ll,
    /// High-pass horizontally.
    Hl,
    /// High-pass vertically.
    Lh,
    /// High-pass in both directions.
    Hh,
}

impl Orientation {
    /// Nominal gain in bits: 0 for LL, 1 for HL and LH, 2 for HH.
    pub fn gain_bits(self) -> u32 {
        match self {
            Orientation::Ll => 0,
            Orientation::Hl | Orientation::Lh => 1,
            Orientation::Hh => 2,
        }
    }
}

/// Further splits of a detail subband (Part 2 arbitrary decomposition).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tree {
    /// Not split.
    Leaf,
    /// Split code and the resulting subtrees.
    Split(u8, Vec<Tree>),
}

/// One decomposition level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level {
    /// Split code: 1 both directions, 2 horizontal, 3 vertical.
    pub split: u8,
    /// Sub-level trees of each detail subband.
    pub details: Vec<Tree>,
}

fn children(split: u8) -> usize {
    match split {
        1 => 4,
        2 | 3 => 2,
        _ => 1,
    }
}

/// Horizontal and vertical halvings of a split code.
pub fn split_dirs(split: u8) -> (u32, u32) {
    match split {
        1 => (1, 1),
        2 => (1, 0),
        3 => (0, 1),
        _ => (0, 0),
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

fn sub_tree(cur: &mut Cursor, depth: u8, max: u8) -> Tree {
    if depth >= max {
        return Tree::Leaf;
    }
    let split = cur.data.get(cur.pos).copied().unwrap_or(0);
    cur.pos += 1;
    if split == 0 {
        return Tree::Leaf;
    }
    let mut kids: Vec<Tree> = (0..children(split))
        .map(|_| sub_tree(cur, depth + 1, max))
        .collect();
    kids.reverse();
    Tree::Split(split, kids)
}

/// Decomposition levels, in decomposition order, from DFS split codes and ADS sub-level structure.
pub fn decomposition(levels: u32, dfs: &[u8], sublevels: &[u8], structure: &[u8]) -> Vec<Level> {
    let theta = |lev: usize| -> u8 {
        sublevels
            .get(lev)
            .or(sublevels.last())
            .copied()
            .unwrap_or(1)
            .min(3)
    };
    let full: Vec<u8>;
    let structure = if structure.is_empty() {
        let n: usize = (0..levels as usize)
            .map(|l| 1usize << (2 * theta(l).saturating_sub(1)))
            .sum::<usize>()
            .saturating_sub(levels as usize);
        full = vec![1; n];
        &full[..]
    } else {
        structure
    };
    let mut ir = 0usize;
    let mut cur = Cursor {
        data: structure,
        pos: 0,
    };
    let mut out = Vec::with_capacity(levels as usize);
    for lev in 0..levels as usize {
        let (last_r, last_s) = (ir, cur.pos);
        let max = theta(lev);
        let split = if max == 0 {
            0
        } else if dfs.is_empty() {
            1
        } else {
            dfs.get(ir).copied().unwrap_or(1)
        };
        ir += 1;
        let mut details: Vec<Tree> = (1..children(split))
            .map(|_| sub_tree(&mut cur, 1, max))
            .collect();
        details.reverse();
        out.push(Level { split, details });
        if ir >= dfs.len() {
            ir = last_r;
        }
        if cur.pos >= structure.len() && lev + 1 < levels as usize {
            cur.pos = last_s;
        }
    }
    out
}

/// A subband of one resolution.
#[derive(Debug, Clone)]
pub struct Band {
    /// Orientation.
    pub orientation: Orientation,
    /// Subband rectangle in its own coordinates.
    pub rect: Rect,
    /// Index in quantization step order.
    pub index: usize,
    /// Nominal gain in bits.
    pub gain: u32,
    /// Decomposition level.
    pub level: u32,
    /// Number of one-dimensional halvings from the tile-component.
    pub n2: u32,
    /// Precinct width exponent in the subband.
    pub pbx: u32,
    /// Precinct height exponent in the subband.
    pub pby: u32,
    /// Code-block width exponent, limited by the precinct.
    pub cb_w: u32,
    /// Code-block height exponent, limited by the precinct.
    pub cb_h: u32,
    /// Code-block partition horizontal anchor.
    pub ax: u32,
    /// Code-block partition vertical anchor.
    pub ay: u32,
}

/// Synthesis plan of one resolution.
#[derive(Debug, Clone)]
pub enum Synth {
    /// The next lower resolution.
    Lower,
    /// A subband, by index into `Resolution::bands`.
    Band(usize),
    /// Inverse split of `Rect` with the given code from its parts.
    Split(u8, Rect, Vec<Synth>),
}

/// Geometry of one resolution of a tile-component.
#[derive(Debug, Clone)]
pub struct Resolution {
    /// Resolution number; 0 is the lowest.
    pub r: u32,
    /// Resolution rectangle.
    pub rect: Rect,
    /// Horizontal halvings from the tile-component.
    pub hshift: u32,
    /// Vertical halvings from the tile-component.
    pub vshift: u32,
    /// Precinct width exponent.
    pub ppx: u32,
    /// Precinct height exponent.
    pub ppy: u32,
    /// Precinct columns.
    pub precincts_wide: u32,
    /// Precinct rows.
    pub precincts_high: u32,
    /// Column of the first precinct on the precinct grid.
    pub px0: i64,
    /// Row of the first precinct on the precinct grid.
    pub py0: i64,
    /// Precinct partition horizontal anchor.
    pub ax: u32,
    /// Precinct partition vertical anchor.
    pub ay: u32,
    /// Subbands coded at this resolution.
    pub bands: Vec<Band>,
    /// Synthesis plan; `None` for resolution 0.
    pub synth: Option<Synth>,
}

impl Resolution {
    /// Number of precincts.
    pub fn precinct_count(&self) -> u32 {
        // Not `saturating_mul`: summed over resolutions, its vector form sends LLVM 23's
        // WebAssembly SIMD instruction selection into endless recursion.
        (self.precincts_wide as u64 * self.precincts_high as u64).min(u32::MAX as u64) as u32
    }

    /// Precinct grid cell of precinct `p`.
    pub fn precinct_cell(&self, p: u32) -> (i64, i64) {
        let w = self.precincts_wide.max(1);
        (self.px0 + (p % w) as i64, self.py0 + (p / w) as i64)
    }

    /// Area of precinct `p` within `band`.
    pub fn precinct_in_band(&self, p: u32, band: &Band) -> Rect {
        let (m, n) = self.precinct_cell(p);
        let bx0 = band.ax as i64 + (m << band.pbx);
        let by0 = band.ay as i64 + (n << band.pby);
        let clamp = |v: i64, lo: u32, hi: u32| v.clamp(lo as i64, hi.max(lo) as i64) as u32;
        Rect {
            x0: clamp(bx0, band.rect.x0, band.rect.x1),
            y0: clamp(by0, band.rect.y0, band.rect.y1),
            x1: clamp(bx0 + (1i64 << band.pbx), band.rect.x0, band.rect.x1),
            y1: clamp(by0 + (1i64 << band.pby), band.rect.y0, band.rect.y1),
        }
    }
}

fn floor_div(v: i64, s: u32) -> i64 {
    v >> s.min(62)
}

fn ceil_div(v: i64, s: u32) -> i64 {
    -((-v) >> s.min(62))
}

/// Part `j` of `r` after a split with code `split`.
pub fn split_rect(r: Rect, split: u8, j: usize) -> Rect {
    let (hx, hy) = match (split, j) {
        (1, 1) => (Some(true), Some(false)),
        (1, 2) => (Some(false), Some(true)),
        (1, 3) => (Some(true), Some(true)),
        (1, _) => (Some(false), Some(false)),
        (2, j) => (Some(j == 1), None),
        (3, j) => (None, Some(j == 1)),
        _ => (None, None),
    };
    let f = |v: u32, h: Option<bool>| match h {
        Some(true) => v / 2,
        Some(false) => v.div_ceil(2),
        None => v,
    };
    Rect {
        x0: f(r.x0, hx),
        y0: f(r.y0, hy),
        x1: f(r.x1, hx),
        y1: f(r.y1, hy),
    }
}

struct BandCtx {
    ppx: u32,
    ppy: u32,
    xcb: u32,
    ycb: u32,
    next_index: usize,
}

#[allow(clippy::too_many_arguments)]
fn grow(
    tree: &Tree,
    rect: Rect,
    orientation: Orientation,
    gain: u32,
    n2: u32,
    depth: (u32, u32),
    anchor: (u32, u32),
    ctx: &mut BandCtx,
    bands: &mut Vec<Band>,
) -> Synth {
    match tree {
        Tree::Leaf => {
            let pbx = ctx.ppx.saturating_sub(depth.0);
            let pby = ctx.ppy.saturating_sub(depth.1);
            bands.push(Band {
                orientation,
                rect,
                index: ctx.next_index,
                gain,
                level: n2 / 2,
                n2,
                pbx,
                pby,
                cb_w: ctx.xcb.min(pbx),
                cb_h: ctx.ycb.min(pby),
                ax: anchor.0,
                ay: anchor.1,
            });
            ctx.next_index += 1;
            Synth::Band(bands.len() - 1)
        }
        Tree::Split(split, kids) => {
            let (dx, dy) = split_dirs(*split);
            let parts = kids
                .iter()
                .enumerate()
                .map(|(j, kid)| {
                    grow(
                        kid,
                        split_rect(rect, *split, j),
                        orientation,
                        gain + (j as u32).div_ceil(2),
                        n2 + dx + dy,
                        (depth.0 + dx, depth.1 + dy),
                        anchor,
                        ctx,
                        bands,
                    )
                })
                .collect();
            Synth::Split(*split, rect, parts)
        }
    }
}

/// Coding parameters that shape resolutions, bands and blocks.
#[derive(Debug)]
pub struct CodingShape<'a> {
    /// Precinct and code-block partition anchor.
    pub anchor: (u32, u32),
    /// Decomposition levels in decomposition order.
    pub levels: &'a [Level],
    /// Precinct size exponents, lowest resolution first.
    pub precincts: &'a [(u8, u8)],
    /// Code-block width exponent.
    pub xcb: u32,
    /// Code-block height exponent.
    pub ycb: u32,
}

/// Resolutions of tile-component `tc` under Part 1 dyadic decomposition.
pub fn resolutions(tc: Rect, coding: &ComponentCoding) -> Vec<Resolution> {
    let levels = decomposition(coding.levels as u32, &[], &[], &[]);
    shaped_resolutions(
        tc,
        &CodingShape {
            anchor: (0, 0),
            levels: &levels,
            precincts: &coding.precincts,
            xcb: coding.block_width_exp as u32,
            ycb: coding.block_height_exp as u32,
        },
    )
}

/// Resolutions of tile-component `tc`, lowest first.
pub fn shaped_resolutions(tc: Rect, shape: &CodingShape) -> Vec<Resolution> {
    let nl = shape.levels.len();
    let mut rects = vec![tc];
    let mut shifts = vec![(0u32, 0u32)];
    for level in shape.levels {
        let (dx, dy) = split_dirs(level.split);
        let (last, (sx, sy)) = (rects[rects.len() - 1], shifts[shifts.len() - 1]);
        rects.push(split_rect(last, level.split, 0));
        shifts.push((sx + dx, sy + dy));
    }
    let mut next_index = 1usize;
    (0..=nl)
        .map(|r| {
            let lev = nl - r;
            let rect = rects[lev];
            let (hshift, vshift) = shifts[lev];
            let (ppx, ppy) = shape
                .precincts
                .get(r)
                .map(|&(x, y)| (x as u32, y as u32))
                .unwrap_or((15, 15));
            let (zx, zy) = shape.anchor;
            let px0 = floor_div(rect.x0 as i64 - zx as i64, ppx);
            let py0 = floor_div(rect.y0 as i64 - zy as i64, ppy);
            let wide = if rect.x1 > rect.x0 {
                (ceil_div(rect.x1 as i64 - zx as i64, ppx) - px0) as u32
            } else {
                0
            };
            let high = if rect.y1 > rect.y0 {
                (ceil_div(rect.y1 as i64 - zy as i64, ppy) - py0) as u32
            } else {
                0
            };
            let mut bands = Vec::new();
            let synth = if r == 0 {
                bands.push(Band {
                    orientation: Orientation::Ll,
                    rect,
                    index: 0,
                    gain: 0,
                    level: (hshift + vshift) / 2,
                    n2: hshift + vshift,
                    pbx: ppx,
                    pby: ppy,
                    cb_w: shape.xcb.min(ppx),
                    cb_h: shape.ycb.min(ppy),
                    ax: zx,
                    ay: zy,
                });
                None
            } else {
                let level = &shape.levels[lev];
                let (dx, dy) = split_dirs(level.split);
                let mut ctx = BandCtx {
                    ppx,
                    ppy,
                    xcb: shape.xcb,
                    ycb: shape.ycb,
                    next_index,
                };
                let mut parts = vec![Synth::Lower];
                for (k, tree) in level.details.iter().enumerate() {
                    let j = k + 1;
                    let orientation = match (level.split, j) {
                        (1, 1) | (2, _) => Orientation::Hl,
                        (1, 2) | (3, _) => Orientation::Lh,
                        _ => Orientation::Hh,
                    };
                    let high_x = matches!(orientation, Orientation::Hl | Orientation::Hh)
                        && level.split != 3;
                    let high_y = matches!(orientation, Orientation::Lh | Orientation::Hh)
                        && level.split != 2;
                    let anchor = (if high_x { 0 } else { zx }, if high_y { 0 } else { zy });
                    parts.push(grow(
                        tree,
                        split_rect(rect, level.split, j),
                        orientation,
                        (j as u32).div_ceil(2),
                        hshift + vshift + dx + dy,
                        (dx, dy),
                        anchor,
                        &mut ctx,
                        &mut bands,
                    ));
                }
                next_index = ctx.next_index;
                Some(Synth::Split(level.split, rect, parts))
            };
            Resolution {
                r: r as u32,
                rect,
                hshift,
                vshift,
                ppx,
                ppy,
                precincts_wide: wide,
                precincts_high: high,
                px0,
                py0,
                ax: zx,
                ay: zy,
                bands,
                synth,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mallat_has_three_bands_per_level() {
        let levels = decomposition(3, &[], &[], &[]);
        assert!(levels.iter().all(|l| l.split == 1 && l.details.len() == 3));
    }

    #[test]
    fn follows_split_strings() {
        let levels = decomposition(2, &[1, 2], &[3, 2], &[0, 0, 1, 1, 1, 1, 1, 2]);
        let b4 = Tree::Split(1, vec![Tree::Leaf; 4]);
        assert_eq!(levels[0].details[0], Tree::Split(1, vec![b4; 4]));
        assert_eq!(levels[0].details[1], Tree::Leaf);
        assert_eq!(levels[1].split, 2);
        assert_eq!(levels[1].details, vec![Tree::Split(2, vec![Tree::Leaf; 2])]);
        let tc = Rect {
            x0: 0,
            y0: 0,
            x1: 257,
            y1: 193,
        };
        let shape = CodingShape {
            anchor: (0, 0),
            levels: &levels,
            precincts: &[],
            xcb: 6,
            ycb: 6,
        };
        let res = shaped_resolutions(tc, &shape);
        assert_eq!(res.iter().map(|r| r.bands.len()).sum::<usize>(), 21);
        assert_eq!(
            res[0].rect,
            Rect {
                x0: 0,
                y0: 0,
                x1: 65,
                y1: 97
            }
        );
        assert_eq!(res[2].bands.last().map(|b| b.index), Some(20));
    }
}
