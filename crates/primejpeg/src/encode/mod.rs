//! Codestream encoding and JP2 wrapping.

pub mod block;
mod census;
mod colour;
pub(crate) mod dwt;
pub mod input;
mod mq;
pub(crate) mod part2;
mod stream;
pub(crate) mod t1;
pub(crate) mod t2;
#[cfg(any(target_feature = "simd128", target_arch = "x86_64"))]
// Some operations serve only kernels of the `plus` feature.
#[allow(dead_code)]
mod unit;
mod write;

use crate::sched::lock;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Mutex, PoisonError};

use self::colour::Colour;
pub use self::part2::{DetailSplits, Extensions, Mct, MctKind};
use self::t1::CodedBlock;
use crate::Document;
use crate::api::View;
use crate::codestream::{BlockStyle, ComponentCoding, ComponentSiz, PocEntry, Progression, Siz};
use crate::decode::Image;
use crate::decode::dwt::{Kernel, Lifting};
use crate::decode::geom::{self, CodingShape, Orientation, Rect, Resolution, Synth};
use crate::error::{Error, Result};
use crate::io::rows::RowSource;

/// Target of one quality layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Layer {
    /// Every remaining coding pass.
    All,
    /// Cumulative codestream size in bytes.
    Bytes(u64),
    /// Distortion-length slope threshold.
    Slope(f64),
    /// Fraction of the size of the complete, all-passes codestream.
    Fraction(f64),
    /// Evenly spaced in slope between the sized layers on each side.
    Interpolated,
    /// Smallest size whose decoded image reaches this PSNR in dB, checked by decoding.
    Psnr(f64),
    /// Uncompressed size over this compression ratio.
    Ratio(f64),
}

/// How tiles are split into tile-parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TilePartSplit {
    /// One tile-part per resolution.
    Resolution,
    /// One tile-part per quality layer.
    Layer,
    /// One tile-part per component.
    Component,
}

/// Contrast sensitivity model by component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPreset {
    /// The luminance model for every component.
    Grey,
    /// The chroma model for components 1 and 2, with or without a colour transform.
    Chroma,
}

/// Amplitude weight of the subbands it matches; `None` matches any.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandWeight {
    /// Component.
    pub component: Option<usize>,
    /// Decomposition level, 1 for the finest; the LL band is at the coarsest level.
    pub level: Option<u32>,
    /// Subband.
    pub orientation: Option<Orientation>,
    /// Weight.
    pub weight: f64,
}

impl BandWeight {
    fn matches(&self, c: usize, level: u32, o: Orientation) -> bool {
        self.component.is_none_or(|k| k == c)
            && self.level.is_none_or(|l| l == level)
            && self.orientation.is_none_or(|x| x == o)
    }
}

/// Visual masking: detail in a block hides error, so rate control weighs its distortion by
/// `(1 + a / threshold)^-strength`, where `a` is the RMS of its coefficients in quantiser steps.
/// LL blocks keep full weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Masking {
    /// Activity, in quantiser steps, at which the discount reaches `2^-strength`.
    pub threshold: f64,
    /// Exponent of the discount.
    pub strength: f64,
}

impl Default for Masking {
    fn default() -> Masking {
        Masking {
            threshold: 8.0,
            strength: 0.5,
        }
    }
}

/// Constants of the quality step curve and of the contrast sensitivity model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QualityModel {
    /// Step at quality 100, as a fraction of one sample level.
    pub base: f64,
    /// Base-2 logarithm of the step growth per quality point.
    pub slope: f64,
    /// Spatial frequency of the finest subbands, in cycles per degree.
    pub frequency: f64,
    /// Frequency below which subbands keep full weight.
    pub peak: f64,
    /// Frequency multiplier for chroma components.
    pub chroma: f64,
    /// Smallest weight.
    pub floor: f64,
}

impl Default for QualityModel {
    fn default() -> QualityModel {
        QualityModel {
            base: 0.5,
            slope: 0.075,
            frequency: 0.75 * 30.0,
            peak: CSF_PEAK,
            chroma: 3.0,
            floor: 0.05,
        }
    }
}

impl QualityModel {
    /// Irreversible step for `quality` (0 to 100) at `precision` bits, as a fraction of the
    /// sample range.
    pub fn step(&self, quality: f64, precision: u32) -> f64 {
        self.base / 2f64.powi(precision as i32) * 2f64.powf((100.0 - quality) * self.slope)
    }

    /// Contrast sensitivity weight of a subband at decomposition `level`.
    pub fn weight(&self, chroma: bool, orientation: Orientation, level: u32) -> f64 {
        if orientation == Orientation::Ll {
            return 1.0;
        }
        let mut f = self.frequency / 2f64.powi(level as i32 - 1);
        if orientation == Orientation::Hh {
            f *= std::f64::consts::SQRT_2;
        }
        if chroma {
            f *= self.chroma;
        }
        if f <= self.peak {
            1.0
        } else {
            (csf(f) / csf(self.peak)).clamp(self.floor, 1.0)
        }
    }
}

/// Field sizes of TLM entries; `None` takes the smallest tile index field that fits and 4-byte
/// lengths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TlmStyle {
    /// Bytes per tile index: 0 when every tile has one tile-part and they come in tile order,
    /// 1 or 2.
    pub index: Option<u8>,
    /// Bytes per tile-part length: 2 or 4.
    pub length: Option<u8>,
}

/// Where packed packet headers go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packed {
    /// PPM marker segments in the main header.
    Main,
    /// PPT marker segments in each tile-part header.
    Tile,
}

/// Region of interest outline on the reference grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// Axis-aligned rectangle.
    Rect {
        /// Left edge.
        x: u32,
        /// Top edge.
        y: u32,
        /// Width.
        width: u32,
        /// Height.
        height: u32,
    },
    /// Axis-aligned ellipse.
    Ellipse {
        /// Centre x.
        cx: f64,
        /// Centre y.
        cy: f64,
        /// Horizontal radius.
        rx: f64,
        /// Vertical radius.
        ry: f64,
    },
}

impl Shape {
    fn contains(&self, x: f64, y: f64) -> bool {
        match *self {
            Shape::Rect {
                x: x0,
                y: y0,
                width,
                height,
            } => {
                x >= x0 as f64
                    && y >= y0 as f64
                    && x < x0 as f64 + width as f64
                    && y < y0 as f64 + height as f64
            }
            Shape::Ellipse { cx, cy, rx, ry } => {
                rx > 0.0 && ry > 0.0 && ((x - cx) / rx).powi(2) + ((y - cy) / ry).powi(2) <= 1.0
            }
        }
    }
}

/// A grey picture stretched over each component; samples brighter than the threshold are in
/// the region.
#[derive(Debug, Clone, PartialEq)]
pub struct Mask {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Brightness of each sample from 0 to 1, row after row.
    pub values: Vec<f32>,
    /// Brightness a sample must pass to be in the region.
    pub threshold: f32,
}

impl Mask {
    /// Whether sample (x, y) of a component `w` by `h` lies in the region, the mask being
    /// interpolated to that size.
    fn contains(&self, x: u32, y: u32, w: u32, h: u32) -> bool {
        let at = |v: u32, n: u32, m: u32| {
            ((v as f64 + 0.5) * m as f64 / n as f64 - 0.5).clamp(0.0, m as f64 - 1.0)
        };
        let (u, v) = (at(x, w, self.width), at(y, h, self.height));
        let (x0, y0) = (u as usize, v as usize);
        let (x1, y1) = (
            (x0 + 1).min(self.width as usize - 1),
            (y0 + 1).min(self.height as usize - 1),
        );
        let (fx, fy) = (u.fract() as f32, v.fract() as f32);
        let row = self.width as usize;
        let p = |x: usize, y: usize| self.values[y * row + x];
        let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
        let bottom = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
        top * (1.0 - fy) + bottom * fy > self.threshold
    }
}

/// Region of interest coded with the max-shift method.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Roi {
    /// Union of these shapes.
    pub shapes: Vec<Shape>,
    /// Masks, joined to the shapes.
    pub masks: Vec<Mask>,
    /// Components it applies to; empty for all.
    pub components: Vec<usize>,
    /// Distortion weight of the region in rate control, in place of shifting it above the
    /// background; a block counts in proportion to its samples inside the region.
    pub weight: Option<f64>,
    /// The subbands of this many coarsest decomposition levels count as inside the region.
    pub levels: u8,
    /// Least shift of the region above the background; the shift is larger where the
    /// background needs it.
    pub shift: u8,
}

/// Coding settings that replace the defaults for a tile or component; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Coding {
    /// Decomposition levels.
    pub levels: Option<u8>,
    /// Code-block width and height exponents.
    pub block: Option<(u8, u8)>,
    /// Precinct size exponents, highest resolution first.
    pub precincts: Option<Vec<(u8, u8)>>,
    /// Code-block style.
    pub modes: Option<BlockStyle>,
    /// Reversible 5/3 instead of irreversible 9/7.
    pub reversible: Option<bool>,
    /// Irreversible base step as a fraction of the sample range.
    pub step: Option<f64>,
    /// Guard bits.
    pub guard_bits: Option<u8>,
    /// Derived instead of expounded quantization.
    pub derived: Option<bool>,
}

/// Coding settings scoped to a tile, a component or both.
#[derive(Debug, Clone, PartialEq)]
pub struct Override {
    /// Tile index, or `None` for every tile.
    pub tile: Option<u32>,
    /// Component index, or `None` for every component.
    pub component: Option<usize>,
    /// Settings to apply.
    pub coding: Coding,
}

/// Encoder settings; the default is lossless 5/3 with five levels and 64x64 code-blocks.
#[derive(Debug, Clone)]
pub struct Options {
    /// Reversible 5/3 instead of irreversible 9/7.
    pub reversible: bool,
    /// Quality layers, lowest first.
    pub layers: Vec<Layer>,
    /// Decomposition levels.
    pub levels: u8,
    /// Image area offset on the reference grid.
    pub origin: (u32, u32),
    /// Tile size; `None` for a single tile.
    pub tile_size: Option<(u32, u32)>,
    /// Tile grid offset.
    pub tile_origin: (u32, u32),
    /// Horizontal and vertical sub-sampling per component; missing entries are 1x1.
    pub subsampling: Vec<(u8, u8)>,
    /// Code-block width and height exponents.
    pub block: (u8, u8),
    /// Code-block and precinct partitions start one sample later across and down (Part 2). In a
    /// band one sample longer than a multiple of the block size, the last block is then whole.
    pub anchor: (bool, bool),
    /// Precinct size exponents, highest resolution first; the last repeats. Empty for maximal precincts.
    pub precincts: Vec<(u8, u8)>,
    /// Progression order.
    pub progression: Progression,
    /// Code-block style.
    pub modes: BlockStyle,
    /// Colour transform on the first three components; `None` applies it when possible.
    pub mct: Option<bool>,
    /// Write SOP markers before packets.
    pub sop: bool,
    /// Write EPH markers after packet headers.
    pub eph: bool,
    /// Tile-part split.
    pub tile_parts: Option<TilePartSplit>,
    /// Write a TLM marker segment.
    pub tlm: bool,
    /// Write PLT marker segments.
    pub plt: bool,
    /// Field sizes of TLM entries.
    pub tlm_style: TlmStyle,
    /// Starts a new PLT marker segment where the packets of a tile-part move to another
    /// resolution, layer or component.
    pub plt_split: Option<TilePartSplit>,
    /// Write the packet lengths of every tile-part in the main header, as PLM marker
    /// segments. A tile-part whose lengths take over 255 bytes there is refused.
    pub plm: bool,
    /// Packet bytes after which a tile-part ends and the next packet starts another.
    pub tile_part_bytes: Option<u32>,
    /// Writes the first tile-part of every tile, then the second of every tile, and so on.
    pub interleave: bool,
    /// Comment marker text.
    pub comment: Option<String>,
    /// Guard bits.
    pub guard_bits: u8,
    /// Derived instead of expounded quantization.
    pub derived: bool,
    /// Irreversible base step as a fraction of the sample range. Without it or a quality: 1/256
    /// up to 8 bits, one sample up to 12 bits, 1/4096 past that.
    pub step: Option<f64>,
    /// Rsiz value; a profile value is checked against the output.
    pub rsiz: u16,
    /// Main header progression order changes.
    pub poc: Vec<PocEntry>,
    /// Tile header progression order changes, by tile.
    pub tile_poc: Vec<(u32, Vec<PocEntry>)>,
    /// Progression order per tile.
    pub tile_progression: Vec<(u32, Progression)>,
    /// Fewer quality layers for a tile: tile and its count. Its last layer takes everything the
    /// last layer of the image would, the ones before follow the image's first layers.
    pub tile_layers: Vec<(u32, u16)>,
    /// Tile and component coding overrides, applied in order.
    pub overrides: Vec<Override>,
    /// Packed packet headers.
    pub packed: Option<Packed>,
    /// Region of interest.
    pub roi: Option<Roi>,
    /// Irreversible step sizes from a quality of 0 to 100; excludes `step`.
    pub quality: Option<f64>,
    /// A quality factor above 0 to 100 read as JPEG's, by the JPEG 2000 Qfactor guideline
    /// (WG1 N101553): it scales a base step, and the guideline's visual weights fade toward 1
    /// from 65 to 97, so 100 is plain mean squared error at about half the digitising noise.
    /// Excludes `step` and `quality`.
    pub qfactor: Option<f64>,
    /// Weight subbands by contrast sensitivity.
    pub visual: bool,
    /// Contrast sensitivity model for the components; implies `visual`.
    pub weight_preset: Option<WeightPreset>,
    /// Amplitude weights of subbands; every matching weight applies. Distortion scales by the
    /// square of the weight, and with `quality` the step shrinks by it.
    pub band_weights: Vec<BandWeight>,
    /// Constants of the quality step curve and of the contrast sensitivity model.
    pub quality_model: QualityModel,
    /// Discount the distortion of busy blocks in rate control.
    pub masking: Option<Masking>,
    /// Irreversible steps rounded to the nearest power of two.
    pub pow2_steps: bool,
    /// Smallest and largest irreversible subband step, as fractions of the sample range.
    pub step_range: Option<(f64, f64)>,
    /// Irreversible steps of every subband in codestream order, each a fraction of the subband's
    /// nominal range (the sample range times the gain of the filters that made it); with derived
    /// quantisation the one of the lowest band only.
    pub abs_steps: Option<Vec<f64>>,
    /// Reversible range bits of every subband in codestream order, in place of the smallest that
    /// cannot overflow.
    pub abs_ranges: Option<Vec<u8>>,
    /// Irreversible steps made powers of two, for 16-bit fixed-point codecs, and coarsened until no
    /// subband needs over 15 magnitude bits with its guard bits.
    pub fix16: bool,
    /// Band weights scale irreversible steps even without `quality`.
    pub weighted_steps: bool,
    /// Float samples kept losslessly as the bit patterns of floats of this many bits and exponent
    /// bits, read as signed integers, instead of scaled to integers.
    pub float_format: Option<(u8, u8)>,
    /// JPX pixel formats (`pxfm`) by channel: channel and format word.
    pub pixel_formats: Vec<(u16, u16)>,
    /// Write a JPX file even where a JP2 one would do.
    pub jpx: bool,
    /// A JPX compositing layer for each component, showing it as grey, after the first layer the
    /// JP2 header describes.
    pub layer_per_component: bool,
    /// Worker threads; the output does not depend on it.
    pub threads: Option<usize>,
    /// JP2 enumerated colour space; sRGB or greyscale by component count when `None`.
    pub colour_space: Option<u32>,
    /// The component after the colour channels is alpha.
    pub alpha: bool,
    /// Serialized boxes written after the JP2 header box.
    pub boxes: Vec<u8>,
    /// ICC profile written as the JP2 colour specification in place of `colour_space`.
    pub icc: Option<Vec<u8>>,
    /// Further colour specifications after the first, each the body of a `colr` box.
    pub more_colours: Vec<Vec<u8>>,
    /// A palette the single component indexes: each channel's value per entry and the bits of
    /// every value, written as `pclr` and `cmap` boxes.
    pub palette: Option<(Vec<Vec<i32>>, u8)>,
    /// Capture resolution written in the JP2 header.
    pub resolution: Option<crate::jp2::Resolution>,
    /// Default display resolution written in the JP2 header.
    pub display: Option<crate::jp2::Resolution>,
    /// Byte targets set from the whole image, at the cost of a second pass over it. Otherwise
    /// blocks are coded in one pass and cut where a running slope estimate says nothing further
    /// can be kept. Either way the bytes are the same at every thread count.
    pub repeatable: bool,
    /// Two-pass rated saves keep the band samples of the first pass and code the second pass
    /// from them instead of reading and transforming the image again: faster, at the cost of
    /// holding every band sample in memory.
    pub keep_strips: bool,
    /// Part 2 extensions.
    pub part2: Extensions,
    /// Fraction a size or PSNR target may be missed by on the safe side, to stop searching early.
    pub rate_tolerance: f64,
    /// Codestream size limit over every layer target; a larger final layer is cut to it.
    pub max_bytes: Option<u64>,
    /// Code-block bytes allowed for resolutions 0 to `r`, by `r`, lowest resolution first:
    /// what a decoder reads for the image reduced to resolution `r`.
    pub resolution_caps: Vec<u64>,
    /// Resolution caps as `resolution_caps` but over one tile, one component or one tile's
    /// component: tile, component, caps.
    pub scoped_caps: Vec<(Option<u32>, Option<usize>, Vec<u64>)>,
    /// Components whose bytes count against another component's caps: component and, lowest
    /// resolution first, the component whose cap each resolution counts in (the last
    /// repeating). Their own caps then leave those resolutions to the others'.
    pub agg_caps: Vec<(usize, Vec<usize>)>,
    /// Fixed layer allocation in place of rate control: for each layer, lowest resolution first,
    /// the bit-planes of each band (LL, or HL, LH, HH) taken through that layer, counted from the
    /// band's top bit-plane; the last resolution repeats. Needs one `Layer::All` per layer.
    pub fixed_planes: Vec<Vec<[u8; 3]>>,
    /// `fixed_planes` count from the top bit of the component's depth instead, as the matrix
    /// of OpenJPEG's fixed allocation does: a block reaching above it has that many more.
    pub fixed_from_depth: bool,
    /// Samples deeper than this are rounded to this many bits before coding.
    pub target_bits: Option<u8>,
    /// Irreversible quantisation steps as (exponent, mantissa) per subband in codestream order,
    /// written as given.
    pub steps: Option<Vec<(u8, u16)>>,
    /// Image area corner (Xsiz, Ysiz) written in SIZ instead of the one the component sizes
    /// and sub-sampling give; it must give the same component sizes.
    pub extent: Option<(u32, u32)>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            reversible: true,
            layers: vec![Layer::All],
            levels: 5,
            origin: (0, 0),
            tile_size: None,
            tile_origin: (0, 0),
            subsampling: Vec::new(),
            block: (6, 6),
            anchor: (false, false),
            precincts: Vec::new(),
            progression: Progression::Lrcp,
            modes: BlockStyle(0),
            mct: None,
            sop: false,
            eph: false,
            tile_parts: None,
            tlm: false,
            plt: false,
            tlm_style: TlmStyle::default(),
            plt_split: None,
            plm: false,
            tile_part_bytes: None,
            interleave: false,
            comment: None,
            guard_bits: 2,
            derived: false,
            step: None,
            rsiz: 0,
            poc: Vec::new(),
            tile_poc: Vec::new(),
            tile_progression: Vec::new(),
            tile_layers: Vec::new(),
            overrides: Vec::new(),
            packed: None,
            roi: None,
            quality: None,
            qfactor: None,
            visual: false,
            weight_preset: None,
            band_weights: Vec::new(),
            quality_model: QualityModel::default(),
            masking: None,
            pow2_steps: false,
            step_range: None,
            abs_steps: None,
            abs_ranges: None,
            fix16: false,
            weighted_steps: false,
            float_format: None,
            pixel_formats: Vec::new(),
            jpx: false,
            layer_per_component: false,
            threads: None,
            colour_space: None,
            alpha: false,
            boxes: Vec::new(),
            icc: None,
            more_colours: Vec::new(),
            palette: None,
            resolution: None,
            display: None,
            repeatable: false,
            keep_strips: false,
            part2: Extensions::default(),
            rate_tolerance: 0.0,
            max_bytes: None,
            resolution_caps: Vec::new(),
            scoped_caps: Vec::new(),
            agg_caps: Vec::new(),
            fixed_planes: Vec::new(),
            fixed_from_depth: false,
            target_bits: None,
            steps: None,
            extent: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Eff {
    levels: u8,
    block: (u8, u8),
    precincts: Vec<(u8, u8)>,
    modes: BlockStyle,
    reversible: bool,
    step: Option<f64>,
    guard: u8,
    derived: bool,
    splits: Vec<u8>,
    atk: Option<u8>,
    bypass: u8,
    anchor: (u32, u32),
    detail: Option<DetailSplits>,
    sso: Option<(u8, u8)>,
    overlap: Option<(bool, bool)>,
    trellis: bool,
}

type QuantKey = (u8, bool, Option<u64>, u8, bool);

impl Eff {
    fn apply(&mut self, c: &Coding) {
        if let Some(v) = c.levels {
            self.levels = v;
        }
        if let Some(v) = c.block {
            self.block = v;
        }
        if let Some(v) = &c.precincts {
            self.precincts = v.clone();
        }
        if let Some(v) = c.modes {
            self.modes = v;
        }
        if let Some(v) = c.reversible {
            self.reversible = v;
        }
        if let Some(v) = c.step {
            self.step = Some(v);
        }
        if let Some(v) = c.guard_bits {
            self.guard = v;
        }
        if let Some(v) = c.derived {
            self.derived = v;
        }
    }

    fn validate(&self) -> Result<()> {
        let bad = |d: String| Err(Error::invalid("encoder options", d));
        if self.levels > 32 {
            return bad(format!("{} decomposition levels", self.levels));
        }
        let (bw, bh) = self.block;
        if !(2..=10).contains(&bw) || !(2..=10).contains(&bh) || bw + bh > 12 {
            return bad(format!("code-block size 2^{bw} x 2^{bh}"));
        }
        if self.guard > 7 {
            return bad(format!("{} guard bits", self.guard));
        }
        if self.modes.0 & 0x80 != 0 {
            return bad(
                "mixed HT and classic code-blocks are not supported by this encoder".into(),
            );
        }
        if self.precincts.iter().any(|&(x, y)| x > 15 || y > 15) {
            return bad("precinct sizes above 2^15".into());
        }
        if let Some(s) = self.step
            && !(s > 0.0 && s.is_finite())
        {
            return bad(format!("step size {s}"));
        }
        if self.derived && !self.splits.is_empty() {
            return bad("derived quantization needs every level split both ways".into());
        }
        if self.bypass > 3 {
            return bad(format!("bypass start {}", self.bypass));
        }
        Ok(())
    }

    fn coding(&self) -> (ComponentCoding, bool) {
        let nl = self.levels as usize;
        let defined = !self.precincts.is_empty();
        let precincts = (0..=nl)
            .map(|r| {
                if !defined {
                    return (15, 15);
                }
                let i = (nl - r).min(self.precincts.len() - 1);
                let (x, y) = self.precincts[i];
                if r == 0 {
                    (x.min(15), y.min(15))
                } else {
                    (x.clamp(1, 15), y.clamp(1, 15))
                }
            })
            .collect();
        (
            ComponentCoding {
                levels: self.levels,
                decomposition_index: (!self.splits.is_empty()).then_some(1),
                sso: self
                    .sso
                    .map_or(0, |(x, y)| 0x8000 | u16::from(y) << 4 | u16::from(x))
                    | self
                        .overlap
                        .map_or(0, |(h, v)| 0x4000 | u16::from(v) << 13 | u16::from(h) << 12),
                sxcod: self.bypass as u16,
                block_width_exp: self.block.0,
                block_height_exp: self.block.1,
                block_style: self.style(),
                transform: self.atk.unwrap_or(u8::from(self.reversible)),
                precincts,
            },
            defined,
        )
    }

    fn style(&self) -> BlockStyle {
        if self.modes.ht() {
            BlockStyle(0x40 | (self.modes.0 & 0x08))
        } else if self.bypass > 0 {
            BlockStyle(self.modes.0 | 0x01)
        } else {
            self.modes
        }
    }

    fn resolutions(&self, tcr: Rect) -> Vec<Resolution> {
        let (coding, _) = self.coding();
        let (depth, splits) = self
            .detail
            .as_ref()
            .map_or((&[][..], &[][..]), |d| (&d.depth[..], &d.splits[..]));
        let levels = geom::decomposition(self.levels as u32, &self.splits, depth, splits);
        geom::shaped_resolutions(
            tcr,
            &CodingShape {
                anchor: self.anchor,
                levels: &levels,
                precincts: &coding.precincts,
                xcb: coding.block_width_exp as u32,
                ycb: coding.block_height_exp as u32,
            },
        )
    }

    /// Orientation, decomposition level, synthesis norm and gain bits of each subband, in
    /// codestream order.
    fn bands(&self) -> Vec<(Orientation, u32, f64, u32)> {
        if self.detail.is_some() {
            return self.split_bands();
        }
        let rev = self.reversible;
        let norm = |x: (u32, bool), y: (u32, bool)| {
            dwt::axis_norm(x.0, x.1, rev) * dwt::axis_norm(y.0, y.1, rev)
        };
        let (mut hx, mut hy) = (0, 0);
        let mut details = Vec::new();
        for l in geom::decomposition(self.levels as u32, &self.splits, &[], &[]) {
            let (dx, dy) = geom::split_dirs(l.split);
            let kinds: &[Orientation] = match l.split {
                1 => &[Orientation::Hl, Orientation::Lh, Orientation::Hh],
                2 => &[Orientation::Hl],
                _ => &[Orientation::Lh],
            };
            let (x, y) = (hx + dx, hy + dy);
            details.push(
                kinds
                    .iter()
                    .map(|&o| {
                        let xh = matches!(o, Orientation::Hl | Orientation::Hh);
                        let yh = matches!(o, Orientation::Lh | Orientation::Hh);
                        (
                            o,
                            (x + y).div_ceil(2),
                            norm((x, xh), (y, yh)),
                            o.gain_bits(),
                        )
                    })
                    .collect::<Vec<_>>(),
            );
            (hx, hy) = (x, y);
        }
        let ll = (
            Orientation::Ll,
            (hx + hy).div_ceil(2),
            norm((hx, false), (hy, false)),
            0,
        );
        std::iter::once(ll)
            .chain(details.into_iter().rev().flatten())
            .collect()
    }

    /// [`Eff::bands`] of a decomposition with split detail subbands, from the low and high
    /// passes along each axis on the way to every subband.
    fn split_bands(&self) -> Vec<(Orientation, u32, f64, u32)> {
        let side = 1 << 16;
        let res = self.resolutions(Rect {
            x0: 0,
            y0: 0,
            x1: side,
            y1: side,
        });
        let dirs: Vec<(u32, u32)> = res
            .iter()
            .map(|r| match &r.synth {
                Some(Synth::Split(split, ..)) => geom::split_dirs(*split),
                _ => (0, 0),
            })
            .collect();
        let tail = |r: usize, axis: usize| -> Vec<bool> {
            dirs[r + 1..]
                .iter()
                .filter(|d| [d.0, d.1][axis] == 1)
                .map(|_| false)
                .collect()
        };
        let mut out = Vec::new();
        let ll = &res[0].bands[0];
        out.push((
            Orientation::Ll,
            ll.level,
            path_norm(&tail(0, 0), self.reversible) * path_norm(&tail(0, 1), self.reversible),
            ll.gain,
        ));
        for (r, rr) in res.iter().enumerate().skip(1) {
            let mut paths = vec![(Vec::new(), Vec::new()); rr.bands.len()];
            if let Some(node) = &rr.synth {
                walk(node, &mut Vec::new(), &mut Vec::new(), &mut paths);
            }
            for (b, (x, y)) in rr.bands.iter().zip(paths) {
                let path = |mut p: Vec<bool>, axis| {
                    p.reverse();
                    p.extend(tail(r, axis));
                    path_norm(&p, self.reversible)
                };
                out.push((b.orientation, b.level, path(x, 0) * path(y, 1), b.gain));
            }
        }
        out
    }

    fn quant_key(&self) -> QuantKey {
        (
            self.levels,
            self.reversible,
            self.step.map(f64::to_bits),
            self.guard,
            self.derived,
        )
    }
}

impl Options {
    fn eff(&self, tile: Option<u32>, comp: Option<usize>) -> Eff {
        let mut e = Eff {
            levels: self.levels,
            block: self.block,
            precincts: self.precincts.clone(),
            modes: self.modes,
            reversible: self.reversible,
            step: self.step,
            guard: self.guard_bits,
            derived: self.derived,
            splits: self.part2.splits.clone(),
            atk: self.part2.kernel.as_ref().map(|k| k.index),
            bypass: self.part2.bypass,
            anchor: (u32::from(self.anchor.0), u32::from(self.anchor.1)),
            detail: self.part2.detail_splits.clone(),
            sso: self.part2.sso,
            overlap: self.part2.tile_overlap,
            trellis: self.part2.trellis,
        };
        let mut scopes = Vec::new();
        if comp.is_some() {
            scopes.push((None, comp));
        }
        if tile.is_some() {
            scopes.push((tile, None));
            if comp.is_some() {
                scopes.push((tile, comp));
            }
        }
        for scope in scopes {
            for o in &self.overrides {
                if (o.tile, o.component) == scope {
                    e.apply(&o.coding);
                }
            }
        }
        if !e.splits.is_empty() {
            e.levels = e.splits.len() as u8;
        }
        e
    }

    fn tile_has_cod(&self, t: u32) -> bool {
        self.overrides
            .iter()
            .any(|o| o.tile == Some(t) && o.component.is_none())
            || self.tile_progression.iter().any(|(x, _)| *x == t)
            || self.tile_layers.iter().any(|(x, _)| *x == t)
    }

    /// Quality layers of tile `t`.
    fn layers_for(&self, t: u32) -> usize {
        let all = self.layers.len();
        self.tile_layers
            .iter()
            .rev()
            .find(|(x, _)| *x == t)
            .map_or(all, |(_, n)| (*n as usize).clamp(1, all))
    }

    fn progression_for(&self, t: u32) -> Progression {
        self.tile_progression
            .iter()
            .rev()
            .find(|(x, _)| *x == t)
            .map_or(self.progression, |(_, p)| *p)
    }

    fn poc_for(&self, t: u32) -> Option<&[PocEntry]> {
        self.tile_poc
            .iter()
            .rev()
            .find(|(x, _)| *x == t)
            .map(|(_, p)| p.as_slice())
    }
}

#[derive(Default)]
pub(crate) struct Block {
    coded: CodedBlock,
    zero: u32,
    cuts: Vec<u32>,
    hull: Vec<(u32, f64)>,
    weight: f64,
    ht: bool,
}

pub(crate) struct PrecinctBand {
    wide: usize,
    high: usize,
    blocks: Vec<Block>,
}

pub(crate) struct TileComponent {
    dx: u32,
    dy: u32,
    coding: ComponentCoding,
    defined: bool,
    quant: Quant,
    resolutions: Vec<Resolution>,
    precincts: Vec<Vec<Vec<PrecinctBand>>>,
}

pub(crate) struct TileCod {
    coding: ComponentCoding,
    defined: bool,
    quant: Quant,
}

pub(crate) struct Tile {
    rect: Rect,
    layers: usize,
    progression: Progression,
    cod: Option<TileCod>,
    poc: Option<Vec<PocEntry>>,
    components: Vec<TileComponent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Quant {
    guard: u8,
    style: u8,
    steps: Vec<(u8, u16)>,
}

pub(crate) struct Plan {
    siz: Siz,
    mct: bool,
    part2: Option<(Vec<u8>, bool)>,
    detail: bool,
    main_cod: (ComponentCoding, bool),
    main_comp: Vec<(ComponentCoding, bool)>,
    main_quant: Vec<Quant>,
    roi: Vec<u8>,
    tiles: Vec<Tile>,
    first_tile: u16,
}

enum Samples {
    Empty,
    Int(Vec<i32>),
    /// Reversible samples of components of 30 bits and more, whose coefficients outgrow 32.
    Long(Vec<i64>),
    Float(Vec<f32>),
    Short(Vec<i16>),
    /// Float samples quantised as [`block::Src::Quant`] holds them.
    Quant(Vec<i16>),
}

struct BandData {
    rect: Rect,
    orientation: Orientation,
    index: usize,
    samples: Samples,
    mask: Option<Vec<u8>>,
    peak: f64,
}

fn bit_len(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// Bits of a component from which reversible coefficients are kept in 64 bits.
const DEEP: u8 = 30;

/// Whether reversible coefficients of component `c` are kept in 64 bits.
fn deep(siz: &Siz, c: usize) -> bool {
    siz.components[c].precision >= DEEP
}

/// The quality factor's weight exponent and its scaled modulation `alpha * M`, by the JPEG 2000
/// Qfactor guideline (WG1 N101553): nominal weights below 65, none from 97, a logarithmic
/// transition in `M` between.
fn qfactor_fade(q: f64) -> (f64, f64) {
    let m = |q: f64| {
        if q < 50.0 {
            50.0 / q
        } else {
            2.0 * (1.0 - q / 100.0)
        }
    };
    let (a0, a1, t0, t1) = (0.04f64, 0.10f64, m(65.0), m(97.0));
    let mq = m(q);
    let e = if q <= 65.0 {
        1.0
    } else if q >= 97.0 {
        0.0
    } else {
        (mq.ln() - t1.ln()) / (t0.ln() - t1.ln())
    };
    (e, a1 * (a0 / a1).powf(e) * mq)
}

/// The square root of the guideline's nominal visual weight of a band of `level` (1 the finest) in
/// luminance (0), Cb (1) or Cr (2) sub-sampled by `sub`: Table 2, shifted a level along each
/// halved axis and scaled by the gain of up-sampling it back (Tables 3 and 4).
fn qfactor_weight(kind: usize, o: Orientation, level: u32, sub: (u8, u8)) -> f64 {
    const HH: [[f64; 5]; 3] = [
        [0.0901, 0.7018, 1.0, 1.0, 1.0],
        [0.0263, 0.1362, 0.3346, 0.5444, 0.7078],
        [0.0773, 0.2598, 0.5040, 0.7220, 0.8769],
    ];
    const SIDE: [[f64; 5]; 3] = [
        [0.2758, 0.8378, 1.0, 1.0, 1.0],
        [0.0863, 0.2564, 0.4691, 0.6523, 0.7797],
        [0.1835, 0.4130, 0.6464, 0.8254, 0.9424],
    ];
    let table = |diagonal: bool, level: u32| match level {
        1..=5 => [SIDE, HH][diagonal as usize][kind][level as usize - 1],
        _ => 1.0,
    };
    if o == Orientation::Ll {
        return match sub {
            (2, 2) => 2.0,
            (2, 1) | (1, 2) => std::f64::consts::SQRT_2,
            _ => 1.0,
        };
    }
    // Which axes a band is high-pass along: HL across, LH down.
    let across = matches!(o, Orientation::Hl | Orientation::Hh);
    let down = matches!(o, Orientation::Lh | Orientation::Hh);
    match sub {
        (2, 2) => 2.0 * table(o == Orientation::Hh, level + 1),
        (2, 1) | (1, 2) => {
            let halved_high = if sub.0 == 2 { across } else { down };
            let w = if o == Orientation::Hh {
                table(false, level)
            } else if halved_high {
                table(false, level + 1)
            } else {
                table(false, level)
            };
            std::f64::consts::SQRT_2 * w
        }
        _ => table(o == Orientation::Hh, level),
    }
}

fn step_bits(delta: f64, range: u32) -> (u8, u16, f64) {
    let mut e = delta.log2().floor() as i32;
    let mut mu = ((delta / 2f64.powi(e) - 1.0) * 2048.0).round() as i32;
    if mu >= 2048 {
        e += 1;
        mu = 0;
    }
    let eps = (range as i32 - e).clamp(0, 31);
    let mu = mu.clamp(0, 2047) as u16;
    let actual = 2f64.powi(range as i32 - eps) * (1.0 + mu as f64 / 2048.0);
    (eps as u8, mu, actual)
}

const CSF_PEAK: f64 = 8.0;

fn csf(f: f64) -> f64 {
    2.6 * (0.0192 + 0.114 * f) * (-(0.114 * f).powf(1.1)).exp()
}

/// Contrast sensitivity weight of a subband at decomposition `level`, by the default model.
pub fn visual_weight(chroma: bool, orientation: Orientation, level: u32) -> f64 {
    QualityModel::default().weight(chroma, orientation, level)
}

/// Irreversible step size for `quality` (0 to 100) at `precision` bits, by the default model.
pub fn quality_step(quality: f64, precision: u32) -> f64 {
    QualityModel::default().step(quality, precision)
}

fn validate(image: &Image, opts: &Options, loaded: bool) -> Result<Siz> {
    let bad = |d: String| Err(Error::invalid("encoder options", d));
    let n = image.components.len();
    if n == 0 || n > 16384 {
        return bad(format!("{n} components"));
    }
    if opts.layers.is_empty() || opts.layers.len() > 65535 {
        return bad(format!("{} quality layers", opts.layers.len()));
    }
    if !(0.0..1.0).contains(&opts.rate_tolerance) {
        return bad(format!("rate tolerance {}", opts.rate_tolerance));
    }
    for (l, layer) in opts.layers.iter().enumerate() {
        match *layer {
            Layer::Psnr(db) if !(db > 0.0 && db.is_finite()) => {
                return bad(format!("PSNR target {db}"));
            }
            Layer::Ratio(r) if !(r >= 1.0 && r.is_finite()) => {
                return bad(format!("compression ratio {r}"));
            }
            _ => {}
        }
        if *layer == Layer::Interpolated {
            let anchor = |i: Option<&Layer>| {
                matches!(
                    i,
                    Some(Layer::Bytes(_) | Layer::Fraction(_) | Layer::Slope(_) | Layer::Psnr(_))
                )
            };
            let before = opts.layers[..l]
                .iter()
                .rev()
                .find(|x| **x != Layer::Interpolated);
            let after = opts.layers[l + 1..]
                .iter()
                .find(|x| **x != Layer::Interpolated);
            if !anchor(before) || !anchor(after) {
                return bad("an interpolated layer needs a sized layer on each side".into());
            }
        }
    }
    if let Some(q) = opts.quality {
        if !(0.0..=100.0).contains(&q) {
            return bad(format!("quality {q} is outside 0 to 100"));
        }
        if opts.step.is_some() {
            return bad("quality and step cannot be combined".into());
        }
    }
    if let Some(q) = opts.qfactor {
        if !(q > 0.0 && q <= 100.0) {
            return bad(format!("quality factor {q} is outside 0 to 100"));
        }
        if opts.step.is_some() || opts.quality.is_some() {
            return bad("a quality factor takes no step or quality".into());
        }
    }
    let sub = |c: usize| opts.subsampling.get(c).copied().unwrap_or((1, 1));
    let first = &image.components[0];
    let (dx0, dy0) = sub(0);
    if dx0 == 0 || dy0 == 0 {
        return bad("zero sub-sampling".into());
    }
    let (x0, y0) = opts.origin;
    let (width, height) = match opts.extent {
        Some((w, h)) => (w as u64, h as u64),
        None => (
            x0 as u64 + first.width as u64 * dx0 as u64,
            y0 as u64 + first.height as u64 * dy0 as u64,
        ),
    };
    if width <= x0 as u64 || height <= y0 as u64 {
        return bad("the extent ends before the origin".into());
    }
    let mut components = Vec::with_capacity(n);
    for (c, comp) in image.components.iter().enumerate() {
        let (dx, dy) = sub(c);
        if dx == 0 || dy == 0 {
            return bad("zero sub-sampling".into());
        }
        if !(1..=32).contains(&comp.precision) {
            return bad(format!("component {c} has {} bits", comp.precision));
        }
        components.push(ComponentSiz {
            precision: comp.precision,
            signed: comp.signed,
            dx,
            dy,
        });
        if loaded && comp.data.len() != comp.width as usize * comp.height as usize {
            return bad(format!("component {c} has the wrong number of samples"));
        }
    }
    let (width, height) = (
        width.min(u32::MAX as u64) as u32,
        height.min(u32::MAX as u64) as u32,
    );
    let (tx0, ty0) = opts.tile_origin;
    let (tw, th) = opts.tile_size.unwrap_or((width - tx0, height - ty0));
    let siz = Siz {
        rsiz: opts.rsiz,
        width,
        height,
        x0,
        y0,
        tile_width: tw,
        tile_height: th,
        tile_x0: tx0,
        tile_y0: ty0,
        components,
        overlap: opts.part2.tile_overlap,
    };
    // Tiles that reach left or up start a sample before their grid (T.801 I-46, I-47).
    let (right, down) = opts.part2.tile_overlap.unwrap_or((true, true));
    if tw == 0
        || th == 0
        || tx0 as u64 > x0 as u64 + u64::from(!right)
        || ty0 as u64 > y0 as u64 + u64::from(!down)
        || tx0 as u64 + tw as u64 <= x0 as u64
        || ty0 as u64 + th as u64 <= y0 as u64
        || width > 0x7FFF_FFFF
        || height > 0x7FFF_FFFF
    {
        return bad("tile grid does not cover the image".into());
    }
    let tiles = siz.tile_count();
    if tiles > 65535 {
        return bad(format!("{tiles} tiles"));
    }
    for (c, comp) in image.components.iter().enumerate() {
        if siz.component_width(c) != comp.width || siz.component_height(c) != comp.height {
            return bad(format!(
                "component {c} is {}x{} but the sub-sampling needs {}x{}",
                comp.width,
                comp.height,
                siz.component_width(c),
                siz.component_height(c)
            ));
        }
    }
    let tile_ok = |t: &u32| (*t as u64) < tiles;
    for o in &opts.overrides {
        if o.tile.is_some_and(|t| !tile_ok(&t)) || o.component.is_some_and(|c| c >= n) {
            return bad("a coding override names a tile or component that does not exist".into());
        }
    }
    if opts.tile_progression.iter().any(|(t, _)| !tile_ok(t))
        || opts.tile_poc.iter().any(|(t, _)| !tile_ok(t))
    {
        return bad("a tile progression names a tile that does not exist".into());
    }
    for entries in std::iter::once(&opts.poc).chain(opts.tile_poc.iter().map(|(_, p)| p)) {
        if entries.len() > 255 {
            return bad("more than 255 progression changes".into());
        }
        for e in entries {
            if e.resolution_start >= e.resolution_end
                || e.component_start as usize >= e.component_end as usize
                || e.layer_end == 0
                || e.resolution_end > 33
                || e.component_end as usize > if n < 257 { 256 } else { n }
            {
                return bad(format!("progression change {e:?}"));
            }
        }
    }
    if let Some(roi) = &opts.roi {
        if roi.components.iter().any(|&c| c >= n) {
            return bad("a region names a component that does not exist".into());
        }
        if roi.masks.iter().any(|m| {
            m.width == 0 || m.height == 0 || m.values.len() != m.width as usize * m.height as usize
        }) {
            return bad("a region mask's size does not match its samples".into());
        }
    }
    Ok(siz)
}

/// Single sample overlap of a tile-component: the kernel's lifting steps, and the width and
/// height of its cells in the tile-component.
type Sso = (Lifting, (u32, u32));

fn forward(
    resolutions: &[Resolution],
    samples: Samples,
    kernel: Option<&Lifting>,
    sso: Option<&Sso>,
) -> Vec<(Rect, Orientation, Samples)> {
    match samples {
        Samples::Int(d) => decompose(resolutions, d, Samples::Int, kernel, sso),
        Samples::Long(d) => decompose(resolutions, d, Samples::Long, kernel, sso),
        Samples::Float(d) => decompose(resolutions, d, Samples::Float, kernel, sso),
        Samples::Short(d) => {
            let d = d.into_iter().map(i32::from).collect();
            decompose(resolutions, d, Samples::Int, kernel, sso)
        }
        Samples::Empty | Samples::Quant(_) => unreachable!("only full bands are lifted"),
    }
}

fn decompose<T: dwt::Lift>(
    resolutions: &[Resolution],
    mut cur: Vec<T>,
    wrap: fn(Vec<T>) -> Samples,
    kernel: Option<&Lifting>,
    sso: Option<&Sso>,
) -> Vec<(Rect, Orientation, Samples)> {
    let mut out = Vec::new();
    // The cells halve with every split that halves their direction (T.801 I.3.2.1).
    let mut cells = sso.map(|s| s.1);
    for r in (1..resolutions.len()).rev() {
        let res = &resolutions[r];
        let b = &res.bands;
        if let (Some((l, _)), Some((cx, cy))) = (sso, cells) {
            let split = match res.synth {
                Some(Synth::Split(split, ..)) => split,
                _ => 1,
            };
            let wide: Vec<T::Work> = cur.iter().map(|&v| v.widen()).collect();
            let rows = |buf: &mut [T::Work], i0: u32| T::sso(l, buf, i0, cx.max(1));
            let cols = |buf: &mut [T::Work], i0: u32| T::sso(l, buf, i0, cy.max(1));
            let mut parts = dwt::forward_split_two(&wide, res.rect, split, rows, cols)
                .into_iter()
                .map(|p| p.into_iter().map(T::narrow).collect::<Vec<T>>());
            cur = parts.next().expect("low part");
            let details: Vec<Vec<T>> = parts.collect();
            for (band, data) in b.iter().zip(details).rev() {
                out.push((band.rect, band.orientation, wrap(data)));
            }
            let (across, down) = geom::split_dirs(split);
            cells = Some((cx >> across, cy >> down));
            continue;
        }
        if let Some(node @ Synth::Split(_, _, parts)) = &res.synth
            && parts.iter().any(|p| matches!(p, Synth::Split(..)))
        {
            let wide: Vec<T::Work> = cur.iter().map(|&v| v.widen()).collect();
            let line = |buf: &mut [T::Work], i0: u32| match kernel {
                Some(k) => T::lifting(k, buf, i0),
                None => T::line(buf, i0),
            };
            let mut found: Vec<Option<Vec<T>>> = b.iter().map(|_| None).collect();
            let mut lower = None;
            split_parts(node, wide, &line, T::narrow, &mut found, &mut lower);
            cur = lower.expect("low part");
            for (band, data) in b.iter().zip(found).rev() {
                out.push((band.rect, band.orientation, wrap(data.expect("subband"))));
            }
            continue;
        }
        let split = match res.synth {
            Some(Synth::Split(split, ..)) => split,
            _ => 1,
        };
        if split == 1 && kernel.is_none() {
            let rects = [resolutions[r - 1].rect, b[0].rect, b[1].rect, b[2].rect];
            let s = dwt::forward_2d(&cur, res.rect, rects);
            for (band, data) in b.iter().zip([s.hl, s.lh, s.hh]).rev() {
                out.push((band.rect, band.orientation, wrap(data)));
            }
            cur = s.ll;
            continue;
        }
        let wide: Vec<T::Work> = cur.iter().map(|&v| v.widen()).collect();
        let line = |buf: &mut [T::Work], i0: u32| match kernel {
            Some(k) => T::lifting(k, buf, i0),
            None => T::line(buf, i0),
        };
        let mut parts = dwt::forward_split(&wide, res.rect, split, line)
            .into_iter()
            .map(|p| p.into_iter().map(T::narrow).collect::<Vec<T>>());
        cur = parts.next().expect("low part");
        let details: Vec<Vec<T>> = parts.collect();
        for (band, data) in b.iter().zip(details).rev() {
            out.push((band.rect, band.orientation, wrap(data)));
        }
    }
    out.push((resolutions[0].rect, Orientation::Ll, wrap(cur)));
    out.reverse();
    out
}

/// Splits `data` as `node` does, down to its subbands and the next lower resolution.
fn split_parts<W: Copy + Default, T>(
    node: &Synth,
    data: Vec<W>,
    line: &impl Fn(&mut [W], u32),
    narrow: fn(W) -> T,
    bands: &mut [Option<Vec<T>>],
    lower: &mut Option<Vec<T>>,
) {
    match node {
        Synth::Split(split, rect, parts) => {
            for (part, piece) in parts
                .iter()
                .zip(dwt::forward_split(&data, *rect, *split, line))
            {
                split_parts(part, piece, line, narrow, bands, lower);
            }
        }
        Synth::Band(i) => bands[*i] = Some(data.into_iter().map(narrow).collect()),
        Synth::Lower => *lower = Some(data.into_iter().map(narrow).collect()),
    }
}

/// Records the low (false) and high (true) passes along each axis from a resolution's split
/// down to each of its subbands, outermost first.
fn walk(node: &Synth, x: &mut Vec<bool>, y: &mut Vec<bool>, out: &mut [(Vec<bool>, Vec<bool>)]) {
    match node {
        Synth::Band(i) => out[*i] = (x.clone(), y.clone()),
        Synth::Lower => {}
        Synth::Split(split, _, parts) => {
            for (j, part) in parts.iter().enumerate() {
                let (hx, hy) = match (*split, j) {
                    (1, 1) => (Some(true), Some(false)),
                    (1, 2) => (Some(false), Some(true)),
                    (1, 3) => (Some(true), Some(true)),
                    (1, _) => (Some(false), Some(false)),
                    (2, j) => (Some(j == 1), None),
                    (3, j) => (None, Some(j == 1)),
                    _ => (None, None),
                };
                let (nx, ny) = (x.len(), y.len());
                x.extend(hx);
                y.extend(hy);
                walk(part, x, y, out);
                x.truncate(nx);
                y.truncate(ny);
            }
        }
    }
}

/// Synthesis gain along one axis of a coefficient reached by `path`, coarsest pass first: low
/// (false) or high (true) at each step.
fn path_norm(path: &[bool], reversible: bool) -> f64 {
    const CAP: usize = 14;
    if path.len() > CAP && path[CAP..].iter().all(|&h| !h) {
        let a = path_norm(&path[..CAP], reversible);
        let b = path_norm(&path[..CAP - 1], reversible);
        return a * (a / b).powi((path.len() - CAP) as i32);
    }
    let mut cur = vec![0f64; 16];
    cur[8] = 1.0;
    for &high in path {
        let mut next = vec![0f64; cur.len() * 2];
        for (k, v) in cur.iter().enumerate() {
            next[2 * k + usize::from(high)] = *v;
        }
        let n = next.len() as isize;
        let mirror = |mut j: isize| -> usize {
            loop {
                if j < 0 {
                    j = -j;
                } else if j >= n {
                    j = 2 * (n - 1) - j;
                } else {
                    return j as usize;
                }
            }
        };
        let lifts: &[(isize, f64)] = if reversible {
            &[(0, -0.25), (1, 0.5)]
        } else {
            use crate::decode::dwt::{ALPHA, BETA, DELTA, GAMMA, K};
            for (k, v) in next.iter_mut().enumerate() {
                *v *= if k % 2 == 0 { K } else { 1.0 / K };
            }
            &[(0, -DELTA), (1, -GAMMA), (0, -BETA), (1, -ALPHA)]
        };
        for &(start, coeff) in lifts {
            let mut k = start;
            while k < n {
                next[k as usize] += coeff * (next[mirror(k - 1)] + next[mirror(k + 1)]);
                k += 2;
            }
        }
        cur = next;
    }
    cur.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn forward_mask(resolutions: &[Resolution], mask: Vec<u8>, reversible: bool) -> Vec<Vec<u8>> {
    let nl = resolutions.len() - 1;
    let line = if reversible {
        dwt::mask_53
    } else {
        dwt::mask_97
    };
    let mut out = Vec::new();
    let mut cur = mask;
    for r in (1..=nl).rev() {
        let s = dwt::forward_lines(&cur, resolutions[r].rect, line);
        out.extend([s.hh, s.lh, s.hl]);
        cur = s.ll;
    }
    out.push(cur);
    out.reverse();
    out
}

struct Plane<'a> {
    rect: Rect,
    data: &'a [i32],
    first: usize,
    stride: usize,
    shift: i32,
    float: bool,
    /// Rows already level shifted and colour transformed: integers, or `f32` bits for an
    /// irreversible component.
    ready: bool,
}

impl Plane<'_> {
    fn new<'a>(image: &'a Image, siz: &Siz, tile: Rect, c: usize, float: bool) -> Plane<'a> {
        let comp = &image.components[c];
        let cs = &siz.components[c];
        let rect = geom::tile_component_rect(tile, cs.dx, cs.dy);
        let ox = siz.x0.div_ceil(cs.dx as u32);
        let oy = siz.y0.div_ceil(cs.dy as u32);
        let stride = comp.width as usize;
        let at = (rect.y0 - oy) as usize * stride + (rect.x0 - ox) as usize;
        Plane {
            rect,
            data: &comp.data[at.min(comp.data.len())..],
            first: 0,
            stride,
            shift: if comp.signed {
                0
            } else {
                1 << (comp.precision - 1)
            },
            float,
            ready: false,
        }
    }

    fn row(&self, y: usize) -> &[i32] {
        &self.data[(y - self.first) * self.stride..][..self.rect.width() as usize]
    }

    /// Sample `s` level shifted in 64 bits, as a component of 30 bits and more needs: an
    /// unsigned one may fill all 32 bits of `s`.
    fn deep(&self, s: i32) -> i64 {
        match self.shift {
            0 => s as i64,
            k => s as u32 as i64 - k as u32 as i64,
        }
    }
}

/// Runs `f` compiled for the widest vector unit the CPU has.
pub(crate) fn simd<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    if crate::decode::simd::cap() >= 1 && is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        // SAFETY: the features the function enables were detected just above.
        return unsafe { avx2(f) };
    }
    f()
}

fn level_shift(p: &Plane, out: &mut Samples) {
    let w = (p.rect.width() as usize).max(1);
    if p.float {
        let f = |s: i32| f32::from_bits(s as u32);
        match out {
            Samples::Empty => {}
            Samples::Int(o) => o.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
                for (o, &s) in o.iter_mut().zip(p.row(y)) {
                    *o = f(s).round() as i32;
                }
            }),
            Samples::Long(o) => o.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
                for (o, &s) in o.iter_mut().zip(p.row(y)) {
                    *o = f(s).round() as i64;
                }
            }),
            Samples::Float(o) => o.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
                for (o, &s) in o.iter_mut().zip(p.row(y)) {
                    *o = f(s);
                }
            }),
            _ => {}
        }
        return;
    }
    match out {
        Samples::Empty => {}
        Samples::Int(o) => o.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
            simd(
                #[inline(always)]
                || {
                    for (o, &s) in o.iter_mut().zip(p.row(y)) {
                        *o = s - p.shift;
                    }
                },
            )
        }),
        Samples::Long(o) => o.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
            for (o, &s) in o.iter_mut().zip(p.row(y)) {
                *o = p.deep(s);
            }
        }),
        Samples::Float(o) => o.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
            simd(
                #[inline(always)]
                || {
                    for (o, &s) in o.iter_mut().zip(p.row(y)) {
                        *o = s.wrapping_sub(p.shift) as f32;
                    }
                },
            )
        }),
        _ => {}
    }
}

pub(crate) const ICT: [[f32; 3]; 3] = [
    [0.299, 0.587, 0.114],
    [-0.16875, -0.33126, 0.5],
    [0.5, -0.41869, -0.08131],
];

fn colour(p: &[Plane], out: &mut [(Rect, Samples)]) {
    let w = (p[0].rect.width() as usize).max(1);
    let [(_, a), (_, b), (_, c)] = out else {
        return;
    };
    if let (Samples::Long(y0), Samples::Long(y1), Samples::Long(y2)) = (&mut *a, &mut *b, &mut *c) {
        let rows = y0
            .par_chunks_mut(w)
            .zip(y1.par_chunks_mut(w))
            .zip(y2.par_chunks_mut(w));
        rows.enumerate().for_each(|(y, ((o0, o1), o2))| {
            let src = |k: usize| p[k].row(y).iter().map(move |&s| p[k].deep(s));
            let out = o0.iter_mut().zip(o1.iter_mut()).zip(o2.iter_mut());
            for (((o0, o1), o2), ((r, g), b)) in out.zip(src(0).zip(src(1)).zip(src(2))) {
                *o0 = (r + 2 * g + b) >> 2;
                *o1 = b - g;
                *o2 = r - g;
            }
        });
        return;
    }
    let src = |y: usize| {
        let row = |k: usize| p[k].row(y).iter().map(move |&v| v.wrapping_sub(p[k].shift));
        row(0).zip(row(1)).zip(row(2))
    };
    match (a, b, c) {
        (Samples::Int(y0), Samples::Int(y1), Samples::Int(y2)) => y0
            .par_chunks_mut(w)
            .zip(y1.par_chunks_mut(w))
            .zip(y2.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, ((o0, o1), o2))| {
                simd(
                    #[inline(always)]
                    || {
                        let out = o0.iter_mut().zip(o1.iter_mut()).zip(o2.iter_mut());
                        for (((o0, o1), o2), ((r, g), b)) in out.zip(src(y)) {
                            *o0 = (r + 2 * g + b) >> 2;
                            *o1 = b - g;
                            *o2 = r - g;
                        }
                    },
                )
            }),
        (Samples::Float(y0), Samples::Float(y1), Samples::Float(y2)) => y0
            .par_chunks_mut(w)
            .zip(y1.par_chunks_mut(w))
            .zip(y2.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, ((o0, o1), o2))| {
                simd(
                    #[inline(always)]
                    || {
                        let out = o0.iter_mut().zip(o1.iter_mut()).zip(o2.iter_mut());
                        for (((o0, o1), o2), ((r, g), b)) in out.zip(src(y)) {
                            let (r, g, b) = (r as f32, g as f32, b as f32);
                            let [k0, k1, k2] = ICT;
                            *o0 = k0[0] * r + k0[1] * g + k0[2] * b;
                            *o1 = k1[0] * r + k1[1] * g + k1[2] * b;
                            *o2 = k2[0] * r + k2[1] * g + k2[2] * b;
                        }
                    },
                )
            }),
        _ => {}
    }
}

/// Rows read for one step of a streamed encode: per component, or interleaved as stored.
type Held = (Vec<Vec<i32>>, Vec<u8>);
type TileBands = (Rect, Vec<(Rect, Vec<Resolution>, Vec<BandData>)>);
/// Raster input read in order, shared by the transform tasks.
type Rows<'a> = Mutex<Feed<'a>>;

/// A row source and whether a pass has read from it yet.
struct Feed<'a> {
    src: &'a mut (dyn RowSource + Send),
    read: bool,
}
/// Largest magnitude per tile, component and band.
type Maxima = Vec<Vec<Vec<f64>>>;
type TileGeo = (Rect, Vec<(Rect, Vec<Resolution>)>);
type Quants = (
    Vec<QuantInfo>,
    Vec<Vec<usize>>,
    Vec<Quant>,
    Vec<Option<TileCod>>,
);

/// Coding parameters shared by the code-blocks of one band.
struct Spec {
    delta: f64,
    weight: f64,
    region: f64,
    masking: Option<Masking>,
    shift: u32,
    style: BlockStyle,
    first: u32,
    stop: Option<f64>,
    trellis: bool,
}

/// A code-block, in codestream layout order.
struct Cell {
    t: u32,
    c: u16,
    index: u16,
    rect: Rect,
}

impl Cell {
    fn t(&self) -> usize {
        self.t as usize
    }

    fn c(&self) -> usize {
        self.c as usize
    }

    fn index(&self) -> usize {
        self.index as usize
    }
}

impl Cell {
    fn job<'a>(&self, band: &'a BandData, specs: &[Vec<Vec<Spec>>]) -> Job<'a> {
        let s = &specs[self.t()][self.c()][self.index()];
        Job {
            band,
            rect: self.rect,
            delta: s.delta,
            weight: s.weight
                * region_weight(band, self.rect, s.region)
                * s.masking
                    .map_or(1.0, |m| masking_weight(band, self.rect, s.delta, m)),
            shift: s.shift,
            style: s.style,
            first: s.first,
            stop: s.stop,
            limit: u32::MAX,
            whole: false,
            trellis: s.trellis,
            mark: None,
        }
    }
}

enum Chain {
    Short(stream::Chain<i16>),
    Int(stream::Chain<i32>),
    Float(stream::Chain<f32>),
}

#[derive(Default)]
struct Pools {
    short: stream::Pool<i16>,
    int: stream::Pool<i32>,
    float: stream::Pool<f32>,
    /// Short band rows go back to the 16-bit chains' pool.
    narrow: bool,
}

impl Pools {
    fn put(&self, samples: Samples) {
        match samples {
            Samples::Empty => {}
            Samples::Int(v) => self.int.rows.lock().expect("unpoisoned").push(v),
            Samples::Long(_) => {}
            Samples::Float(v) => self.float.rows.lock().expect("unpoisoned").push(v),
            Samples::Quant(v) => self.float.short.lock().expect("unpoisoned").push(v),
            Samples::Short(v) if self.narrow => {
                self.short.short.lock().expect("unpoisoned").push(v)
            }
            Samples::Short(v) => self.int.short.lock().expect("unpoisoned").push(v),
        }
    }
}

impl Chain {
    fn fill(
        &mut self,
        p: &[Plane],
        (c, mct): (usize, bool),
        (y0, n): (usize, usize),
        pools: &Pools,
        out: &mut Vec<BandData>,
    ) {
        let w = || p[c].rect.width() as usize;
        match self {
            Chain::Short(ch) => ch.fill(
                n,
                w(),
                |o, i| short_row(p, c, mct, y0 + i, o),
                (&pools.short, &pools.int),
                out,
            ),
            Chain::Int(ch) => ch.fill(
                n,
                w(),
                |o, i| int_row(p, c, mct, y0 + i, o),
                (&pools.int, &pools.int),
                out,
            ),
            Chain::Float(ch) => ch.fill(
                n,
                w(),
                |o, i| float_row(p, c, mct, y0 + i, o),
                (&pools.float, &pools.int),
                out,
            ),
        }
    }
}

/// Row `y` of component `c` of a tile, level shifted and reversibly colour transformed.
#[inline(always)]
fn int_row(p: &[Plane], c: usize, mct: bool, y: usize, o: &mut [i32]) {
    if p[c].ready {
        o.copy_from_slice(p[c].row(y));
        return;
    }
    if mct && c < 3 {
        let (sr, sg, sb) = (p[0].shift, p[1].shift, p[2].shift);
        let (r, g, b) = (p[0].row(y), p[1].row(y), p[2].row(y));
        let n = o.len().min(r.len()).min(g.len()).min(b.len());
        let (o, r, g, b) = (&mut o[..n], &r[..n], &g[..n], &b[..n]);
        for i in 0..n {
            let (r, g, b) = (r[i] - sr, g[i] - sg, b[i] - sb);
            o[i] = match c {
                0 => (r + 2 * g + b) >> 2,
                1 => b - g,
                _ => r - g,
            };
        }
        return;
    }
    let shift = p[c].shift;
    let v = p[c].row(y);
    let n = o.len().min(v.len());
    let (o, v) = (&mut o[..n], &v[..n]);
    for i in 0..n {
        o[i] = v[i] - shift;
    }
}

/// [`int_row`] narrowed to the 16 bits the first levels lift on.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn narrow_avx512(src: &[i32], dst: &mut [i16], shift: i32) {
    use std::arch::x86_64::*;
    let sv = _mm512_set1_epi32(shift);
    let (chunks, tail) = src.as_chunks::<16>();
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 16 i32s and `dst[at..at + 16]` is in bounds.
        unsafe {
            let mut v = _mm512_loadu_si512(c.as_ptr().cast());
            if shift != 0 {
                v = _mm512_sub_epi32(v, sv);
            }
            _mm256_storeu_si256(dst.as_mut_ptr().add(at).cast(), _mm512_cvtepi32_epi16(v));
        }
        at += 16;
    }
    for (o, &v) in dst[at..].iter_mut().zip(tail) {
        *o = (v - shift) as i16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn narrow_avx2(src: &[i32], dst: &mut [i16], shift: i32) {
    use std::arch::x86_64::*;
    let sv = _mm256_set1_epi32(shift);
    let (chunks, tail) = src.as_chunks::<16>();
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 16 i32s and `dst[at..at + 16]` is in bounds.
        unsafe {
            let mut v0 = _mm256_loadu_si256(c.as_ptr().cast());
            let mut v1 = _mm256_loadu_si256(c[8..].as_ptr().cast());
            if shift != 0 {
                v0 = _mm256_sub_epi32(v0, sv);
                v1 = _mm256_sub_epi32(v1, sv);
            }
            v0 = _mm256_srai_epi32(_mm256_slli_epi32(v0, 16), 16);
            v1 = _mm256_srai_epi32(_mm256_slli_epi32(v1, 16), 16);
            let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(v0, v1));
            _mm256_storeu_si256(dst.as_mut_ptr().add(at).cast(), p);
        }
        at += 16;
    }
    for (o, &v) in dst[at..].iter_mut().zip(tail) {
        *o = (v - shift) as i16;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn narrow_neon(src: &[i32], dst: &mut [i16], shift: i32) {
    use std::arch::aarch64::*;
    let sv = vdupq_n_s32(shift);
    let (chunks, tail) = src.as_chunks::<8>();
    let mut at = 0;
    for c in chunks {
        // SAFETY: `c` holds 8 i32s and `dst[at..at + 8]` is in bounds.
        unsafe {
            let mut v0 = vld1q_s32(c.as_ptr());
            let mut v1 = vld1q_s32(c[4..].as_ptr());
            if shift != 0 {
                v0 = vsubq_s32(v0, sv);
                v1 = vsubq_s32(v1, sv);
            }
            vst1q_s16(
                dst.as_mut_ptr().add(at),
                vcombine_s16(vmovn_s32(v0), vmovn_s32(v1)),
            );
        }
        at += 8;
    }
    for (o, &v) in dst[at..].iter_mut().zip(tail) {
        *o = (v - shift) as i16;
    }
}

#[inline(always)]
fn narrow_shift(v: &[i32], o: &mut [i16], shift: i32) {
    #[cfg(target_arch = "x86_64")]
    match crate::decode::simd::isa() {
        crate::decode::simd::Isa::Avx512 => {
            // SAFETY: AVX-512F was detected by `simd::isa()`.
            return unsafe { narrow_avx512(v, o, shift) };
        }
        crate::decode::simd::Isa::Avx2 => {
            // SAFETY: AVX2 was detected by `simd::isa()`.
            return unsafe { narrow_avx2(v, o, shift) };
        }
        crate::decode::simd::Isa::Base => {}
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of every aarch64 target.
    return unsafe { narrow_neon(v, o, shift) };
    #[allow(unreachable_code)]
    for i in 0..o.len() {
        o[i] = (v[i] - shift) as i16;
    }
}

#[inline(always)]
fn short_row(p: &[Plane], c: usize, mct: bool, y: usize, o: &mut [i16]) {
    if p[c].ready {
        let v = p[c].row(y);
        let n = o.len().min(v.len());
        narrow_shift(&v[..n], &mut o[..n], 0);
        return;
    }
    if mct && c < 3 {
        let (sr, sg, sb) = (p[0].shift, p[1].shift, p[2].shift);
        let (r, g, b) = (p[0].row(y), p[1].row(y), p[2].row(y));
        let n = o.len().min(r.len()).min(g.len()).min(b.len());
        let (o, r, g, b) = (&mut o[..n], &r[..n], &g[..n], &b[..n]);
        for i in 0..n {
            let (r, g, b) = (r[i] - sr, g[i] - sg, b[i] - sb);
            o[i] = match c {
                0 => (r + 2 * g + b) >> 2,
                1 => b - g,
                _ => r - g,
            } as i16;
        }
        return;
    }
    let shift = p[c].shift;
    let v = p[c].row(y);
    let n = o.len().min(v.len());
    narrow_shift(&v[..n], &mut o[..n], shift);
}

/// Row `y` of component `c` of a tile, level shifted and irreversibly colour transformed.
#[inline(always)]
fn float_row(p: &[Plane], c: usize, mct: bool, y: usize, o: &mut [f32]) {
    if p[c].ready {
        let v = p[c].row(y);
        let n = o.len().min(v.len());
        // SAFETY: `i32` and `f32` share size and alignment, and the slices do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr().cast::<f32>(), o.as_mut_ptr(), n);
        }
        return;
    }
    // Indexed over slices cut to one length, so that the loops go in vectors.
    if mct && c < 3 {
        let (sr, sg, sb) = (p[0].shift, p[1].shift, p[2].shift);
        let k = ICT[c];
        let (r, g, b) = (p[0].row(y), p[1].row(y), p[2].row(y));
        let n = o.len().min(r.len()).min(g.len()).min(b.len());
        let (o, r, g, b) = (&mut o[..n], &r[..n], &g[..n], &b[..n]);
        for i in 0..n {
            let (r, g, b) = (
                r[i].wrapping_sub(sr),
                g[i].wrapping_sub(sg),
                b[i].wrapping_sub(sb),
            );
            o[i] = k[0] * r as f32 + k[1] * g as f32 + k[2] * b as f32;
        }
        return;
    }
    // Unsigned 32-bit samples are held in the bits of an `i32`: shifted, they wrap into range.
    let shift = p[c].shift;
    let v = p[c].row(y);
    let n = o.len().min(v.len());
    let (o, v) = (&mut o[..n], &v[..n]);
    for i in 0..n {
        o[i] = v[i].wrapping_sub(shift) as f32;
    }
}

/// Image rows read and transformed per step of a streamed encode.
const STRIPE: usize = 8;
/// Code-blocks per thread waiting or being coded while the transform runs ahead.
const AHEAD: usize = 8;

/// Cells of one band by code-block row.
struct Grid {
    cbh: u32,
    j0: u32,
    slots: Vec<Vec<usize>>,
}

/// What the streaming coder reads a picture through: its samples or rows, the coding of every
/// tile-component, and the code-block cells in coding order.
#[derive(Clone, Copy)]
struct Streamed<'a, 'r> {
    image: &'a Image,
    rows: Option<&'a Rows<'r>>,
    siz: &'a Siz,
    effs: &'a [Vec<Eff>],
    mct: bool,
    geo: &'a [TileGeo],
    specs: &'a [Vec<Vec<Spec>>],
    cells: &'a [Cell],
}

/// Disjoint block result slots written once by the job owning each index and read after join.
struct Slots<R>(Vec<std::cell::UnsafeCell<Option<R>>>);

// SAFETY: `R` is `Send`, each index `k` is written at most once by the unique task assigned `k`,
// and `into_inner` runs only after all scoped worker tasks finish.
unsafe impl<R: Send> Sync for Slots<R> {}

impl<R> Slots<R> {
    fn new(len: usize) -> Self {
        Self((0..len).map(|_| std::cell::UnsafeCell::new(None)).collect())
    }

    /// Writes `value` into slot `k`.
    ///
    /// # Safety
    /// Caller must ensure `k < self.0.len()` and no other thread reads or writes slot `k`.
    unsafe fn set(&self, k: usize, value: R) {
        // SAFETY: caller guarantees exclusive access to slot `k`.
        unsafe { *self.0[k].get() = Some(value) };
    }

    fn into_inner(self) -> Vec<Option<R>> {
        self.0.into_iter().map(|c| c.into_inner()).collect()
    }
}

/// Codes every cell as soon as its code-block row leaves the transform, reading the image a
/// few rows at a time from `rows` or the image; returns the blocks in cell order and the band
/// maxima.
#[allow(clippy::too_many_arguments)]
fn stream_code<R: Send>(
    input: &Streamed,
    kept: &Kept,
    f: impl Fn(&[usize], Vec<Job>) -> Vec<R> + Sync,
) -> Result<(Vec<R>, Maxima)> {
    let Streamed {
        image,
        rows,
        siz,
        effs,
        mct,
        geo,
        specs,
        cells,
    } = *input;
    let mut grids: Vec<Vec<Vec<Grid>>> = geo
        .iter()
        .map(|(_, comps)| {
            comps
                .iter()
                .map(|(_, res)| {
                    let mut bands: Vec<&geom::Band> = res.iter().flat_map(|r| &r.bands).collect();
                    bands.sort_by_key(|b| b.index);
                    bands
                        .iter()
                        .map(|b| {
                            let j0 = b.rect.y0 >> b.cb_h;
                            let rows = (geom::ceil_shift(b.rect.y1, b.cb_h) - j0) as usize;
                            Grid {
                                cbh: b.cb_h,
                                j0,
                                slots: vec![Vec::new(); rows],
                            }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut order: Vec<usize> = (0..cells.len()).collect();
    order.sort_by_key(|&k| {
        let c = &cells[k];
        (c.t, c.c, c.index, c.rect.y0, c.rect.x0)
    });
    for k in order {
        let c = &cells[k];
        let g = &mut grids[c.t()][c.c()][c.index()];
        let j = ((c.rect.y0 >> g.cbh) - g.j0) as usize;
        g.slots[j].push(k);
    }
    let mut maxima = Vec::with_capacity(geo.len());
    let blocks = Slots::new(cells.len());
    let mut stored = kept.tiles.take();
    let replaying = !stored.is_empty();
    let pace = kept.pace;
    let gate = kept.gate;
    if let Some(feed) = rows.filter(|_| !replaying) {
        let mut feed = feed.lock().expect("unpoisoned");
        if feed.read {
            feed.src.rewind()?;
        }
        feed.read = true;
    }
    let threads = rayon::current_num_threads();
    let held = || -> Held { (vec![Vec::new(); image.components.len()], Vec::new()) };
    let (mut bufs, mut spare) = (held(), held());
    let raw = rows
        .and_then(|f| f.lock().expect("unpoisoned").src.interleaved())
        .filter(|_| {
            let c0 = &image.components[0];
            [1, 3].contains(&image.components.len())
                && image
                    .components
                    .iter()
                    .all(|c| (c.width, c.height) == (c0.width, c0.height))
                && siz.components.iter().all(|c| (c.dx, c.dy) == (1, 1))
        });
    let mut stripes_before = 0;
    for (t, (rect, comps)) in geo.iter().enumerate() {
        let replay = stored.get_mut(t).map(std::mem::take);
        let keep = kept.on;
        let mut record = Vec::new();
        let mut chains: Vec<Chain> = comps
            .iter()
            .enumerate()
            .map(|(c, (_, res))| {
                let s = &specs[t][c];
                let plain = s.iter().all(|s| s.masking.is_none() && s.shift == 0);
                let k = &image.components[c];
                let bound = 1u64 << (u32::from(k.precision) - 1 + u32::from(mct && c < 3));
                let short = dwt::short_levels(bound, res.len().saturating_sub(1));
                if effs[t][c].reversible && short > 0 {
                    return Chain::Short(stream::Chain::split(
                        res,
                        Samples::Short,
                        Samples::Int,
                        short,
                    ));
                }
                if effs[t][c].reversible {
                    return Chain::Int(stream::Chain::new(res, Samples::Int));
                }
                let quantised = plain && s.iter().all(|s| !s.trellis);
                {
                    let mut ch = stream::Chain::new(res, Samples::Float);
                    if quantised {
                        // A band is kept quantised when no sample in range can take its
                        // magnitude past eleven bits: half the memory of floats, and what
                        // the block coder reads of them (fractions to four bits) is the same.
                        let top = 2f64.powi(i32::from(k.precision) - 1);
                        ch.quantise(|band| {
                            let o = band.orientation;
                            let (xh, yh) = (
                                matches!(o, Orientation::Hl | Orientation::Hh),
                                matches!(o, Orientation::Lh | Orientation::Hh),
                            );
                            let l = band.level;
                            let gain =
                                dwt::axis_bound(l, xh, false) * dwt::axis_bound(l, yh, false);
                            let inv = 1.0 / s[band.index].delta;
                            ((gain * top + (2 << l) as f64) * inv < 2047.0).then_some(inv)
                        });
                    }
                    Chain::Float(ch)
                }
            })
            .collect();
        let peaks: Vec<Vec<AtomicU64>> = grids[t]
            .iter()
            .map(|g| g.iter().map(|_| AtomicU64::new(0)).collect())
            .collect();
        // With threads, a block row of every band may wait beyond the coders' own share, so
        // that the transform lifts the next block rows while the last ones are coded.
        // One thread codes each strip's blocks before it lifts the next, as the strips are then
        // let go one by one; with more, blocks wait for the coders.
        let limit = match threads {
            1 => 1,
            _ => AHEAD * threads,
        } + match threads == 1 || kept.lean {
            true => 0,
            false => grids[t]
                .iter()
                .flatten()
                .map(|g| g.slots.iter().map(Vec::len).max().unwrap_or(0))
                .sum::<usize>()
                .min(AHEAD * threads),
        };
        let heights: Vec<usize> = comps.iter().map(|(r, _)| r.height() as usize).collect();
        let count = heights.iter().max().map_or(0, |h| h.div_ceil(STRIPE));
        let pools = Pools {
            narrow: chains.iter().any(|c| matches!(c, Chain::Short(_))),
            ..Pools::default()
        };
        let busy = AtomicUsize::new(0);
        let broken = AtomicBool::new(false);
        let mut failed = None;
        let span = |i: usize| -> Vec<(usize, usize)> {
            heights
                .iter()
                .map(|&h| (i * h / count, (i + 1) * h / count))
                .collect()
        };
        let shift: [i32; 3] = std::array::from_fn(|c| {
            image.components.get(c).map_or(0, |k| match k.signed {
                true => 0,
                false => 1 << (k.precision - 1),
            })
        });
        let float = std::array::from_fn(|c| effs[t].get(c).is_some_and(|e| !e.reversible));
        let colour = match (mct, float[0]) {
            (true, false) => Colour::Rct,
            (true, true) => Colour::Ict,
            (false, _) => Colour::Plain(float),
        };
        let read = |i: usize, (bufs, bytes): &mut Held| -> Result<()> {
            let Some(feed) = rows else {
                return Ok(());
            };
            let mut feed = feed.lock().expect("unpoisoned");
            if let Some(b) = raw {
                let (a, z) = span(i)[0];
                feed.src.read_interleaved((z - a) as u32, bytes)?;
                drop(feed);
                colour::split(bytes, (comps.len(), b), shift, colour, bufs);
                return Ok(());
            }
            for (c, &(a, z)) in span(i).iter().enumerate() {
                bufs[c].clear();
                bufs[c].reserve_exact((z - a) * image.components[c].width as usize);
                feed.src.read(c, (z - a) as u32, &mut bufs[c])?;
            }
            Ok(())
        };
        // Pictures in memory take lanes too: lifting every component of a stripe together waits
        // for the slowest at each stripe of eight rows.
        let ahead = replay.is_none() && threads > 1 && count > 1 && comps.len() > 1;
        std::thread::scope(|ts| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Held>>(1);
            let (back, spent) = std::sync::mpsc::channel::<Held>();
            if ahead {
                let _ = back.send(std::mem::take(&mut bufs));
                let _ = back.send(std::mem::take(&mut spare));
                for _ in 2..LANE_BUFFERS {
                    let _ = back.send(held());
                }
                let read = &read;
                ts.spawn(move || {
                    for i in 0..count {
                        let Ok(mut b) = spent.recv() else {
                            return;
                        };
                        let r = read(i, &mut b);
                        let stop = r.is_err();
                        if tx.send(r.map(|()| b)).is_err() || stop {
                            return;
                        }
                    }
                });
            }
            let rx = Mutex::new(rx);
            let disp = Dispatch {
                blocks: &blocks,
                f: &f,
                pools: &pools,
                busy: &busy,
                broken: &broken,
                grids: &grids[t],
                peaks: &peaks,
                cells,
                specs,
                lanes: std::sync::OnceLock::new(),
                image,
                gate,
                first: stripes_before,
            };
            if ahead {
                // Each component lifts its stripes in order on its own lane, so components never
                // wait for each other at a stripe and no thread blocks on another's work.
                let lanes: Vec<Lane> = std::mem::take(&mut chains)
                    .into_iter()
                    .map(|ch| Lane {
                        chain: Mutex::new(ch),
                        queue: Mutex::default(),
                        claim: AtomicBool::new(false),
                    })
                    .collect();
                let recorded: Mutex<Vec<Strips>> =
                    Mutex::new(vec![Vec::new(); if keep { count } else { 0 }]);
                let run = LaneRun {
                    lanes: &lanes,
                    recorded: &recorded,
                    back: &back,
                    disp: &disp,
                    pace,
                    span: &span,
                    pools: &pools,
                    comps,
                    mct,
                    keep,
                    image,
                    siz,
                    rect: *rect,
                    ready: raw.is_some(),
                    fed: rows.is_some(),
                };
                let run = &run;
                let _ = disp.lanes.set(run);
                rayon::scope_fifo(|scope| {
                    for i in 0..count {
                        while busy.load(Relaxed) >= limit && !broken.load(Relaxed) {
                            if rayon::yield_now() != Some(rayon::Yield::Executed) {
                                std::thread::sleep(std::time::Duration::from_micros(20));
                            }
                        }
                        if broken.load(Relaxed) {
                            return;
                        }
                        if let Some(g) = gate {
                            g.prepare(stripes_before + i, || {
                                (0..run.lanes.len()).any(|c| run.drain(scope, c))
                            });
                        }
                        // The next stripe waits on the lanes, whose tasks may wait behind blocks
                        // being coded: this thread lifts what the lanes have queued meanwhile.
                        let next = loop {
                            use std::sync::mpsc::RecvTimeoutError;
                            let wait = match (0..run.lanes.len()).any(|c| run.drain(scope, c)) {
                                true => std::time::Duration::ZERO,
                                false => std::time::Duration::from_micros(50),
                            };
                            match rx.lock().expect("unpoisoned").recv_timeout(wait) {
                                Err(RecvTimeoutError::Timeout) => {}
                                r => break r.map_err(|_| ()),
                            }
                        };
                        let cur = match next {
                            Ok(Ok(b)) => Arc::new(b),
                            Ok(Err(e)) => {
                                failed = Some(e);
                                return;
                            }
                            Err(()) => return,
                        };
                        for (c, lane) in run.lanes.iter().enumerate() {
                            lane.queue
                                .lock()
                                .expect("unpoisoned")
                                .push_back((i, cur.clone()));
                            if !lane.claim.load(Relaxed) {
                                scope.spawn_fifo(move |s| {
                                    run.drain(s, c);
                                });
                            }
                        }
                        // Every lane may have finished the stripe already; the buffer must go
                        // back to the reader or it runs dry and both sides wait for ever.
                        if let Some(h) = Arc::into_inner(cur) {
                            let _ = back.send(h);
                        }
                    }
                });
                if keep {
                    record = recorded.lock().expect("unpoisoned").drain(..).collect();
                    for r in &mut record {
                        r.sort_by_key(|(c, b)| (*c, b.index, b.rect.y0));
                    }
                }
            } else {
                rayon::scope_fifo(|scope| {
                    // With more than one thread, blocks go to the pool's shared queue from a
                    // thread outside it: workers that come free take the transform's own work,
                    // which the next stripe waits on, before them. Spawned from this thread they
                    // would queue ahead of it; a lone thread runs them itself, as the other could
                    // keep it waiting on a busy machine.
                    std::thread::scope(|ts| {
                        let (queue, queued) = std::sync::mpsc::channel::<Spawn>();
                        // A lone thread sends nothing here, and where there are no threads to
                        // start (WebAssembly) starting one fails.
                        if threads > 1 {
                            ts.spawn(move || {
                                for job in queued {
                                    scope.spawn_fifo(job);
                                }
                            });
                        }
                        struct CloseChans<A, B>(Option<A>, Option<B>);
                        impl<A, B> Drop for CloseChans<A, B> {
                            fn drop(&mut self) {
                                self.0.take();
                                self.1.take();
                            }
                        }
                        let prefetch = replay.is_none() && threads > 1 && count > 1;
                        let (r_tx, r_rx) = std::sync::mpsc::sync_channel::<Result<Held>>(1);
                        let (r_back, r_spent) = std::sync::mpsc::channel::<Held>();
                        if prefetch {
                            let _ = r_back.send(std::mem::take(&mut bufs));
                            let _ = r_back.send(held());
                            let read = &read;
                            ts.spawn(move || {
                                for i in 0..count {
                                    let Ok(mut b) = r_spent.recv() else {
                                        return;
                                    };
                                    let r = read(i, &mut b);
                                    let stop = r.is_err();
                                    if r_tx.send(r.map(|()| b)).is_err() || stop {
                                        return;
                                    }
                                }
                            });
                        }
                        let _close = CloseChans(Some(r_back), Some(r_rx));
                        for i in 0..count {
                            if let Some(g) = gate {
                                g.prepare(stripes_before + i, || false);
                            }
                            let strips: Vec<(usize, Arc<BandData>)> = if let Some(r) = &replay {
                                r[i].clone()
                            } else {
                                let spans = span(i);
                                let cur = if prefetch {
                                    match _close.1.as_ref().expect("open").recv().unwrap_or_else(
                                        |_| Err(Error::invalid("stream", "reader stopped")),
                                    ) {
                                        Ok(b) => b,
                                        Err(e) => {
                                            failed = Some(e);
                                            return;
                                        }
                                    }
                                } else {
                                    let mut b = std::mem::take(&mut bufs);
                                    if let Err(e) = read(i, &mut b) {
                                        failed = Some(e);
                                        return;
                                    }
                                    b
                                };
                                let held = &cur;
                                let read = comps.len();
                                let planes: Vec<Plane> = (0..read)
                                    .map(|c| {
                                        let p = Plane::new(image, siz, *rect, c, false);
                                        if rows.is_none() {
                                            return p;
                                        }
                                        let ox = siz.x0.div_ceil(siz.components[c].dx as u32);
                                        let x = (p.rect.x0 - ox) as usize;
                                        Plane {
                                            data: &held.0[c][x..],
                                            first: spans[c].0,
                                            ready: raw.is_some(),
                                            ..p
                                        }
                                    })
                                    .collect();
                                let strips: Vec<(usize, BandData)> = chains
                                    .par_iter_mut()
                                    .enumerate()
                                    .flat_map_iter(|(c, ch)| {
                                        let (a, z) = spans[c];
                                        let mut out = Vec::new();
                                        if z > a && comps[c].0.width() > 0 {
                                            ch.fill(
                                                &planes,
                                                (c, mct),
                                                (a, z - a),
                                                &pools,
                                                &mut out,
                                            );
                                        }
                                        out.into_iter().map(move |b| (c, b))
                                    })
                                    .collect();
                                drop(planes);
                                if prefetch {
                                    if let Some(ch) = _close.0.as_ref() {
                                        let _ = ch.send(cur);
                                    }
                                } else {
                                    bufs = cur;
                                }
                                strips.into_iter().map(|(c, b)| (c, Arc::new(b))).collect()
                            };
                            if keep && replay.is_none() {
                                record.push(strips.clone());
                            }
                            let whole = pace.is_some_and(|p| {
                                p.stripe(&strips, |c, b| disp.weigh(p, (c, 0), b))
                            });
                            for (c, b) in strips {
                                // With nothing to run, a short pause: on a machine busy
                                // with other work, looking again at once takes a core from
                                // the coders this waits for.
                                while busy.load(Relaxed) >= limit && !broken.load(Relaxed) {
                                    if rayon::yield_now() != Some(rayon::Yield::Executed) {
                                        std::thread::sleep(std::time::Duration::from_micros(20));
                                    }
                                }
                                if broken.load(Relaxed) {
                                    return;
                                }
                                disp.send(scope, c, b, whole, i, (threads > 1).then_some(&queue));
                            }
                            if let Some(g) = disp.gate {
                                g.sent(disp.first + i, 1);
                            }
                        }
                    });
                });
            }
            drop(back);
            drop(rx);
        });
        if ahead {
            (bufs, spare) = (held(), held());
        }
        if kept.on && !replaying {
            kept.tiles.borrow_mut().push(record);
        }
        if let Some(e) = failed {
            return Err(e);
        }
        stripes_before += count;
        maxima.push(
            peaks
                .into_iter()
                .map(|p| {
                    p.into_iter()
                        .map(|m| f64::from_bits(m.into_inner()))
                        .collect()
                })
                .collect(),
        );
    }
    let blocks = blocks.into_inner();
    let blocks = blocks.into_iter().map(|b| b.expect("coded")).collect();
    Ok((blocks, maxima))
}

/// Band strips of one stripe of a tile, by component.
type Strips = Vec<(usize, Arc<BandData>)>;

/// Band strips of a streamed pass, kept per tile and stripe when `on` so that the next pass
/// codes them again without reading or transforming the image.
#[derive(Default)]
struct Kept<'a> {
    on: bool,
    /// Holds blocks in flight to the coders' own share, for saves that let memory go before
    /// speed: the transform does not run a block row ahead.
    lean: bool,
    /// Paces the pass: blocks are handed on marked whole while the pace holds.
    pace: Option<&'a Pace>,
    /// The running slope of a byte target, which blocks are marked with.
    gate: Option<&'a Gate>,
    tiles: std::cell::RefCell<Vec<Vec<Strips>>>,
}

/// Blocks of a strip in this many that are coded to pace a first pass.
const PACED: usize = 16;
/// Bytes a sample that blocks coded whole may run over their target: past it, coding what a
/// second pass would leave out costs more than that pass does.
const SLACK: f64 = 1.0 / 64.0;
/// A strip whose census runs to this many times the pace is not coded ahead.
const DENSE: f64 = 2.0;

/// Holds a first pass to its byte target while it codes blocks whole. One block in `PACED` of
/// every strip is coded as the strip leaves the transform, and stands for the strip: the bytes
/// of the strips so far are held against the target's share of their area. A strip too dense
/// for the pace by its census alone is not coded ahead; its census stands for it, scaled by
/// what the coded blocks came to against theirs. Stripes are judged in order with every
/// component's strips of a stripe together, so the stripe at which the pace is lost does not
/// depend on threads. Once lost it stays lost.
struct Pace {
    /// Bytes a sample the blocks may come to.
    rate: f64,
    run: Mutex<Paced>,
    lost: AtomicBool,
    /// The blocks coded for the pace, by cell, with the stripe they were coded for, until the
    /// pass asks for them.
    coded: Mutex<std::collections::HashMap<usize, (usize, Block)>>,
}

#[derive(Default)]
struct Paced {
    sum: Weight,
    /// Stripes some lanes have yet to reach: each lane's component and weight, and the strips.
    waiting: std::collections::BTreeMap<usize, (Vec<(usize, Weight)>, Strips)>,
    /// The stripe the pace was lost at.
    lost_at: usize,
}

/// What strips add to a paced pass.
#[derive(Default, Clone, Copy)]
struct Weight {
    area: f64,
    /// Bytes of the strips coded ahead, at the rate of their coded blocks.
    coded: f64,
    /// Census bytes of the strips too dense to code ahead.
    counted: f64,
    /// Bytes and census bytes of the blocks coded ahead.
    fit: (f64, f64),
}

impl std::ops::AddAssign for Weight {
    fn add_assign(&mut self, w: Weight) {
        self.area += w.area;
        self.coded += w.coded;
        self.counted += w.counted;
        self.fit.0 += w.fit.0;
        self.fit.1 += w.fit.1;
    }
}

impl Weight {
    fn bytes(&self) -> f64 {
        let scale = match self.fit.1 > 0.0 {
            true => self.fit.0 / self.fit.1,
            false => 1.0,
        };
        self.coded + self.counted * scale
    }
}

impl Pace {
    fn new(target: f64, area: f64) -> Pace {
        Pace {
            rate: target / area + SLACK,
            run: Mutex::default(),
            lost: AtomicBool::new(false),
            coded: Mutex::default(),
        }
    }

    /// The block of cell `k`, when it was coded for the pace.
    fn take(&self, k: usize) -> Option<Block> {
        lock(&self.coded).remove(&k).map(|(_, b)| b)
    }

    /// Drops the blocks coded for stripes past the one the pace was lost at: lanes reach those
    /// before or after the loss as the threads run, and the blocks coded must not depend on it.
    fn forget(&self, run: &Paced) {
        lock(&self.coded).retain(|_, (i, _)| *i <= run.lost_at);
    }

    fn lost(&self) -> bool {
        self.lost.load(Relaxed)
    }

    /// Weight of one component's strips of a stripe.
    fn weight(
        strips: &[(usize, Arc<BandData>)],
        weigh: impl Fn(usize, &BandData) -> Weight + Sync,
    ) -> Weight {
        if strips.len() > 1 && rayon::current_num_threads() > 1 {
            let weights: Vec<Weight> = strips.par_iter().map(|(c, b)| weigh(*c, b)).collect();
            return weights.into_iter().fold(Weight::default(), |mut sum, w| {
                sum += w;
                sum
            });
        }
        strips.iter().fold(Weight::default(), |mut sum, (c, b)| {
            sum += weigh(*c, b);
            sum
        })
    }

    /// Takes in a stripe's weights, a component each and in component order; true while the
    /// pace holds.
    fn judge(&self, run: &mut Paced, weights: impl Iterator<Item = Weight>) -> bool {
        for w in weights {
            run.sum += w;
        }
        let held = run.sum.bytes() <= self.rate * run.sum.area;
        self.lost.store(!held, Relaxed);
        held
    }

    /// Judges the strips of a whole stripe, in component order.
    fn stripe(&self, strips: &Strips, weigh: impl Fn(usize, &BandData) -> Weight + Sync) -> bool {
        if self.lost() {
            return false;
        }
        let lanes = strips.chunk_by(|a, b| a.0 == b.0);
        self.judge(&mut lock(&self.run), lanes.map(|s| Pace::weight(s, &weigh)))
    }

    /// Takes in the strips of lane `c` for stripe `i`. A stripe goes on, judged, when the last
    /// of the `lanes` brings its strips; when the pace is lost everything waiting goes on too.
    fn gather(
        &self,
        (c, i): (usize, usize),
        lanes: usize,
        strips: Strips,
        weigh: impl Fn(usize, &BandData) -> Weight + Sync,
    ) -> (bool, Strips) {
        if self.lost() {
            return (false, strips);
        }
        let weight = Pace::weight(&strips, weigh);
        let mut run = lock(&self.run);
        if self.lost() {
            self.forget(&run);
            return (false, strips);
        }
        let w = run.waiting.entry(i).or_default();
        w.0.push((c, weight));
        w.1.extend(strips);
        if w.0.len() < lanes {
            return (true, Vec::new());
        }
        let (mut weights, mut out) = run.waiting.remove(&i).expect("entered");
        weights.sort_by_key(|w| w.0);
        if self.judge(&mut run, weights.into_iter().map(|w| w.1)) {
            return (true, out);
        }
        run.lost_at = i;
        self.forget(&run);
        let waiting = std::mem::take(&mut run.waiting);
        out.extend(waiting.into_values().flat_map(|w| w.1));
        (false, out)
    }
}

/// Takes a job's blocks off the in-flight count when the job ends, and marks the tile broken
/// when it ends by panicking.
/// LANE_BUFFERS stripes of input may be read ahead of the slowest component lane.
const LANE_BUFFERS: usize = 3;

/// One component's transform, fed stripes in order by whichever thread claims it.
struct Lane {
    chain: Mutex<Chain>,
    queue: Mutex<std::collections::VecDeque<(usize, Arc<Held>)>>,
    /// Held by the thread lifting the lane's stripes, so that they go through in order.
    claim: AtomicBool,
}

/// What a lane's draining task needs: the lanes, where its strips go, and the stripe layout.
struct LaneRun<'a, R, F> {
    lanes: &'a [Lane],
    recorded: &'a Mutex<Vec<Strips>>,
    back: &'a std::sync::mpsc::Sender<Held>,
    disp: &'a Dispatch<'a, R, F>,
    pace: Option<&'a Pace>,
    span: &'a (dyn Fn(usize) -> Vec<(usize, usize)> + Sync),
    pools: &'a Pools,
    comps: &'a [(Rect, Vec<Resolution>)],
    mct: bool,
    keep: bool,
    image: &'a Image,
    siz: &'a Siz,
    rect: Rect,
    ready: bool,
    /// Whether rows come from a reader rather than from the image in memory.
    fed: bool,
}

impl<'a, R: Send, F: Fn(&[usize], Vec<Job>) -> Vec<R> + Sync> LaneRun<'a, R, F> {
    /// Lifts the stripes queued on lane `c` in order until the queue is empty, unless another
    /// thread holds the lane; true when it lifted any.
    fn drain(&'a self, s: &rayon::ScopeFifo<'a>, c: usize) -> bool {
        let lane = &self.lanes[c];
        let mut lifted = false;
        loop {
            if lane.claim.swap(true, SeqCst) {
                return lifted;
            }
            while let Some((i, cur)) = { lane.queue.lock().expect("unpoisoned").pop_front() } {
                lifted = true;
                self.lift(s, c, i, cur);
            }
            lane.claim.store(false, SeqCst);
            // A stripe queued after the last look and before the release finds no task to
            // lift it unless this one looks again.
            if lane.queue.lock().expect("unpoisoned").is_empty() {
                return lifted;
            }
        }
    }

    /// Lifts stripe `i` of lane `c` and hands its strips to the coder.
    fn lift(&'a self, s: &rayon::ScopeFifo<'a>, c: usize, i: usize, cur: Arc<Held>) {
        let spans = (self.span)(i);
        let mut out = Vec::new();
        let (a, z) = spans[c];
        if z > a && self.comps[c].0.width() > 0 {
            let read = self.comps.len();
            let planes: Vec<Plane> = (0..read)
                .map(|k| {
                    let p = Plane::new(self.image, self.siz, self.rect, k, false);
                    if !self.fed {
                        return p;
                    }
                    let ox = self.siz.x0.div_ceil(self.siz.components[k].dx as u32);
                    let x = (p.rect.x0 - ox) as usize;
                    Plane {
                        data: &cur.0[k][x..],
                        first: spans[k].0,
                        ready: self.ready,
                        ..p
                    }
                })
                .collect();
            let mut ch = self.lanes[c].chain.lock().expect("unpoisoned");
            ch.fill(&planes, (c, self.mct), (a, z - a), self.pools, &mut out);
        }
        if let Some(h) = Arc::into_inner(cur) {
            let _ = self.back.send(h);
        }
        let strips: Strips = out.into_iter().map(|b| (c, Arc::new(b))).collect();
        if self.keep {
            self.recorded.lock().expect("unpoisoned")[i].extend(strips.iter().cloned());
        }
        let (whole, strips) = match self.pace {
            Some(p) => {
                let weigh = |c: usize, b: &BandData| self.disp.weigh(p, (c, i), b);
                p.gather((c, i), self.lanes.len(), strips, weigh)
            }
            None => (false, strips),
        };
        for (c, b) in strips {
            self.disp.send(s, c, b, whole, i, None);
        }
        if let Some(g) = self.disp.gate {
            g.sent(self.disp.first + i, self.lanes.len());
        }
    }
}

/// Hands finished band strips of one tile to the block coder.
struct Dispatch<'a, R, F> {
    blocks: &'a Slots<R>,
    f: &'a F,
    pools: &'a Pools,
    busy: &'a AtomicUsize,
    broken: &'a AtomicBool,
    grids: &'a [Vec<Grid>],
    peaks: &'a [Vec<AtomicU64>],
    cells: &'a [Cell],
    specs: &'a [Vec<Vec<Spec>>],
    /// The lanes whose stripes a block job lifts before its blocks, when components lift on
    /// lanes: queued behind block jobs they would leave the coders without blocks.
    lanes: std::sync::OnceLock<&'a LaneRun<'a, R, F>>,
    gate: Option<&'a Gate>,
    /// The picture's stripe number of the tile's first stripe.
    first: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    image: &'a Image,
}

impl<'a, R: Send, F: Fn(&[usize], Vec<Job>) -> Vec<R> + Sync> Dispatch<'a, R, F> {
    /// Spawns the coding of every block of strip `b` of component `c`, four at a time, first
    /// in first out: strips higher up are coded first even on one thread, so that their
    /// blocks are done and their memory let go as the picture goes down. With `via`, the jobs
    /// go to the thread behind it to be spawned.
    fn send(
        &'a self,
        scope: &rayon::ScopeFifo<'a>,
        c: usize,
        b: Arc<BandData>,
        whole: bool,
        i: usize,
        via: Option<&std::sync::mpsc::Sender<Spawn<'a>>>,
    ) {
        let g = &self.grids[c][b.index];
        let j = ((b.rect.y0 >> g.cbh) - g.j0) as usize;
        // A strip may hold some columns of its band only.
        let inside = |k: &usize| {
            let r = self.cells[*k].rect;
            r.x0 >= b.rect.x0 && r.x1 <= b.rect.x1
        };
        let cells: Vec<usize> = g.slots[j].iter().copied().filter(inside).collect();
        let mark = self.gate.map(|gate| {
            let e = self.first + i;
            gate.expect(e, cells.len());
            gate.handed_many(&cells, e);
            let (lambda, scale) = gate.slope(e);
            Mark {
                stripe: e,
                cell: 0,
                lambda,
                scale,
            }
        });
        self.peaks[c][b.index].fetch_max(b.peak.to_bits(), Relaxed);
        if matches!(b.samples, Samples::Empty) && !cfg!(test) {
            let jobs = cells
                .iter()
                .map(|&k| Job {
                    whole,
                    mark: mark.map(|m| Mark { cell: k, ..m }),
                    ..self.cells[k].job(&b, self.specs)
                })
                .collect();
            let row = (self.f)(&cells, jobs);
            for (&k, r) in cells.iter().zip(row) {
                // SAFETY: each cell index `k` is dispatched once in `stream_code`.
                unsafe { self.blocks.set(k, r) };
            }
            return;
        }
        for ks in cells.chunks(4) {
            let ks = ks.to_vec();
            self.busy.fetch_add(ks.len(), Relaxed);
            let b = b.clone();
            let done = Done {
                busy: self.busy,
                broken: self.broken,
                n: ks.len(),
            };
            let job = move |s: &rayon::ScopeFifo<'a>| {
                let _done = done;
                if let Some(run) = self.lanes.get() {
                    for c in 0..run.lanes.len() {
                        run.drain(s, c);
                    }
                }
                #[cfg(test)]
                tests::trip(self.image);
                let jobs = ks
                    .iter()
                    .map(|&k| Job {
                        whole,
                        mark: mark.map(|m| Mark { cell: k, ..m }),
                        ..self.cells[k].job(&b, self.specs)
                    })
                    .collect();
                let row = (self.f)(&ks, jobs);
                for (&k, r) in ks.iter().zip(row) {
                    // SAFETY: each cell index `k` is dispatched once in `stream_code`.
                    unsafe { self.blocks.set(k, r) };
                }
                if let Some(b) = Arc::into_inner(b) {
                    self.pools.put(b.samples);
                }
            };
            match via {
                Some(queue) => {
                    let _ = queue.send(Box::new(job));
                }
                None => scope.spawn_fifo(job),
            }
        }
    }
}

/// A block coding job to spawn in the scope of a stripe loop.
type Spawn<'a> = Box<dyn FnOnce(&rayon::ScopeFifo<'a>) + Send + 'a>;

impl<R, F> Dispatch<'_, R, F> {
    /// Codes one block in `PACED` of strip `b` of component `c` for `pace`, and gives the
    /// bytes the strip comes to at their rate with its area.
    fn weigh(&self, pace: &Pace, (c, i): (usize, usize), b: &BandData) -> Weight {
        let g = &self.grids[c][b.index];
        let j = ((b.rect.y0 >> g.cbh) - g.j0) as usize;
        let size = |k: &usize| {
            let r = self.cells[*k].rect;
            r.width() as f64 * r.height() as f64
        };
        // The blocks taken shift from one block row to the next, so they are no column.
        let first = j * 5 % PACED.min(g.slots[j].len().max(1));
        let ks: Vec<usize> = g.slots[j]
            .iter()
            .skip(first)
            .step_by(PACED)
            .copied()
            .collect();
        let area: f64 = g.slots[j].iter().map(size).sum();
        if matches!(b.samples, Samples::Empty) {
            return Weight {
                area,
                ..Weight::default()
            };
        }
        let jobs: Vec<Job> = ks
            .iter()
            .map(|&k| self.cells[k].job(b, self.specs))
            .collect();
        let seen: f64 = ks.iter().map(size).sum();
        if seen == 0.0 {
            return Weight::default();
        }
        let count = |j: &Job| {
            let passes = census::Scale::PRIOR.points(&with_src(j, census::block));
            passes.last().map_or(0.0, |p| p.0)
        };
        let census: f64 = if jobs.len() >= 4 && rayon::current_num_threads() > 1 {
            let vals: Vec<f64> = jobs.par_iter().map(count).collect();
            vals.into_iter().sum()
        } else {
            jobs.iter().map(count).sum()
        };
        if census > DENSE * pace.rate * seen {
            return Weight {
                area,
                counted: census * area / seen,
                ..Weight::default()
            };
        }
        let blocks = if jobs.len() > 4 && rayon::current_num_threads() > 1 {
            jobs.par_chunks(4).flat_map(code_batch).collect()
        } else {
            code_batch(&jobs)
        };
        let rate = |b: &Block| pass_rate(&b.coded, b.coded.passes.len(), false);
        let bytes = blocks.iter().map(rate).sum::<u32>() as f64;
        lock(&pace.coded).extend(ks.iter().copied().zip(blocks.into_iter().map(|b| (i, b))));
        Weight {
            area,
            coded: bytes * area / seen,
            counted: 0.0,
            fit: (bytes, census),
        }
    }
}

struct Done<'a> {
    busy: &'a AtomicUsize,
    broken: &'a AtomicBool,
    n: usize,
}

impl Drop for Done<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.broken.store(true, Relaxed);
        }
        self.busy.fetch_sub(self.n, Relaxed);
    }
}

struct Source<'a> {
    image: &'a Image,
    floats: &'a [bool],
    kernel: Option<&'a Lifting>,
}

fn tile_bands(
    src: &Source,
    siz: &Siz,
    effs: &[Eff],
    mct: bool,
    roi: Option<&Roi>,
    t: u32,
) -> TileBands {
    let rect = geom::tile_rect(siz, t);
    let planes: Vec<Plane> = (0..src.image.components.len())
        .map(|c| Plane::new(src.image, siz, rect, c, src.floats[c]))
        .collect();
    let mut comps: Vec<(Rect, Samples)> = planes
        .iter()
        .zip(effs)
        .enumerate()
        .map(|(c, (p, e))| {
            let n = p.rect.width() as usize * p.rect.height() as usize;
            let s = if e.reversible && deep(siz, c) {
                Samples::Long(vec![0; n])
            } else if e.reversible {
                Samples::Int(vec![0; n])
            } else {
                Samples::Float(vec![0.0; n])
            };
            (p.rect, s)
        })
        .collect();
    let plain = if mct { 3 } else { 0 };
    if mct {
        colour(&planes[..3], &mut comps[..3]);
    }
    comps[plain..]
        .par_iter_mut()
        .zip(&planes[plain..])
        .for_each(|((_, s), p)| level_shift(p, s));
    let out = comps
        .into_par_iter()
        .enumerate()
        .map(|(c, (tcr, samples))| {
            let resolutions = effs[c].resolutions(tcr);
            let masks = roi
                .filter(|r| r.components.is_empty() || r.components.contains(&c))
                .map(|r| {
                    let cs = &siz.components[c];
                    let (dx, dy) = (cs.dx as u32, cs.dy as u32);
                    let (cx0, cy0) = (siz.x0.div_ceil(dx), siz.y0.div_ceil(dy));
                    let (cw, ch) = (siz.width.div_ceil(dx) - cx0, siz.height.div_ceil(dy) - cy0);
                    let mut m = Vec::with_capacity(tcr.width() as usize * tcr.height() as usize);
                    for y in tcr.y0..tcr.y1 {
                        for x in tcr.x0..tcr.x1 {
                            let (gx, gy) = (x as f64 * dx as f64, y as f64 * dy as f64);
                            let inside = r.shapes.iter().any(|s| s.contains(gx, gy))
                                || r.masks.iter().any(|k| k.contains(x - cx0, y - cy0, cw, ch));
                            m.push(u8::from(inside));
                        }
                    }
                    let mut masks = forward_mask(&resolutions, m, effs[c].reversible);
                    let coarse = effs[c].levels.saturating_sub(r.levels) as u32;
                    for (m, &(_, level, ..)) in masks.iter_mut().zip(&effs[c].bands()) {
                        if level > coarse {
                            m.fill(1);
                        }
                    }
                    masks
                });
            let mut masks = masks.map(|m| m.into_iter());
            let sso = effs[c].sso.and_then(|(x, y)| {
                let lifting = match src.kernel {
                    Some(l) => Some(l.clone()),
                    None => match effs[c].reversible {
                        true => Kernel::Rev53.whole_sample(),
                        false => Kernel::Irr97.whole_sample(),
                    },
                };
                lifting.map(|l| (l, (1u32 << x, 1u32 << y)))
            });
            let bands = forward(&resolutions, samples, src.kernel, sso.as_ref())
                .into_iter()
                .enumerate()
                .map(|(index, (rect, orientation, samples))| BandData {
                    rect,
                    orientation,
                    index,
                    samples,
                    mask: masks.as_mut().and_then(|m| m.next()),
                    peak: 0.0,
                })
                .collect();
            (tcr, resolutions, bands)
        })
        .collect();
    (rect, out)
}

struct Job<'a> {
    band: &'a BandData,
    rect: Rect,
    delta: f64,
    weight: f64,
    shift: u32,
    style: BlockStyle,
    first: u32,
    stop: Option<f64>,
    limit: u32,
    /// Set by a paced first pass: the block is coded in full at once.
    whole: bool,
    /// Quantised by trellis (T.801 Annex D) rather than by scalar steps.
    trellis: bool,
    /// Where the block stands for a running byte target.
    mark: Option<Mark>,
}

/// A block's stripe and cell for a running byte target, and the slope and census scale its
/// stripe is given.
#[derive(Clone, Copy)]
struct Mark {
    stripe: usize,
    cell: usize,
    lambda: f64,
    scale: census::Scale,
}

/// Distortion weight factor of a block from the activity of its coefficients.
fn masking_weight(band: &BandData, rect: Rect, delta: f64, m: Masking) -> f64 {
    if band.orientation == Orientation::Ll {
        return 1.0;
    }
    let bw = band.rect.width() as usize;
    let (ox, oy) = (
        (rect.x0 - band.rect.x0) as usize,
        (rect.y0 - band.rect.y0) as usize,
    );
    let (w, h) = (rect.width() as usize, rect.height() as usize);
    let mut ss = 0f64;
    for y in 0..h {
        let at = (oy + y) * bw + ox;
        ss += match &band.samples {
            Samples::Int(d) => d[at..at + w]
                .iter()
                .map(|&v| (v as f64).powi(2))
                .sum::<f64>(),
            Samples::Long(d) => d[at..at + w].iter().map(|&v| (v as f64).powi(2)).sum(),
            Samples::Short(d) => d[at..at + w].iter().map(|&v| (v as f64).powi(2)).sum(),
            Samples::Float(d) => d[at..at + w].iter().map(|&v| (v as f64).powi(2)).sum(),
            _ => unreachable!("masked bands keep samples"),
        };
    }
    let a = (ss / (w * h).max(1) as f64).sqrt() / delta;
    (1.0 + a / m.threshold).powf(-m.strength)
}

/// Distortion weight factor of a block from the share of its samples inside the region.
fn region_weight(band: &BandData, rect: Rect, w: f64) -> f64 {
    let Some(m) = band.mask.as_deref().filter(|_| w != 1.0) else {
        return 1.0;
    };
    let bw = band.rect.width() as usize;
    let (ox, oy) = (
        (rect.x0 - band.rect.x0) as usize,
        (rect.y0 - band.rect.y0) as usize,
    );
    let (w0, h0) = (rect.width() as usize, rect.height() as usize);
    let inside: usize = (0..h0)
        .map(|y| {
            m[(oy + y) * bw + ox..][..w0]
                .iter()
                .filter(|&&v| v != 0)
                .count()
        })
        .sum();
    1.0 + (w - 1.0) * inside as f64 / (w0 * h0).max(1) as f64
}

fn block_values(job: &Job) -> (usize, usize, Vec<i32>, Option<Vec<f64>>) {
    let b = job.band;
    let bw = b.rect.width() as usize;
    let w = job.rect.width() as usize;
    let h = job.rect.height() as usize;
    let ox = (job.rect.x0 - b.rect.x0) as usize;
    let oy = (job.rect.y0 - b.rect.y0) as usize;
    let mut values = Vec::with_capacity(w * h);
    let in_roi = |y: usize, x: usize| {
        b.mask
            .as_ref()
            .is_some_and(|m| m[(oy + y) * bw + ox + x] != 0)
    };
    match &b.samples {
        Samples::Int(_) | Samples::Short(_) => {
            for y in 0..h {
                for x in 0..w {
                    let at = (oy + y) * bw + ox + x;
                    let v = match &b.samples {
                        Samples::Short(d) => d[at].into(),
                        Samples::Int(d) => d[at],
                        _ => 0,
                    };
                    values.push(if in_roi(y, x) { v << job.shift } else { v });
                }
            }
            (w, h, values, None)
        }
        Samples::Long(_) => unreachable!("deep components take no region of interest"),
        Samples::Float(d) => {
            let mut exact = Vec::with_capacity(w * h);
            let inv = 1.0 / job.delta;
            let up = (1u64 << job.shift) as f64;
            for y in 0..h {
                for (x, &v) in d[(oy + y) * bw + ox..(oy + y) * bw + ox + w]
                    .iter()
                    .enumerate()
                {
                    let mut a = (v as f64).abs() * inv;
                    let mut q = a.floor() as i32;
                    if in_roi(y, x) {
                        a *= up;
                        q <<= job.shift;
                    }
                    exact.push(a);
                    values.push(if v < 0.0 { -q } else { q });
                }
            }
            (w, h, values, Some(exact))
        }
        _ => unreachable!("quantised words feed blocks whole"),
    }
}

fn with_src<R>(job: &Job, f: impl FnOnce(usize, usize, block::Src) -> R) -> R {
    let b = job.band;
    let stride = b.rect.width() as usize;
    let at = (job.rect.y0 - b.rect.y0) as usize * stride + (job.rect.x0 - b.rect.x0) as usize;
    let (w, h) = (job.rect.width() as usize, job.rect.height() as usize);
    if let (Samples::Float(d), true) = (&b.samples, job.trellis) {
        let block: Vec<f32> = d[at..]
            .chunks(stride)
            .take(h)
            .flat_map(|r| &r[..w])
            .copied()
            .collect();
        let values = part2::trellis(&block, w, job.delta / 2.0);
        return f(
            w,
            h,
            block::Src::Int {
                values: &values,
                stride: w,
            },
        );
    }
    match (&b.samples, &b.mask) {
        (Samples::Int(d), None) => f(
            w,
            h,
            block::Src::Int {
                values: &d[at..],
                stride,
            },
        ),
        (Samples::Short(d), None) => f(
            w,
            h,
            block::Src::Short {
                values: &d[at..],
                stride,
            },
        ),
        (Samples::Long(d), None) => f(
            w,
            h,
            block::Src::Long {
                values: &d[at..],
                stride,
            },
        ),
        (Samples::Float(d), None) => f(
            w,
            h,
            block::Src::Float {
                values: &d[at..],
                stride,
                inv: 1.0 / job.delta,
            },
        ),
        (Samples::Quant(d), None) => f(
            w,
            h,
            block::Src::Quant {
                values: &d[at..],
                stride,
            },
        ),
        (Samples::Empty, _) => {
            let zeros = vec![0i16; w * h];
            f(
                w,
                h,
                block::Src::Short {
                    values: &zeros,
                    stride: w,
                },
            )
        }
        _ => {
            let (w, h, values, exact) = block_values(job);
            let src = match &exact {
                Some(exact) => block::Src::Exact {
                    values: &values,
                    exact,
                    stride: w,
                },
                None => block::Src::Int {
                    values: &values,
                    stride: w,
                },
            };
            f(w, h, src)
        }
    }
}

fn code_block(job: &Job) -> Block {
    if matches!(job.band.samples, Samples::Empty) {
        return block(job, CodedBlock::default());
    }
    let coded = with_src(job, |w, h, src| {
        let o = job.band.orientation;
        t1::encode_block(w, h, src, o, job.style, job.first, job.stop, job.limit)
    });
    block(job, coded)
}

/// Applies `f` to each cell of a batch.
fn each<R>(f: impl Fn(usize, Job) -> R + Sync) -> impl Fn(&[usize], Vec<Job>) -> Vec<R> + Sync {
    move |ks, jobs| ks.iter().zip(jobs).map(|(&k, j)| f(k, j)).collect()
}

/// Codes a batch of jobs, classic ones through the interleaved MQ coder.
fn code_batch(jobs: &[Job]) -> Vec<Block> {
    if jobs
        .iter()
        .all(|j| matches!(j.band.samples, Samples::Empty))
    {
        return jobs
            .iter()
            .map(|j| block(j, CodedBlock::default()))
            .collect();
    }
    let inputs = jobs.iter().map(input);
    let Some(inputs) = inputs.collect::<Option<Vec<_>>>() else {
        return jobs.iter().map(code_block).collect();
    };
    let coded = t1::encode_blocks(&inputs);
    coded
        .into_iter()
        .zip(jobs)
        .map(|(c, j)| block(j, c))
        .collect()
}

fn input<'a>(job: &Job<'a>) -> Option<t1::Input<'a>> {
    let b = job.band;
    if job.style.ht() || b.mask.is_some() || job.trellis || matches!(b.samples, Samples::Empty) {
        return None;
    }
    let stride = b.rect.width() as usize;
    let at = (job.rect.y0 - b.rect.y0) as usize * stride + (job.rect.x0 - b.rect.x0) as usize;
    let src = match &b.samples {
        Samples::Int(d) => block::Src::Int {
            values: &d[at..],
            stride,
        },
        Samples::Short(d) => block::Src::Short {
            values: &d[at..],
            stride,
        },
        Samples::Long(d) => block::Src::Long {
            values: &d[at..],
            stride,
        },
        Samples::Float(d) => block::Src::Float {
            values: &d[at..],
            stride,
            inv: 1.0 / job.delta,
        },
        Samples::Quant(d) => block::Src::Quant {
            values: &d[at..],
            stride,
        },
        Samples::Empty => return None,
    };
    Some(t1::Input {
        width: job.rect.width() as usize,
        height: job.rect.height() as usize,
        src,
        orientation: b.orientation,
        style: job.style,
        first: job.first,
        stop: job.stop,
        limit: job.limit,
    })
}

fn block(job: &Job, mut coded: CodedBlock) -> Block {
    coded.data.shrink_to_fit();
    let ht = job.style.ht();
    Block {
        zero: 0,
        cuts: Vec::new(),
        hull: hull(&coded, job.weight, ht),
        coded,
        weight: job.weight,
        ht,
    }
}

const MARGIN: f64 = 2.0;
/// How far below a slope sampled from some of the blocks the rest are coded: the slope the
/// target settles at is often that much lower, and blocks cut short are coded again.
const SPARE: f64 = 1.25;

fn area(j: &Job) -> f64 {
    j.rect.width() as f64 * j.rect.height() as f64
}

/// Codes every block. With `sets`, HT blocks pick that many sets each from their own
/// forecast; with a byte target on the last layer they are coded in five fixed batches, each
/// guided by what the earlier batches project for the target.
fn code(jobs: &mut [Job], layers: &[Layer]) -> Vec<Block> {
    let last = *layers.last().expect("validated");
    let open = layers
        .iter()
        .any(|l| matches!(l, Layer::All | Layer::Fraction(_) | Layer::Psnr(_)));
    let classic = jobs.iter().all(|j| !j.style.ht() && j.stop.is_some());
    match last {
        Layer::Bytes(b) if classic && !open => code_classic(jobs, b as f64),
        Layer::Slope(s) if classic && !open => {
            for j in jobs.iter_mut() {
                j.stop = Some(s / (MARGIN * j.weight));
            }
            jobs.par_iter().map(code_block).collect()
        }
        _ => jobs.par_chunks(4).flat_map_iter(code_batch).collect(),
    }
}

/// Census hulls as `(passes, slope, bytes since the previous point)`.
fn census_hulls(
    census: &[Vec<census::Pass>],
    weights: &[f64],
    scale: &census::Scale,
) -> Vec<Vec<(u32, f64, f64)>> {
    census
        .par_iter()
        .zip(weights.par_iter())
        .map(|(c, &weight)| {
            let pts = scale.points(c);
            let mut from = 0.0;
            hull_of(&pts, weight)
                .into_iter()
                .map(|(k, slope)| {
                    let r = pts[k as usize - 1].0;
                    let step = r - from;
                    from = r;
                    (k, slope, step)
                })
                .collect()
        })
        .collect()
}

fn census_cut(hull: &[(u32, f64, f64)], lambda: f64) -> u32 {
    hull.iter()
        .take_while(|h| h.1 >= lambda)
        .last()
        .map_or(0, |h| h.0)
}

/// The slope at which the blocks coded so far pass `target` bytes, each standing for the area
/// of its group left uncoded. A block comes as its group, its area and itself once coded.
fn sampled_slope<'a>(
    blocks: impl Iterator<Item = (u64, f64, Option<&'a Block>)> + Clone,
    target: f64,
) -> f64 {
    // Area coded and area in all, by group.
    let mut areas: std::collections::HashMap<u64, (f64, f64)> = Default::default();
    for (group, area, b) in blocks.clone() {
        let a = areas.entry(group).or_default();
        a.0 += if b.is_some() { area } else { 0.0 };
        a.1 += area;
    }
    let steps = blocks.filter_map(|(group, _, b)| {
        let (coded, all) = areas[&group];
        Some(hull_steps(b?).map(move |(slope, r)| (slope, r * all / coded)))
    });
    slope_for(steps.flatten(), target)
}

/// Classic blocks coded until their slope falls `SPARE` below the one that meets `target`.
/// The first block of every band and one in sixteen of the rest are coded whole first, and
/// the slope is the one their bytes pass the target at, pro rata. Blocks whose coded passes
/// all lie above the exact final slope are coded again.
fn code_classic(jobs: &mut [Job], target: f64) -> Vec<Block> {
    let group = |j: &Job| std::ptr::from_ref(j.band) as u64;
    let mut seen = std::collections::HashSet::new();
    let probe: Vec<bool> = jobs
        .iter()
        .enumerate()
        .map(|(i, j)| seen.insert(group(j)) || i.is_multiple_of(16))
        .collect();
    let mut blocks: Vec<Option<Block>> = (0..jobs.len())
        .into_par_iter()
        .map(|i| probe[i].then(|| code_block(&jobs[i])))
        .collect();
    let sample = jobs
        .iter()
        .zip(&blocks)
        .map(|(j, b)| (group(j), area(j), b.as_ref()));
    let lambda = sampled_slope(sample, target);
    let rest: Vec<usize> = (0..jobs.len()).filter(|&i| !probe[i]).collect();
    for &i in &rest {
        let j = &mut jobs[i];
        j.stop = Some(lambda / (SPARE * j.weight));
    }
    let coded: Vec<(usize, Block)> = rest
        .par_chunks(4)
        .flat_map_iter(|ks| {
            let Some(inputs) = ks
                .iter()
                .map(|&i| input(&jobs[i]))
                .collect::<Option<Vec<_>>>()
            else {
                return ks.iter().map(|&i| (i, code_block(&jobs[i]))).collect();
            };
            let coded = t1::encode_blocks(&inputs);
            ks.iter()
                .zip(coded)
                .map(|(&i, c)| (i, block(&jobs[i], c)))
                .collect::<Vec<_>>()
        })
        .collect();
    for (i, b) in coded {
        blocks[i] = Some(b);
    }
    let mut blocks: Vec<Block> = blocks.into_iter().map(|b| b.expect("coded")).collect();
    let lambda = slope_at(&blocks, target);
    let again: Vec<usize> = rest
        .into_iter()
        .filter(|&i| short(&blocks[i], lambda))
        .collect();
    for &i in &again {
        let j = &mut jobs[i];
        j.stop = Some(lambda / (MARGIN * j.weight));
    }
    let redo: Vec<Block> = again.par_iter().map(|&i| code_block(&jobs[i])).collect();
    for (i, b) in again.into_iter().zip(redo) {
        blocks[i] = b;
    }
    blocks
}

/// Whether a block stopped early with every coded pass above slope `lambda`.
fn short(b: &Block, lambda: f64) -> bool {
    b.coded.truncated() && b.hull.last().is_some_and(|h| h.1 >= lambda)
}

/// The hull of a block as `(slope, bytes since the previous point)`.
fn hull_steps(b: &Block) -> impl Iterator<Item = (f64, f64)> + '_ {
    let mut from = 0;
    b.hull.iter().map(move |&(p, slope)| {
        let r = pass_rate(&b.coded, p as usize, b.ht) - pass_rate(&b.coded, from as usize, b.ht);
        from = p;
        (slope, r as f64)
    })
}

/// Lowest hull slope whose passes, taken in slope order, exceed `bytes` of block data.
fn slope_at(blocks: &[Block], bytes: f64) -> f64 {
    slope_for(blocks.iter().flat_map(hull_steps), bytes)
}

/// Lowest slope of `(slope, bytes)` steps, taken in slope order, past `bytes` in total.
fn slope_for(steps: impl Iterator<Item = (f64, f64)>, bytes: f64) -> f64 {
    let mut steps: Vec<(f64, f64)> = steps.collect();
    steps.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut sum = 0.0;
    for (slope, r) in steps {
        sum += r;
        if sum > bytes {
            return slope;
        }
    }
    0.0
}

/// Bytes of the first `k` passes, counted from the start of their HT set.
fn pass_rate(cb: &CodedBlock, k: usize, ht: bool) -> u32 {
    let Some(i) = k.checked_sub(1) else {
        return 0;
    };
    let base = if ht && i >= 3 {
        cb.passes[i - i % 3 - 1].rate
    } else {
        0
    };
    cb.passes[i].rate - base
}

pub(crate) fn hull(cb: &CodedBlock, weight: f64, ht: bool) -> Vec<(u32, f64)> {
    let points: Vec<(f64, f64)> = cb
        .passes
        .iter()
        .enumerate()
        .map(|(k, p)| (pass_rate(cb, k + 1, ht) as f64, p.dist))
        .collect();
    hull_of(&points, weight)
}

const BINS: usize = 1600;
/// Blocks below which a byte-targeted HT save codes every set instead of stopping early.
const FEW_BLOCKS: usize = 256;
/// How far below the running slope a one-pass classic save codes its blocks: the slope its
/// target settles at lies below the running one where later rows are plainer.
const REACH: f64 = 2.0;
/// The share of a picture's area whose blocks a one-pass save cut too short that has them coded
/// again.
const SHORT: f64 = 1.0 / 20.0;
/// Rows a block's running slope trails its own: it is the slope of the blocks of every stripe
/// at least this far above, all of them coded by then, so it never depends on which thread
/// finished first. Further back the coders wait less for it.
const TRAIL: usize = 256 / STRIPE;

fn bin(slope: f64) -> usize {
    if slope.is_finite() {
        ((slope.log2() + 40.0) * 16.0).clamp(0.0, (BINS - 1) as f64) as usize
    } else {
        BINS - 1
    }
}

/// Coded bytes binned by hull slope, the area they came from, and the highest bin `at` whose
/// bytes and those above it, `above`, pass the budget of that area.
struct Seen {
    bins: Vec<f64>,
    area: f64,
    at: usize,
    above: f64,
}

/// Coded bytes binned by hull slope over the area seen so far, for a running estimate of the
/// slope a byte target settles at: the slope where those bytes exceed the target pro rata.
/// Blocks are taken in by stripe and a stripe counts once every stripe above it is coded, so
/// the slope each stripe is given is the same at any thread count. Bytes and areas are whole
/// numbers, so their sums do not depend on the order blocks finish in.
struct Gate {
    /// Bytes per sample the slope is set to spend.
    budget: f64,
    /// Stripes the slope trails by.
    trail: usize,
    lambda: AtomicU64,
    has_bands: AtomicBool,
    seen: Mutex<Seen>,
    /// Bytes per census bit of the stripes taken in, for cuts made before coding.
    fit: Mutex<census::Fit>,
    stripes: Mutex<Stripes>,
    /// For a picture written in bands: what the bands left over, once written.
    bands: Mutex<Option<Bands>>,
}

#[derive(Default)]
struct Stripes {
    list: Vec<Stripe>,
    /// Stripes taken in, in order, with the slope and census scale after each.
    taken: Vec<(f64, census::Scale)>,
    /// The slope and scale stripes are given where a written band changed the budget.
    given: Vec<Option<(f64, census::Scale)>>,
}

/// Bands of a picture written as it is coded. A band is written once it and the bands after it
/// in its window are coded, and sets the budget for what is left. A stripe takes the budget of
/// the last band whose window lies wholly in the stripes it trails, so which bands count does
/// not depend on threads.
struct Bands {
    window: usize,
    /// By cell, its band.
    of: Vec<u32>,
    /// By band: blocks, blocks handed out, and the last stripe one was handed out in.
    total: Vec<usize>,
    out: Vec<usize>,
    last: Vec<usize>,
    /// Bytes a sample left after each band written, in order.
    budgets: Vec<f64>,
}

/// One stripe's blocks before they count: their bytes by slope bin, area and census fits (by
/// cell, to be summed in one order), the blocks still to come, and the senders yet to finish.
#[derive(Default)]
struct Stripe {
    adds: Vec<(usize, f64)>,
    area: f64,
    fits: Vec<(usize, census::Fit)>,
    left: usize,
    sent: usize,
    senders: usize,
}

impl Gate {
    fn new(target: f64, area: f64, trail: usize) -> Gate {
        Gate {
            budget: target / area,
            trail,
            lambda: AtomicU64::new(0),
            has_bands: AtomicBool::new(false),
            seen: Mutex::new(Seen {
                bins: vec![0.0; BINS],
                area: 0.0,
                at: BINS,
                above: 0.0,
            }),
            fit: Mutex::default(),
            stripes: Mutex::default(),
            bands: Mutex::new(None),
        }
    }

    /// Cells `ks` are handed out in stripe `e`.
    fn handed_many(&self, ks: &[usize], e: usize) {
        if !self.has_bands.load(Relaxed) {
            return;
        }
        if let Some(b) = lock(&self.bands).as_mut() {
            for &k in ks {
                let band = b.of[k] as usize;
                b.out[band] += 1;
                b.last[band] = b.last[band].max(e);
            }
        }
    }

    /// The budget for stripes trailing stripe `need`: that of the last band written whose
    /// window was handed out by then, once it is written; `None` unless written in bands.
    fn band_budget(&self, need: usize, help: &impl Fn() -> bool) -> Option<f64> {
        if !self.has_bands.load(Relaxed) {
            return None;
        }
        let last = {
            let g = lock(&self.bands);
            let b = g.as_ref()?;
            let n = b.total.len();
            let done = |j: usize| b.out[j] == b.total[j] && b.last[j] <= need;
            (0..n)
                .take_while(|&k| (k..n.min(k + b.window)).all(done))
                .last()
        };
        let Some(last) = last else {
            return Some(self.budget);
        };
        loop {
            let b = lock(&self.bands);
            let budgets = &b.as_ref()?.budgets;
            if let Some(&v) = budgets.get(last) {
                return Some(v);
            }
            let latest = budgets.last().copied();
            drop(b);
            if help() {
                continue;
            }
            match rayon::yield_now() {
                Some(rayon::Yield::Executed) => {}
                Some(rayon::Yield::Idle) => {
                    std::thread::sleep(std::time::Duration::from_micros(20))
                }
                None => return Some(latest.unwrap_or(self.budget)),
            }
        }
    }

    fn stripe(list: &mut Vec<Stripe>, e: usize) -> &mut Stripe {
        if list.len() <= e {
            list.resize_with(e + 1, Stripe::default);
        }
        &mut list[e]
    }

    /// Stripe `e` brings `n` blocks more.
    fn expect(&self, e: usize, n: usize) {
        Self::stripe(&mut lock(&self.stripes).list, e).left += n;
    }

    /// One of the `senders` of stripe `e` has handed on all its blocks.
    fn sent(&self, e: usize, senders: usize) {
        let mut s = lock(&self.stripes);
        let st = Self::stripe(&mut s.list, e);
        st.sent += 1;
        st.senders = senders;
    }

    /// Waits, running other work (`help` first), until the stripes that stripe `e` trails are
    /// coded. Only the thread that hands out the stripes waits, before it hands out `e`: a
    /// thread that waits while lifting a stripe could hold up the stripes it waits for.
    fn prepare(&self, e: usize, help: impl Fn() -> bool) {
        let Some(need) = e.checked_sub(self.trail) else {
            return;
        };
        let scale = loop {
            if let Some((_, scale)) = self.take(need) {
                break scale;
            }
            if help() {
                continue;
            }
            match rayon::yield_now() {
                Some(rayon::Yield::Executed) => {}
                Some(rayon::Yield::Idle) => {
                    std::thread::sleep(std::time::Duration::from_micros(20))
                }
                // Outside a pool no other thread codes the stripes it waits for, and this one
                // cannot: it takes what is coded, as a lone thread always finds the same.
                None => return self.give(e, need),
            }
        };
        if let Some(budget) = self.band_budget(need, &help) {
            let lambda = self.settle(budget);
            let mut s = lock(&self.stripes);
            if s.given.len() <= e {
                s.given.resize(e + 1, None);
            }
            s.given[e] = Some((lambda, scale));
        }
    }

    /// Gives stripe `e` the slope after the stripes up to `need` that are coded.
    fn give(&self, e: usize, need: usize) {
        let _ = self.take(need);
        let mut s = lock(&self.stripes);
        let got = match s.taken.len().min(need + 1) {
            0 => (0.0, census::Scale::PRIOR),
            n => s.taken[n - 1],
        };
        if s.given.len() <= e {
            s.given.resize(e + 1, None);
        }
        s.given[e] = Some(got);
    }

    /// The slope and census scale for the blocks of stripe `e`, which [`Gate::prepare`] made
    /// ready.
    fn slope(&self, e: usize) -> (f64, census::Scale) {
        if let Some(&Some(g)) = lock(&self.stripes).given.get(e) {
            return g;
        }
        match e.checked_sub(self.trail) {
            Some(need) => self.take(need).expect("prepared"),
            None => (0.0, census::Scale::PRIOR),
        }
    }

    /// Takes in the coded stripes in order through `need`, if they are all coded.
    fn take(&self, need: usize) -> Option<(f64, census::Scale)> {
        let mut s = lock(&self.stripes);
        while s.taken.len() <= need {
            let k = s.taken.len();
            let st = s.list.get_mut(k)?;
            if st.senders == 0 || st.sent < st.senders || st.left > 0 {
                return None;
            }
            let mut st = std::mem::take(st);
            let lambda = self.count(&st.adds, st.area);
            st.fits.sort_by_key(|f| f.0);
            let mut fit = lock(&self.fit);
            for (_, f) in &st.fits {
                fit.merge(f);
            }
            let scale = fit.scale(&census::Scale::PRIOR);
            drop(fit);
            s.taken.push((lambda, scale));
        }
        Some(s.taken[need])
    }

    /// Takes in every stripe; true when all were coded.
    fn finish(&self) -> bool {
        let n = lock(&self.stripes).list.len();
        n == 0 || self.take(n - 1).is_some()
    }

    /// Adds bytes by bin and area to what counts, and sets the slope they give.
    fn count(&self, adds: &[(usize, f64)], area: f64) -> f64 {
        let mut g = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        let s = &mut *g;
        for &(i, add) in adds {
            s.bins[i] += add;
            if i >= s.at {
                s.above += add;
            }
        }
        s.area += area;
        drop(g);
        self.settle(self.budget)
    }

    /// The slope at which what counts spends `budget` bytes a sample.
    fn settle(&self, budget: f64) -> f64 {
        let mut g = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        let s = &mut *g;
        let limit = budget * s.area;
        // The highest bin whose bytes and those above it pass the limit, moved from where it
        // was.
        while s.at + 1 < BINS && s.above - s.bins[s.at] > limit {
            s.above -= s.bins[s.at];
            s.at += 1;
        }
        while s.at > 0 && s.above <= limit {
            s.at -= 1;
            s.above += s.bins[s.at];
        }
        let lambda = match s.above > limit {
            true => 2f64.powf(s.at as f64 / 16.0 - 40.0),
            false => 0.0,
        };
        self.lambda.store(lambda.to_bits(), Relaxed);
        lambda
    }

    /// The pass a block's census predicts its hull leaves at `lambda`, by `scale`.
    fn cut(census: &[census::Pass], weight: f64, lambda: f64, scale: &census::Scale) -> u32 {
        let hull = census_hulls(&[census.to_vec()], &[weight], scale);
        census_cut(&hull[0], lambda)
    }

    /// The census scale fitted to every stripe taken in.
    fn scale(&self) -> census::Scale {
        lock(&self.fit).scale(&census::Scale::PRIOR)
    }

    /// The slope after every stripe was taken in.
    fn lambda(&self) -> f64 {
        f64::from_bits(self.lambda.load(Relaxed))
    }

    /// Notes a batch of coded blocks for a single lock acquisition on `self.stripes`.
    fn note_batch(&self, entries: &[(Mark, &Block, f64, Option<&[census::Pass]>)]) {
        let Some((first, ..)) = entries.first() else {
            return;
        };
        let stripe = first.stripe;
        let same_stripe = entries.iter().all(|(m, ..)| m.stripe == stripe);
        if same_stripe {
            let mut adds = Vec::with_capacity(entries.len() * 12);
            let mut fits = Vec::with_capacity(entries.len());
            let mut area_sum = 0.0;
            for &(m, b, area, c) in entries {
                if let Some(c) = c {
                    let rates: Vec<u32> = b.coded.passes.iter().map(|p| p.rate).collect();
                    let mut f = census::Fit::default();
                    f.add(c, &rates);
                    fits.push((m.cell, f));
                }
                let mut at = 0;
                for &(k, slope) in &b.hull {
                    let r = pass_rate(&b.coded, k as usize, b.ht);
                    adds.push((bin(slope), r.saturating_sub(at) as f64));
                    at = r;
                }
                area_sum += area;
            }
            let mut s = lock(&self.stripes);
            let st = Self::stripe(&mut s.list, stripe);
            st.fits.extend(fits);
            st.adds.extend(adds);
            st.area += area_sum;
            st.left -= entries.len();
            return;
        }
        let prepared: Vec<_> = entries
            .iter()
            .map(|&(m, b, area, c)| {
                let fit = c.map(|c| {
                    let rates: Vec<u32> = b.coded.passes.iter().map(|p| p.rate).collect();
                    let mut f = census::Fit::default();
                    f.add(c, &rates);
                    (m.cell, f)
                });
                let mut adds = Vec::with_capacity(b.hull.len());
                let mut at = 0;
                for &(k, slope) in &b.hull {
                    let r = pass_rate(&b.coded, k as usize, b.ht);
                    adds.push((bin(slope), r.saturating_sub(at) as f64));
                    at = r;
                }
                (m.stripe, fit, adds, area)
            })
            .collect();
        let mut s = lock(&self.stripes);
        for (e, fit, adds, area) in prepared {
            let st = Self::stripe(&mut s.list, e);
            if let Some(f) = fit {
                st.fits.push(f);
            }
            st.adds.extend(adds);
            st.area += area;
            st.left -= 1;
        }
    }
}

/// Classic blocks coded side by side, each to the pass its census puts at its stripe's running
/// slope over `reach`, then taken in by `gate`.
fn code_gated(gate: &Gate, mut jobs: Vec<Job>, reach: f64) -> Vec<Block> {
    let census: Vec<Option<Vec<census::Pass>>> = jobs
        .iter_mut()
        .map(|j| {
            if matches!(j.band.samples, Samples::Empty) {
                j.limit = 0;
                return None;
            }
            let m = j.mark.expect("marked");
            let lambda = m.lambda / reach;
            (lambda > 0.0).then(|| {
                let census = with_src(j, census::block);
                j.limit = Gate::cut(&census, j.weight, lambda, &m.scale);
                census
            })
        })
        .collect();
    let marks: Vec<Mark> = jobs.iter().map(|j| j.mark.expect("marked")).collect();
    let areas: Vec<f64> = jobs.iter().map(area).collect();
    let mut blocks: Vec<Option<Block>> = jobs.iter().map(|_| None).collect();
    let (todo, empty): (Vec<_>, Vec<_>) = jobs.into_iter().enumerate().partition(|(i, j)| {
        !matches!(j.band.samples, Samples::Empty) && (census[*i].is_none() || j.limit > 0)
    });
    for (i, j) in empty {
        blocks[i] = Some(block(&j, CodedBlock::default()));
    }
    let (at, batch): (Vec<usize>, Vec<Job>) = todo.into_iter().unzip();
    for (i, b) in at.into_iter().zip(code_batch(&batch)) {
        blocks[i] = Some(b);
    }
    let blocks: Vec<Block> = blocks.into_iter().map(|b| b.expect("coded")).collect();
    let entries: Vec<(Mark, &Block, f64, Option<&[census::Pass]>)> = marks
        .iter()
        .zip(&blocks)
        .zip(&areas)
        .zip(&census)
        .map(|(((&m, b), &a), c)| (m, b, a, c.as_deref()))
        .collect();
    gate.note_batch(&entries);
    blocks
}

/// Pass counts and slopes of the upper convex hull of cumulative `(rate, distortion)` points.
fn hull_of(points: &[(f64, f64)], weight: f64) -> Vec<(u32, f64)> {
    let mut st: Vec<(u32, f64, f64)> = vec![(0, 0.0, 0.0)];
    for (k, &(r, d)) in points.iter().enumerate() {
        let d = d * weight;
        if d <= st.last().expect("origin").2 {
            continue;
        }
        loop {
            let (_, r0, d0) = *st.last().expect("origin");
            if r <= r0 {
                if st.len() > 1 {
                    st.pop();
                    continue;
                }
                break;
            }
            if st.len() >= 2 {
                let (_, r1, d1) = st[st.len() - 2];
                let last = if r0 > r1 {
                    (d0 - d1) / (r0 - r1)
                } else {
                    f64::INFINITY
                };
                if (d - d0) / (r - r0) >= last {
                    st.pop();
                    continue;
                }
            }
            break;
        }
        st.push((k as u32 + 1, r, d));
    }
    st.windows(2)
        .map(|w| {
            let slope = if w[1].1 > w[0].1 {
                (w[1].2 - w[0].2) / (w[1].1 - w[0].1)
            } else {
                f64::INFINITY
            };
            (w[1].0, slope)
        })
        .collect()
}

struct QuantInfo {
    key: QuantKey,
    component: usize,
    quant: Quant,
    delta: Vec<f64>,
    exps: Vec<u32>,
    weights: Vec<f64>,
}

struct QuantSetup<'a> {
    siz: &'a Siz,
    opts: &'a Options,
    mct: bool,
    effs: &'a [Vec<Eff>],
    maxima: &'a [Vec<Vec<f64>>],
}

impl QuantSetup<'_> {
    fn compute(&self, e: &Eff, c: usize) -> Result<QuantInfo> {
        let key = e.quant_key();
        let nl = e.levels as usize;
        let shapes = e.bands();
        let nbands = shapes.len();
        let mut maxima = vec![0f64; nbands];
        for (t, effs) in self.effs.iter().enumerate() {
            if effs[c].quant_key() == key {
                for (m, v) in maxima.iter_mut().zip(&self.maxima[t][c]) {
                    *m = m.max(*v);
                }
            }
        }
        let precision = self.siz.components[c].precision as u32;
        let reversible = e.reversible;
        let info: Vec<(Orientation, u32)> = shapes.iter().map(|&(o, l, ..)| (o, l)).collect();
        let gains: Vec<u32> = shapes.iter().map(|s| s.3).collect();
        let opts = self.opts;
        let chroma = match opts.weight_preset {
            Some(WeightPreset::Grey) => false,
            Some(WeightPreset::Chroma) => (1..3).contains(&c),
            None => self.mct && (1..3).contains(&c),
        };
        let visual = opts.visual || opts.weight_preset.is_some();
        // A sub-sampled component's band of level l holds the frequencies of level l + log2(d).
        let cs = &self.siz.components[c];
        let coarser = (cs.dx.min(cs.dy).max(1) as f64).log2().floor() as u32;
        let ycc = self.mct || opts.colour_space == Some(18);
        let kind = if ycc && (1..3).contains(&c) { c } else { 0 };
        let fade = opts.qfactor.map(qfactor_fade);
        let vis: Vec<f64> = info
            .iter()
            .map(|&(o, level)| {
                let w = match fade {
                    Some((e, _)) => qfactor_weight(kind, o, level, (cs.dx, cs.dy)).powf(e),
                    None if visual => opts.quality_model.weight(chroma, o, level + coarser),
                    None => 1.0,
                };
                opts.band_weights
                    .iter()
                    .filter(|b| b.matches(c, level, o))
                    .fold(w, |w, b| w * b.weight)
            })
            .collect();
        let shaped = |d: f64| {
            let d = match opts.step_range {
                Some((lo, hi)) => {
                    let scale = 2f64.powi(precision as i32);
                    d.clamp(lo * scale, hi * scale)
                }
                None => d,
            };
            if opts.pow2_steps {
                2f64.powf(d.log2().round())
            } else {
                d
            }
        };
        let norms: Vec<f64> = shapes.iter().map(|s| s.2).collect();
        let mut steps = Vec::with_capacity(nbands);
        let mut delta = Vec::with_capacity(nbands);
        let mut exps = Vec::with_capacity(nbands);
        let mut guard = e.guard as u32;
        let count = |n: usize, what: &str| {
            if n == nbands {
                Ok(())
            } else {
                Err(Error::invalid(
                    "encoder options",
                    format!("{n} {what} for {nbands} subbands"),
                ))
            }
        };
        if reversible {
            if let Some(r) = &opts.abs_ranges {
                count(r.len(), "range bit counts")?;
            }
            for b in 0..nbands {
                let need = 64 - (maxima[b] as u64).leading_zeros();
                let eps = match &opts.abs_ranges {
                    Some(r) => r[b] as u32,
                    None => (precision + gains[b]).max((need + 1).saturating_sub(guard)),
                };
                exps.push(eps);
                delta.push(1.0);
            }
            // An exponent takes five bits (T.800 A.6.4): the bit-planes above 31 go to the
            // guard bits, which bands of smaller exponents then have to spare.
            let over = exps.iter().max().map_or(0, |&e| e.saturating_sub(31));
            if over > 0 && opts.abs_ranges.is_some() || guard + over > 7 {
                return Err(Error::invalid("encoder", "sample range is too large"));
            }
            guard += over;
            for e in &mut exps {
                *e = (*e).min(31);
                steps.push((*e as u8, 0u16));
            }
        } else {
            // Energy gain of turning each component back into RGB, over luminance's.
            let gain = |c: usize| match ycc && c < 3 {
                true => [3.0f64, 3.2584, 2.4756][c] / 3.0,
                false => 1.0,
            };
            let usual = e.step.is_none() && opts.quality.is_none() && fade.is_none();
            let rel = match (e.step, self.opts.quality, fade) {
                (Some(s), ..) => s,
                (None, _, Some((_, alpha_m))) => {
                    alpha_m + 2f64.powi(-(precision as i32)) / std::f64::consts::SQRT_2
                }
                (None, Some(q), None) => opts.quality_model.step(q, precision),
                // The usual default: 1/256 of the range up to 8 bits, one sample to 12, 1/4096
                // of the range past 12.
                (None, None, None) => 2f64.powi(-(precision.clamp(8, 12) as i32)),
            };
            // With it go the usual norms: a dyadic band deeper than four levels (LL) or five
            // (details) takes twice the norm of the level above.
            let regular = e.detail.is_none() && e.splits.iter().all(|&s| s == 1);
            let norms: Vec<f64> = match usual && regular {
                true => info
                    .iter()
                    .zip(&norms)
                    .map(|(&(o, l), &n)| {
                        let (xh, yh) = (
                            matches!(o, Orientation::Hl | Orientation::Hh),
                            matches!(o, Orientation::Lh | Orientation::Hh),
                        );
                        let cap = if o == Orientation::Ll { 4 } else { 5 };
                        match l > cap {
                            true => {
                                dwt::band_norm(cap, xh, yh, false) * 2f64.powi((l - cap) as i32)
                            }
                            false => n,
                        }
                    })
                    .collect(),
                false => norms.clone(),
            };
            let base = rel * 2f64.powi(precision as i32);
            let qvis = |b: usize| {
                if self.opts.qfactor.is_some() {
                    vis[b] * gain(c).sqrt()
                } else if self.opts.quality.is_some() || self.opts.weighted_steps {
                    vis[b]
                } else {
                    1.0
                }
            };
            let unit = |b: usize| 2f64.powi((precision + gains[b]) as i32);
            if e.derived {
                let d0 = match &opts.abs_steps {
                    Some(f) => f[0] * unit(0),
                    None => shaped(base / norms[0]),
                };
                let (eps0, mu, _) = step_bits(d0, precision);
                steps.push((eps0, mu));
                for (&(_, level), &gain) in info.iter().zip(&gains) {
                    let eps = (eps0 as i32 - nl as i32 + level as i32).max(0) as u32;
                    exps.push(eps);
                    delta.push(
                        2f64.powi(precision as i32 + gain as i32 - eps as i32)
                            * (1.0 + mu as f64 / 2048.0),
                    );
                }
            } else if let Some(f) = &opts.abs_steps {
                count(f.len(), "step sizes")?;
                for b in 0..nbands {
                    let (eps, mu, actual) = step_bits(f[b] * unit(b), precision + gains[b]);
                    steps.push((eps, mu));
                    exps.push(eps as u32);
                    delta.push(actual);
                }
            } else if let Some(given) = &self.opts.steps {
                if given.len() != nbands {
                    return Err(Error::invalid(
                        "encoder options",
                        format!("{} quantisation steps for {nbands} subbands", given.len()),
                    ));
                }
                for (b, &(eps, mu)) in given.iter().enumerate() {
                    let range = precision + gains[b];
                    if eps > 31 || mu > 2047 {
                        return Err(Error::invalid(
                            "encoder options",
                            "quantisation step out of range",
                        ));
                    }
                    steps.push((eps, mu));
                    exps.push(eps as u32);
                    delta.push(2f64.powi(range as i32 - eps as i32) * (1.0 + mu as f64 / 2048.0));
                }
            } else {
                for b in 0..nbands {
                    let (eps, mu, actual) =
                        step_bits(shaped(base / (norms[b] * qvis(b))), precision + gains[b]);
                    steps.push((eps, mu));
                    exps.push(eps as u32);
                    delta.push(actual);
                }
            }
            if opts.fix16 {
                let mu = steps.iter().map(|s| s.1).collect::<Vec<_>>();
                for (b, d) in delta.iter_mut().enumerate() {
                    *d /= 1.0 + mu[if e.derived { 0 } else { b }] as f64 / 2048.0;
                }
                steps.iter_mut().for_each(|s| s.1 = 0);
            }
            for b in 0..nbands {
                let need = bit_len((maxima[b] / delta[b]).floor() as u32);
                guard = guard.max((need + 1).saturating_sub(exps[b]));
            }
            if opts.fix16 && !e.derived {
                for b in 0..nbands {
                    while guard + exps[b] > 16 && exps[b] > 0 {
                        exps[b] -= 1;
                        steps[b].0 -= 1;
                        delta[b] *= 2.0;
                    }
                }
            }
            if guard > 7 || e.modes.ht() && exps.iter().any(|&x| guard + x > 32) {
                return Err(Error::invalid("encoder", "step size is too small"));
            }
        }
        let comp_weight = if !self.mct || c > 2 {
            1.0
        } else if reversible {
            [3.0, 11.0 / 16.0, 11.0 / 16.0][c]
        } else {
            [3.0, 3.2584, 2.4757][c]
        };
        let weights = (0..nbands)
            .map(|b| comp_weight * (norms[b] * delta[b] * vis[b]).powi(2))
            .collect();
        Ok(QuantInfo {
            key,
            component: c,
            quant: Quant {
                guard: guard as u8,
                style: if reversible {
                    0
                } else {
                    u8::from(e.trellis) << 3 | if e.derived { 1 } else { 2 }
                },
                steps,
            },
            delta,
            exps,
            weights,
        })
    }
}

fn quant_index(cache: &mut Vec<QuantInfo>, setup: &QuantSetup, e: &Eff, c: usize) -> Result<usize> {
    let key = e.quant_key();
    if let Some(i) = cache.iter().position(|q| q.key == key && q.component == c) {
        return Ok(i);
    }
    cache.push(setup.compute(e, c)?);
    Ok(cache.len() - 1)
}

fn band_maximum(samples: &Samples, background: Option<&[u8]>) -> f64 {
    const RUN: usize = 1 << 14;
    let keep = |k: usize, i: usize| background.is_none_or(|m| m[k * RUN + i] == 0);
    match samples {
        Samples::Int(d) => d
            .par_chunks(RUN)
            .enumerate()
            .map(|(k, run)| {
                run.iter()
                    .enumerate()
                    .filter(|&(i, _)| keep(k, i))
                    .fold(0, |m, (_, v)| m.max(v.unsigned_abs()))
            })
            .max()
            .unwrap_or(0) as f64,
        Samples::Short(d) => d
            .par_chunks(RUN)
            .enumerate()
            .map(|(k, run)| {
                run.iter()
                    .enumerate()
                    .filter(|&(i, _)| keep(k, i))
                    .fold(0, |m, (_, v)| m.max(v.unsigned_abs()))
            })
            .max()
            .unwrap_or(0) as f64,
        Samples::Long(d) => d
            .par_chunks(RUN)
            .enumerate()
            .map(|(k, run)| {
                run.iter()
                    .enumerate()
                    .filter(|&(i, _)| keep(k, i))
                    .fold(0, |m, (_, v)| m.max(v.unsigned_abs()))
            })
            .max()
            .unwrap_or(0) as f64,
        Samples::Float(d) => d
            .par_chunks(RUN)
            .enumerate()
            .map(|(k, run)| {
                run.iter()
                    .enumerate()
                    .filter(|&(i, _)| keep(k, i))
                    .fold(0f32, |m, (_, v)| m.max(v.abs()))
            })
            .reduce(|| 0.0, f32::max) as f64,
        _ => unreachable!("whole bands keep samples"),
    }
}

/// Precincts by tile, component, resolution and precinct, each with its bands' blocks across
/// and down.
type Layout = Vec<Vec<Vec<Vec<Vec<(usize, usize)>>>>>;

/// The tiles of a plan, their precincts' blocks taken in order from `blocks`.
#[allow(clippy::too_many_arguments)]
fn assemble(
    geo: Vec<TileGeo>,
    layout: Layout,
    tile_cods: Vec<Option<TileCod>>,
    effs: &[Vec<Eff>],
    siz: &Siz,
    cache: &[QuantInfo],
    tile_quant: &[Vec<usize>],
    opts: &Options,
    blocks: &mut dyn Iterator<Item = Block>,
) -> Vec<Tile> {
    let mut tiles = Vec::with_capacity(geo.len());
    for (t, (((rect, comps), tl), cod)) in geo.into_iter().zip(layout).zip(tile_cods).enumerate() {
        let mut components = Vec::with_capacity(comps.len());
        for ((c, (_, resolutions)), cl) in comps.into_iter().enumerate().zip(tl) {
            let precincts = cl
                .into_iter()
                .map(|rl| {
                    rl.into_iter()
                        .map(|pl| {
                            pl.into_iter()
                                .map(|(wide, high)| PrecinctBand {
                                    wide,
                                    high,
                                    blocks: (0..wide * high).map_while(|_| blocks.next()).collect(),
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
            let (coding, defined) = effs[t][c].coding();
            components.push(TileComponent {
                dx: siz.components[c].dx as u32,
                dy: siz.components[c].dy as u32,
                coding,
                defined,
                quant: cache[tile_quant[t][c]].quant.clone(),
                resolutions,
                precincts,
            });
        }
        tiles.push(Tile {
            rect,
            layers: opts.layers_for(t as u32),
            progression: opts.progression_for(t as u32),
            cod,
            poc: opts.poc_for(t as u32).map(<[PocEntry]>::to_vec),
            components,
        });
    }
    tiles
}

/// The code-blocks of `band` that precinct rectangle `pr` of it holds, as block columns
/// `x0..x1` and rows `y0..y1` of the band's block grid.
fn block_span(band: &geom::Band, pr: Rect) -> (i64, i64, i64, i64) {
    let (ax, ay) = (band.ax as i64, band.ay as i64);
    (
        (pr.x0 as i64 - ax) >> band.cb_w,
        (pr.y0 as i64 - ay) >> band.cb_h,
        -((ax - pr.x1 as i64) >> band.cb_w),
        -((ay - pr.y1 as i64) >> band.cb_h),
    )
}

impl Plan {
    fn new(image: &Image, rows: Option<&Rows>, opts: &Options) -> Result<Plan> {
        let ext = &opts.part2;
        let prepared = if ext.is_empty() {
            None
        } else {
            if opts.rsiz != 0 {
                return Err(Error::invalid(
                    "encoder options",
                    "profiles do not allow Part 2 extensions",
                ));
            }
            let levels = match ext.splits.len() {
                0 => opts.levels,
                n => n as u8,
            };
            Some(part2::prepare(image, ext, opts.reversible, levels)?)
        };
        let image = prepared.as_ref().map_or(image, |p| &p.image);
        let mut siz = validate(image, opts, rows.is_none())?;
        let samples: u64 = image
            .components
            .iter()
            .map(|c| c.width as u64 * c.height as u64)
            .sum();
        crate::reserve(samples * 8)?;
        let nc = siz.components.len();
        let tile_count = siz.tile_count() as u32;
        let effs: Vec<Vec<Eff>> = (0..tile_count)
            .map(|t| (0..nc).map(|c| opts.eff(Some(t), Some(c))).collect())
            .collect();
        let main_eff = opts.eff(None, None);
        let main_comp_eff: Vec<Eff> = (0..nc).map(|c| opts.eff(None, Some(c))).collect();
        for e in effs
            .iter()
            .flatten()
            .chain(&main_comp_eff)
            .chain(std::iter::once(&main_eff))
        {
            e.validate()?;
            if ext
                .kernel
                .as_ref()
                .is_some_and(|k| k.reversible != e.reversible)
            {
                return Err(Error::invalid(
                    "encoder options",
                    "the kernel must be reversible exactly when the coding is",
                ));
            }
        }
        // The levels that halve each direction, of every coding.
        let halvings = |e: &Eff| match e.splits.is_empty() {
            true => (u32::from(e.levels), u32::from(e.levels)),
            false => e.splits.iter().fold((0, 0), |(hx, hy), &s| {
                let (a, d) = geom::split_dirs(s);
                (hx + a, hy + d)
            }),
        };
        let effs_all = || {
            let all = effs.iter().flatten().chain(&main_comp_eff);
            all.chain(std::iter::once(&main_eff))
        };
        let codings = || effs_all().map(halvings);
        if effs_all().any(|e| e.style().ht()) {
            return Err(Error::Unsupported {
                what: "block coding",
                detail: "HTJ2K saving is part of PrimeJPEG Plus".into(),
            });
        }
        if let Some((x, y)) = ext.sso {
            let symmetric = match &ext.kernel {
                Some(atk) => Kernel::from_atk(atk).whole_sample().is_some(),
                None => true,
            };
            // Cells halve with each level that halves their direction, and must keep two samples
            // at the last.
            let small = codings().any(|(hx, hy)| u32::from(x) < hx || u32::from(y) < hy);
            if x > 15 || y > 15 || ext.detail_splits.is_some() || !symmetric || small {
                return Err(Error::invalid(
                    "encoder options",
                    "single sample overlap needs cells of at most 2^15 that keep two samples at the last level, no further splits of detail subbands, and a whole-sample symmetric kernel",
                ));
            }
        }
        if let Some((right, down)) = ext.tile_overlap {
            // Every tile starts and ends on samples that stay lowpass at every level (T.801 I-50,
            // I-51).
            let (hx, hy) = codings().fold((0, 0), |(a, b), (x, y)| (a.max(x), b.max(y)));
            let unit = |d: fn(&ComponentSiz) -> u8, h: u32| {
                siz.components
                    .iter()
                    .fold(1, |m, c| geom::lcm(m, u64::from(d(c))))
                    << h
            };
            let (ux, uy) = (unit(|c| c.dx, hx), unit(|c| c.dy, hy));
            let fits = |size: u32, origin: u32, unit: u64, after: bool| {
                u64::from(size) % unit == 0 && u64::from(origin) % unit == u64::from(!after)
            };
            if !fits(siz.tile_width, siz.tile_x0, ux, right)
                || !fits(siz.tile_height, siz.tile_y0, uy, down)
            {
                return Err(Error::invalid(
                    "encoder options",
                    format!(
                        "overlapping tiles need sizes that are multiples of {ux} by {uy}, and an origin at such a multiple, plus one where tiles reach left or up"
                    ),
                ));
            }
        }
        if ext.trellis && (opts.roi.is_some() || effs_all().any(|e| e.reversible || e.style().ht()))
        {
            return Err(Error::invalid(
                "encoder options",
                "trellis coded quantisation needs irreversible coding with the classic block coder and no region of interest",
            ));
        }
        let deep = effs.iter().any(|e| {
            e.iter()
                .enumerate()
                .any(|(c, e)| e.reversible && deep(&siz, c))
        });
        if deep && opts.roi.is_some() {
            return Err(Error::invalid(
                "encoder options",
                "a region of interest on reversible components of 30 bits or more",
            ));
        }
        if (!ext.splits.is_empty() || ext.detail_splits.is_some()) && opts.roi.is_some() {
            return Err(Error::invalid(
                "encoder options",
                "a region of interest needs every level split both ways",
            ));
        }
        let same3 = nc >= 3
            && siz.components[1..3]
                .iter()
                .all(|c| c.dx == siz.components[0].dx && c.dy == siz.components[0].dy);
        let same_transform = same3
            && effs
                .iter()
                .chain(std::iter::once(&main_comp_eff))
                .all(|e| e[1].reversible == e[0].reversible && e[2].reversible == e[0].reversible);
        let mct = match opts.mct {
            Some(true) if ext.mct.is_some() => {
                return Err(Error::invalid(
                    "encoder options",
                    "the colour transform does not combine with a Part 2 component transform",
                ));
            }
            _ if ext.mct.is_some() => false,
            Some(true) if !same_transform => {
                return Err(Error::invalid(
                    "encoder options",
                    "the colour transform needs three equally sampled components with the same wavelet",
                ));
            }
            Some(m) => m,
            None => same_transform,
        };
        if effs.iter().flatten().any(|e| e.style().ht()) {
            siz.rsiz |= 0x4000;
        }
        if prepared.is_some() {
            siz.rsiz |= ext.rsiz();
        }
        if opts.anchor != (false, false) {
            siz.rsiz |= 0x8000;
        }
        let floats = prepared
            .as_ref()
            .map_or_else(|| vec![false; nc], |p| p.floats.clone());
        let kernel = ext.kernel.as_ref().map(Kernel::from_atk);
        let src = Source {
            image,
            floats: &floats,
            kernel: match &kernel {
                Some(Kernel::Lifting(l)) => Some(l),
                _ => None,
            },
        };
        let last = *opts.layers.last().expect("validated");
        let ht = effs.iter().flatten().any(|e| e.style().ht());
        let sets: Option<u32> = None;
        let rated = opts.max_bytes.is_some() || opts.layers.iter().any(|l| *l != Layer::All);
        let stop = rated.then_some(0.0);
        let open = opts
            .layers
            .iter()
            .any(|l| matches!(l, Layer::All | Layer::Fraction(_) | Layer::Psnr(_)));
        let all_ht = effs.iter().flatten().all(|e| e.style().ht());
        // Deep components are coded from whole tiles, which hold their 64-bit coefficients.
        let streamed = prepared.is_none()
            && !deep
            && opts.roi.is_none()
            && opts.anchor == (false, false)
            && (sets.is_none() || all_ht);
        let (geo, data): (Vec<TileGeo>, Vec<Vec<Vec<BandData>>>) = if streamed {
            let geo = (0..tile_count)
                .map(|t| {
                    let rect = geom::tile_rect(&siz, t);
                    let comps = (0..nc)
                        .map(|c| {
                            let cs = &siz.components[c];
                            let tcr = geom::tile_component_rect(rect, cs.dx, cs.dy);
                            (tcr, effs[t as usize][c].resolutions(tcr))
                        })
                        .collect();
                    (rect, comps)
                })
                .collect();
            (geo, Vec::new())
        } else {
            (0..tile_count)
                .into_par_iter()
                .map(|t| tile_bands(&src, &siz, &effs[t as usize], mct, opts.roi.as_ref(), t))
                .map(|(rect, comps)| {
                    let (geo, data) = comps.into_iter().map(|(r, res, b)| ((r, res), b)).unzip();
                    ((rect, geo), data)
                })
                .unzip()
        };
        let maxima: Vec<Vec<Vec<f64>>> = if streamed {
            geo.iter()
                .map(|(_, comps)| {
                    comps
                        .iter()
                        .map(|(_, res)| vec![0.0; res.iter().map(|r| r.bands.len()).sum()])
                        .collect()
                })
                .collect()
        } else {
            data.par_iter()
                .map(|comps| {
                    comps
                        .par_iter()
                        .map(|bands| {
                            bands
                                .par_iter()
                                .map(|b| band_maximum(&b.samples, None))
                                .collect()
                        })
                        .collect()
                })
                .collect()
        };
        let quantise = |maxima: &[Vec<Vec<f64>>]| -> Result<Quants> {
            let setup = QuantSetup {
                siz: &siz,
                opts,
                mct,
                effs: &effs,
                maxima,
            };
            let mut cache = Vec::new();
            let mut tile_quant = Vec::with_capacity(tile_count as usize);
            for e in &effs {
                let mut row = Vec::with_capacity(nc);
                for (c, ec) in e.iter().enumerate() {
                    row.push(quant_index(&mut cache, &setup, ec, c)?);
                }
                tile_quant.push(row);
            }
            let mut main_quant = Vec::with_capacity(nc);
            for (c, e) in main_comp_eff.iter().enumerate() {
                let i = quant_index(&mut cache, &setup, e, c)?;
                main_quant.push(cache[i].quant.clone());
            }
            let mut tile_cods = Vec::with_capacity(tile_count as usize);
            for t in 0..tile_count {
                tile_cods.push(if opts.tile_has_cod(t) {
                    let e = opts.eff(Some(t), None);
                    e.validate()?;
                    let i = quant_index(&mut cache, &setup, &e, 0)?;
                    let (coding, defined) = e.coding();
                    Some(TileCod {
                        coding,
                        defined,
                        quant: cache[i].quant.clone(),
                    })
                } else {
                    None
                });
            }
            Ok((cache, tile_quant, main_quant, tile_cods))
        };
        let (mut cache, mut tile_quant, mut main_quant, mut tile_cods) = quantise(&maxima)?;

        let mut roi = vec![0u8; nc];
        if opts.roi.as_ref().is_some_and(|r| r.weight.is_none()) {
            for (t, comps) in data.iter().enumerate() {
                for (c, bands) in comps.iter().enumerate() {
                    let q = &cache[tile_quant[t][c]];
                    for b in bands {
                        if b.mask.is_none() {
                            continue;
                        }
                        let m = band_maximum(&b.samples, b.mask.as_deref());
                        let need = bit_len((m / q.delta[b.index]).floor() as u32);
                        roi[c] = roi[c].max(need as u8 + 1);
                    }
                }
            }
            let least = opts.roi.as_ref().map_or(0, |r| r.shift);
            for s in roi.iter_mut().filter(|s| **s > 0) {
                *s = (*s).max(least);
            }
            for (t, row) in tile_quant.iter().enumerate() {
                for (c, &qi) in row.iter().enumerate() {
                    let q = &cache[qi];
                    let top = q.exps.iter().max().copied().unwrap_or(0) + q.quant.guard as u32 - 1;
                    if roi[c] > 0 && top + roi[c] as u32 > 31 {
                        return Err(Error::invalid(
                            "encoder options",
                            format!(
                                "the region shift of {} in component {c}, tile {t} needs more than 31 bit-planes",
                                roi[c]
                            ),
                        ));
                    }
                }
            }
        }

        let specs: Vec<Vec<Vec<Spec>>> = (0..tile_count as usize)
            .map(|t| {
                (0..nc)
                    .map(|c| {
                        let q = &cache[tile_quant[t][c]];
                        let style = effs[t][c].style();
                        (0..q.delta.len())
                            .map(|index| {
                                let weight = q.weights[index];
                                let stop = match last {
                                    Layer::Slope(s) if streamed && !open && !ht => {
                                        Some(s / (MARGIN * weight))
                                    }
                                    _ => stop,
                                };
                                Spec {
                                    delta: q.delta[index],
                                    weight,
                                    region: opts.roi.as_ref().and_then(|r| r.weight).unwrap_or(1.0),
                                    masking: opts.masking,
                                    shift: roi[c] as u32,
                                    style,
                                    first: effs[t][c].coding().0.bypass_start(),
                                    stop,
                                    trellis: effs[t][c].trellis && !effs[t][c].reversible,
                                }
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let mut cells = Vec::new();
        let mut layout = Vec::new();
        for (t, (_, comps)) in geo.iter().enumerate() {
            let mut tl = Vec::new();
            for (c, (_, resolutions)) in comps.iter().enumerate() {
                let mut cl = Vec::new();
                for res in resolutions {
                    let mut rl = Vec::new();
                    for p in 0..res.precinct_count() {
                        let mut pl = Vec::new();
                        for band in &res.bands {
                            let pr = res.precinct_in_band(p, band);
                            if pr.is_empty() {
                                pl.push((0, 0));
                                continue;
                            }
                            let (bx0, by0, bx1, by1) = block_span(band, pr);
                            let (ax, ay) = (band.ax as i64, band.ay as i64);
                            let edge = |k: i64, cb: u32, a: i64, lo: u32, hi: u32| {
                                ((k << cb) + a).clamp(lo as i64, hi as i64) as u32
                            };
                            for j in by0..by1 {
                                for i in bx0..bx1 {
                                    cells.push(Cell {
                                        t: t as u32,
                                        c: c as u16,
                                        index: band.index as u16,
                                        rect: Rect {
                                            x0: edge(i, band.cb_w, ax, pr.x0, pr.x1),
                                            y0: edge(j, band.cb_h, ay, pr.y0, pr.y1),
                                            x1: edge(i + 1, band.cb_w, ax, pr.x0, pr.x1),
                                            y1: edge(j + 1, band.cb_h, ay, pr.y0, pr.y1),
                                        },
                                    });
                                }
                            }
                            pl.push(((bx1 - bx0) as usize, (by1 - by0) as usize));
                        }
                        rl.push(pl);
                    }
                    cl.push(rl);
                }
                tl.push(cl);
            }
            layout.push(tl);
        }
        let input = Streamed {
            image,
            rows,
            siz: &siz,
            effs: &effs,
            mct,
            geo: &geo,
            specs: &specs,
            cells: &cells,
        };
        let deeper = if opts.resolution_caps.is_empty() && opts.scoped_caps.is_empty() {
            1
        } else {
            2
        };
        let rate = match last {
            Layer::Bytes(b) if !open => Some((b * deeper) as f64),
            _ => None,
        };
        // A running slope fits the picture as its rows come in; tiles of other content after
        // one another do not settle it, and a few blocks never do.
        let one_pass = !opts.repeatable && geo.len() == 1 && cells.len() >= FEW_BLOCKS;
        let coded = match (streamed, rate, sets) {
            (true, Some(target), None) if one_pass => {
                // Classic blocks are coded once, each cut where its census meets the running slope
                // brought down by `REACH`, so that the slope the target settles at finds the passes
                // it keeps coded.
                let area = cells
                    .iter()
                    .map(|c| c.rect.width() as f64 * c.rect.height() as f64)
                    .sum();
                let gate = Gate::new(target, area, TRAIL);
                let kept = Kept {
                    gate: Some(&gate),
                    ..Kept::default()
                };
                let (coded, maxima) = stream_code(&input, &kept, |_, jobs| {
                    let l: Vec<f64> = jobs
                        .iter()
                        .map(|j| j.mark.map_or(0.0, |m| m.lambda))
                        .collect();
                    code_gated(&gate, jobs, REACH)
                        .into_iter()
                        .zip(l)
                        .collect::<Vec<_>>()
                })?;
                gate.finish();
                // Blocks cut at a slope well above the one the target settled at are coded again, cut
                // where their census meets that slope, where they cover enough of the picture to
                // matter; wherever every pass fits the target they are coded whole. The final
                // allocation then cuts them where it cuts the rest.
                let lambda = gate.lambda();
                let area = |c: &Cell| c.rect.width() as f64 * c.rect.height() as f64;
                let short: Vec<bool> = coded
                    .iter()
                    .map(|(b, l)| {
                        b.coded.truncated() && (lambda == 0.0 || l / REACH > 2.0 * lambda)
                    })
                    .collect();
                let cut: f64 = cells
                    .iter()
                    .zip(&short)
                    .filter(|s| *s.1)
                    .map(|s| area(s.0))
                    .sum();
                let again = lambda == 0.0 || cut > SHORT * cells.iter().map(area).sum::<f64>();
                let short: Vec<bool> = short.into_iter().map(|s| s && again).collect();
                let mut coded: Vec<Block> = coded.into_iter().map(|(b, _)| b).collect();
                let maxima = match short.contains(&true) {
                    true => {
                        let scale = gate.scale();
                        let (again, maxima) = stream_code(
                            &input,
                            &Kept::default(),
                            each(|k, mut j| {
                                short[k].then(|| {
                                    if lambda > 0.0 {
                                        let census = with_src(&j, census::block);
                                        j.limit = Gate::cut(&census, j.weight, lambda, &scale);
                                        j.stop = Some(lambda / j.weight);
                                    }
                                    code_block(&j)
                                })
                            }),
                        )?;
                        for (b, a) in coded.iter_mut().zip(again) {
                            if let Some(a) = a {
                                *b = a;
                            }
                        }
                        maxima
                    }
                    false => maxima,
                };
                (cache, tile_quant, main_quant, tile_cods) = quantise(&maxima)?;
                coded
            }
            (true, Some(target), None) => {
                // The first block of every band and one in `probe` of the rest are coded whole,
                // for the slope the target settles at. Under `FEW_BLOCKS` every block is, as too
                // few would be left to tell it from; above, at least one in `PACED`, so a picture
                // of some hundreds of blocks is not coded whole for it.
                let probe = match cells.len() < FEW_BLOCKS {
                    true => 1,
                    false => (cells.len() / 256).clamp(PACED, 64),
                };
                let area = |c: &Cell| c.rect.width() as f64 * c.rect.height() as f64;
                let group = |c: &Cell| (c.c as u64) << 16 | c.index as u64;
                let mut seen = std::collections::HashSet::new();
                let lead: Vec<bool> = cells.iter().map(|c| seen.insert(group(c))).collect();
                let pace = Pace::new(target, cells.iter().map(area).sum());
                let mut kept = Kept {
                    on: opts.keep_strips,
                    pace: Some(&pace),
                    ..Kept::default()
                };
                // Blocks are coded whole while the pace holds, and sampled from where it is lost.
                let (mut full, mut maxima) =
                    stream_code(&input, &kept, |ks: &[usize], jobs: Vec<Job>| {
                        let mut out = Vec::with_capacity(ks.len());
                        let (mut slots, mut todo) = (Vec::new(), Vec::new());
                        for (&k, j) in ks.iter().zip(jobs) {
                            if let Some(b) = pace.take(k) {
                                out.push(Some(b));
                            } else if j.whole {
                                slots.push(out.len());
                                todo.push(j);
                                out.push(None);
                            } else {
                                let sampled = lead[k] || k.is_multiple_of(probe);
                                out.push(sampled.then(|| code_block(&j)));
                            }
                        }
                        for (s, b) in slots.into_iter().zip(code_batch(&todo)) {
                            out[s] = Some(b);
                        }
                        out
                    })?;
                kept.pace = None;
                // The rest are coded until their slope falls `SPARE` below the sampled one.
                let mut lambda = {
                    let sample = cells.iter().zip(&full);
                    sampled_slope(sample.map(|(c, b)| (group(c), area(c), b.as_ref())), target)
                };
                let mut reach = SPARE;
                let mut left: Vec<bool> = full.iter().map(Option::is_none).collect();
                while left.contains(&true) {
                    let (rest, m) = stream_code(&input, &kept, |ks: &[usize], jobs: Vec<Job>| {
                        let mut out: Vec<Option<Block>> = ks.iter().map(|_| None).collect();
                        let (mut slots, mut todo) = (Vec::new(), Vec::new());
                        for (i, (&k, mut j)) in ks.iter().zip(jobs).enumerate() {
                            if left[k] {
                                j.stop = Some(lambda / (reach * j.weight));
                                slots.push(i);
                                todo.push(j);
                            }
                        }
                        for (s, b) in slots.into_iter().zip(code_batch(&todo)) {
                            out[s] = Some(b);
                        }
                        out
                    })?;
                    maxima = m;
                    for (f, b) in full.iter_mut().zip(rest) {
                        *f = b.or(f.take());
                    }
                    let exact = {
                        let steps = full.iter().flatten().flat_map(hull_steps);
                        slope_for(steps, target)
                    };
                    // Blocks cut short are coded once more where they cover enough of the picture
                    // to matter.
                    let cut: Vec<bool> = full
                        .iter()
                        .zip(&left)
                        .map(|(b, l)| *l && b.as_ref().is_some_and(|b| short(b, exact)))
                        .collect();
                    let share = |of: &[bool]| -> f64 {
                        let picked = cells.iter().zip(of).filter(|c| *c.1);
                        picked.map(|c| area(c.0)).sum()
                    };
                    let again =
                        reach == SPARE && share(&cut) > SHORT * cells.iter().map(area).sum::<f64>();
                    left = cut.into_iter().map(|c| c && again).collect();
                    (lambda, reach) = (exact, MARGIN);
                }
                (cache, tile_quant, main_quant, tile_cods) = quantise(&maxima)?;
                full.into_iter().map(|b| b.expect("coded")).collect()
            }
            (true, ..) => {
                let here = || stream_code(&input, &Kept::default(), |_, jobs| code_batch(&jobs));
                let (coded, maxima) = here()?;
                (cache, tile_quant, main_quant, tile_cods) = quantise(&maxima)?;
                coded
            }
            (false, ..) => {
                let mut jobs: Vec<Job> = cells
                    .iter()
                    .map(|cell| cell.job(&data[cell.t()][cell.c()][cell.index()], &specs))
                    .collect();
                let mut layers = opts.layers.clone();
                if let Some(Layer::Bytes(b)) = layers.last_mut() {
                    *b *= deeper;
                }
                code(&mut jobs, &layers)
            }
        };
        drop(data);
        let mut coded = coded.into_iter().zip(cells).map(|(mut b, cell)| {
            let q = &cache[tile_quant[cell.t()][cell.c()]];
            let mb = q.quant.guard as u32 + q.exps[cell.index()] - 1 + roi[cell.c()] as u32;
            assert!(
                b.coded.planes <= mb,
                "magnitude exceeds the signalled bit-planes"
            );
            b.zero = mb - b.coded.planes;
            b
        });

        let tiles = assemble(
            geo,
            layout,
            tile_cods,
            &effs,
            &siz,
            &cache,
            &tile_quant,
            opts,
            &mut coded,
        );
        Ok(Plan {
            siz,
            mct,
            part2: prepared.map(|p| (p.segments, ext.mct.is_some())),
            detail: ext.detail_splits.is_some(),
            main_cod: main_eff.coding(),
            main_comp: main_comp_eff.iter().map(Eff::coding).collect(),
            main_quant,
            roi,
            tiles,
            first_tile: 0,
        })
    }

    fn ht_used(&self) -> bool {
        self.tiles
            .iter()
            .flat_map(|t| &t.components)
            .any(|c| c.coding.block_style.ht())
    }

    /// The blocks of the plan.
    fn blocks_mut(&mut self) -> impl Iterator<Item = &mut Block> {
        self.tiles.iter_mut().flat_map(move |t| {
            t.components.iter_mut().flat_map(move |c| {
                let precincts = c.precincts.iter_mut();
                precincts
                    .flatten()
                    .flat_map(|bands| bands.iter_mut().flat_map(|b| b.blocks.iter_mut()))
            })
        })
    }

    /// Rate control within the resolution caps: blocks a cap holds back keep only the passes
    /// that fit, and the bytes freed go to the other blocks.
    fn settle(&mut self, opts: &Options, image: &Image) -> Result<()> {
        let scopes: Vec<(Option<u32>, Option<usize>, &[u64])> =
            std::iter::once((None, None, opts.resolution_caps.as_slice()))
                .chain(
                    opts.scoped_caps
                        .iter()
                        .map(|(t, c, v)| (*t, *c, v.as_slice())),
                )
                .collect();
        let rounds = scopes.iter().map(|s| s.2.len()).sum::<usize>();
        for _ in 0..=rounds {
            self.rate_control(opts, image)?;
            let mut held = false;
            for &(t, c, caps) in &scopes {
                held |= self.cap_resolutions(caps, t, c, &opts.agg_caps);
            }
            if !held {
                break;
            }
        }
        Ok(())
    }

    /// Cuts the blocks of resolutions 0 to `r` at the steepest common slope that keeps their
    /// bytes within `caps[r]`, and drops the passes beyond from their hulls; true when a cap
    /// held.
    fn cap_resolutions(
        &mut self,
        caps: &[u64],
        tile: Option<u32>,
        component: Option<usize>,
        agg: &[(usize, Vec<usize>)],
    ) -> bool {
        let mut held = false;
        for (r, &cap) in caps.iter().enumerate() {
            // The component whose cap component `c` counts in at this resolution.
            let into = |c: usize| {
                agg.iter()
                    .find(|a| a.0 == c)
                    .and_then(|a| a.1.get(r).or(a.1.last()))
                    .copied()
                    .unwrap_or(c)
            };
            let mut blocks: Vec<&mut Block> = self
                .tiles
                .iter_mut()
                .enumerate()
                .filter(|(t, _)| tile.is_none_or(|k| k as usize == *t))
                .flat_map(|(_, t)| t.components.iter_mut().enumerate())
                .filter(|(c, _)| component.is_none_or(|k| k == into(*c)))
                .map(|(_, c)| c)
                .flat_map(|c| c.precincts.iter_mut().take(r + 1).flatten().flatten())
                .flat_map(|p| p.blocks.iter_mut())
                .collect();
            let bytes = |b: &Block, k: u32| pass_rate(&b.coded, k as usize, b.ht) as u64;
            let last = |b: &Block| b.cuts.last().copied().unwrap_or(0);
            let size = |lambda: f64| -> u64 {
                blocks
                    .iter()
                    .map(|b| bytes(b, cut_at(b, lambda).min(last(b))))
                    .sum()
            };
            if blocks.iter().map(|b| bytes(b, last(b))).sum::<u64>() <= cap {
                continue;
            }
            held = true;
            let mut slopes: Vec<f64> = blocks
                .iter()
                .flat_map(|b| b.hull.iter().map(|h| h.1))
                .collect();
            slopes.sort_by(|a, b| b.total_cmp(a));
            slopes.dedup();
            let fit = slopes.partition_point(|&l| size(l) <= cap);
            for b in blocks.iter_mut() {
                let keep = match fit {
                    0 => 0,
                    _ => cut_at(b, slopes[fit - 1]),
                };
                for c in b.cuts.iter_mut() {
                    *c = (*c).min(keep);
                }
                b.hull.retain(|h| h.0 <= keep);
            }
        }
        held
    }

    fn fix_planes(&mut self, planes: &[Vec<[u8; 3]>], from_depth: bool) {
        let depths: Vec<i64> = self
            .siz
            .components
            .iter()
            .map(|c| c.precision.into())
            .collect();
        let comps = self
            .tiles
            .iter_mut()
            .flat_map(|t| t.components.iter_mut().zip(&depths));
        for (c, &depth) in comps {
            for (r, rl) in c.precincts.iter_mut().enumerate() {
                for (k, band) in rl.iter_mut().flat_map(|p| p.iter_mut().enumerate()) {
                    for b in &mut band.blocks {
                        let passes = b.coded.passes.len() as u32;
                        // Planes from the count's origin down to the block's first.
                        let lead = match from_depth {
                            true => depth - i64::from(b.coded.planes),
                            false => i64::from(b.zero),
                        };
                        let mut cut = 0;
                        b.cuts = planes
                            .iter()
                            .map(|l| {
                                let v = l.get(r).or(l.last()).map_or(0, |e| e[k.min(2)]);
                                let taken = (i64::from(v) - lead).clamp(0, u32::MAX as i64 / 3);
                                if taken > 0 {
                                    cut = cut.max((3 * taken as u32 - 2).min(passes));
                                }
                                cut
                            })
                            .collect();
                    }
                }
            }
        }
    }

    fn set_layer(&mut self, layer: usize, layers: usize, cut: impl Fn(&Block) -> u32) {
        for b in self.blocks_mut() {
            let prev = if layer == 0 { 0 } else { b.cuts[layer - 1] };
            let v = cut(b).max(prev);
            b.cuts.truncate(layer);
            b.cuts.resize(layers, v);
        }
    }

    fn keep_one_ht_set(&mut self) {
        for b in self.blocks_mut() {
            if !b.ht {
                continue;
            }
            let last = b.cuts.last().copied().unwrap_or(0) as usize;
            b.hull = if last == 0 {
                Vec::new()
            } else {
                let bytes = pass_rate(&b.coded, last, true).max(1) as f64;
                vec![(
                    last as u32,
                    b.coded.passes[last - 1].dist * b.weight / bytes,
                )]
            };
        }
    }

    fn psnr_slope(
        &mut self,
        opts: &Options,
        image: &Image,
        l: usize,
        db: f64,
        slopes: &[f64],
    ) -> Result<f64> {
        let layers = opts.layers.len();
        let n = slopes.len();
        let lambda = |i: usize| slopes.get(i).copied().unwrap_or(f64::NEG_INFINITY);
        let peak = image
            .components
            .iter()
            .map(|c| ((1u64 << c.precision) - 1) as f64)
            .fold(0.0, f64::max);
        let samples: usize = image.components.iter().map(|c| c.data.len()).sum();
        let budget = samples as f64 * peak * peak / 10f64.powf(db / 10.0);
        let mut estimate = |i: usize| -> f64 {
            let lam = lambda(i);
            self.blocks_mut()
                .map(|b| {
                    let d = |k: u32| {
                        k.checked_sub(1)
                            .map_or(0.0, |k| b.coded.passes[k as usize].dist)
                    };
                    b.weight * (d(b.coded.passes.len() as u32) - d(cut_at(b, lam)))
                })
                .sum()
        };
        let (mut lo, mut guess) = (0, n);
        while lo < guess {
            let mid = (lo + guess) / 2;
            if estimate(mid) <= budget {
                guess = mid;
            } else {
                lo = mid + 1;
            }
        }
        let view = View {
            layers: Some(l as u16 + 1),
            ..View::default()
        };
        let mut score = |i: usize| -> Result<f64> {
            self.set_layer(l, layers, |b| cut_at(b, lambda(i)));
            let cs = self.write(opts)?;
            let out = Document::parse(&cs)?.decode_view(&cs, &view)?;
            Ok(psnr(image, &out, peak))
        };
        let enough = |p: f64| p <= db * (1.0 + opts.rate_tolerance);
        let (mut lo, mut probe, mut step) = (0, guess, 1);
        let mut hi = loop {
            let p = score(probe)?;
            if p >= db {
                if enough(p) {
                    return Ok(lambda(probe));
                }
                break probe;
            }
            if probe == n {
                return Ok(lambda(n));
            }
            lo = probe + 1;
            probe = (probe + step).min(n);
            step *= 2;
        };
        step = 1;
        while lo < hi {
            let p = hi.saturating_sub(step).max(lo);
            let s = score(p)?;
            if s < db {
                lo = p + 1;
                break;
            }
            hi = p;
            if enough(s) {
                return Ok(lambda(hi));
            }
            step *= 2;
        }
        while lo < hi {
            let mid = (lo + hi) / 2;
            let s = score(mid)?;
            if s >= db {
                hi = mid;
                if enough(s) {
                    break;
                }
            } else {
                lo = mid + 1;
            }
        }
        Ok(lambda(hi))
    }

    fn rate_control(&mut self, opts: &Options, image: &Image) -> Result<()> {
        let layers = opts.layers.len();
        let all = |b: &Block| b.coded.passes.len() as u32;
        let at = |lambda: f64| move |b: &Block| cut_at(b, lambda);
        let raw = raw_bytes(image);
        let full = if opts.layers.iter().any(|l| matches!(l, Layer::Fraction(_))) {
            self.set_layer(0, layers, all);
            self.size(opts)? as f64
        } else {
            0.0
        };
        let mut slopes: Vec<f64> = self
            .blocks_mut()
            .flat_map(|b| b.hull.iter().map(|h| h.1).collect::<Vec<_>>())
            .collect();
        slopes.sort_by(|a, b| b.total_cmp(a));
        slopes.dedup();
        // While layer l is sized the later ones are empty, yet their packets (with any SOP, EPH
        // and PLT bytes) are still written; a layer's target leaves them out.
        let empty = if layers > 1
            && opts
                .layers
                .iter()
                .any(|l| matches!(l, Layer::Bytes(_) | Layer::Ratio(_)))
        {
            self.set_layer(0, layers, |_| 0);
            let one = Options {
                layers: vec![Layer::All],
                ..opts.clone()
            };
            (self.size(opts)? as f64 - self.size(&one)? as f64) / (layers - 1) as f64
        } else {
            0.0
        };
        let interpolate = opts.layers.contains(&Layer::Interpolated);
        let mut lambdas = vec![f64::NAN; layers];
        for run in 0..if interpolate { 2 } else { 1 } {
            let mut prev = f64::INFINITY;
            for (l, layer) in opts.layers.iter().enumerate() {
                let target = match *layer {
                    Layer::All => {
                        self.set_layer(l, layers, all);
                        prev = f64::NEG_INFINITY;
                        lambdas[l] = prev;
                        continue;
                    }
                    Layer::Slope(s) => {
                        let s = s.min(prev);
                        self.set_layer(l, layers, at(s));
                        prev = s;
                        lambdas[l] = s;
                        continue;
                    }
                    Layer::Interpolated => {
                        let i0 = (0..l)
                            .rev()
                            .find(|&i| opts.layers[i] != Layer::Interpolated)
                            .expect("validated");
                        let i1 = (l + 1..layers)
                            .find(|&i| opts.layers[i] != Layer::Interpolated)
                            .expect("validated");
                        let (a, b) = (lambdas[i0], lambdas[i1]);
                        let s = if run > 0 && a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 {
                            let f = (l - i0) as f64 / (i1 - i0) as f64;
                            (a.ln() + f * (b.ln() - a.ln())).exp().min(prev)
                        } else {
                            prev
                        };
                        if s.is_finite() {
                            self.set_layer(l, layers, at(s));
                        } else {
                            self.set_layer(l, layers, |_| 0);
                        }
                        prev = s;
                        continue;
                    }
                    Layer::Psnr(db) => {
                        let first = slopes.partition_point(|&s| s > prev);
                        let s = self.psnr_slope(opts, image, l, db, &slopes[first..])?;
                        self.set_layer(l, layers, at(s));
                        prev = s;
                        lambdas[l] = s;
                        continue;
                    }
                    Layer::Bytes(b) => b as f64,
                    Layer::Fraction(f) => f * full,
                    Layer::Ratio(r) => raw / r,
                };
                let first = slopes.partition_point(|&s| s > prev);
                let floor = target * (1.0 - opts.rate_tolerance);
                let lo =
                    self.cut_slope(opts, (l, layers), &slopes, (first, target, floor), empty)?;
                let lambda = if lo == first { prev } else { slopes[lo - 1] };
                if lambda.is_finite() {
                    self.set_layer(l, layers, at(lambda));
                } else {
                    self.set_layer(l, layers, |_| 0);
                }
                prev = lambda;
                lambdas[l] = lambda;
            }
        }
        Ok(())
    }
}

impl Plan {
    /// The first of `slopes` from `first` on whose cut makes layer `l` of `layers` larger than
    /// `target`, or one whose cut is no smaller than `floor` and no larger than `target`.
    /// Exact sizes write every packet header; block bytes alone are cheap, so a search on them
    /// with the headers' share taken from one exact size puts the answer within a few slopes,
    /// and the exact search widens from there.
    fn cut_slope(
        &mut self,
        opts: &Options,
        (l, layers): (usize, usize),
        slopes: &[f64],
        (first, target, floor): (usize, f64, f64),
        empty: f64,
    ) -> Result<usize> {
        let n = slopes.len();
        let data = |plan: &mut Plan, k: usize| -> f64 {
            plan.blocks_mut()
                .map(|b| {
                    let prev = if l == 0 { 0 } else { b.cuts[l - 1] };
                    pass_rate(&b.coded, cut_at(b, slopes[k]).max(prev) as usize, b.ht) as f64
                })
                .sum()
        };
        // The first slope in `lo..hi` at which `over` holds, `hi` if none; `over` grows with
        // the slope's index.
        fn search(mut lo: usize, mut hi: usize, mut over: impl FnMut(usize) -> bool) -> usize {
            while lo < hi {
                let mid = (lo + hi) / 2;
                if over(mid) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            lo
        }
        let exact = |plan: &mut Plan, k: usize| -> Result<f64> {
            plan.set_layer(l, layers, |b| cut_at(b, slopes[k]));
            Ok(plan.size(opts)? as f64 - empty * (layers - 1 - l) as f64)
        };
        if first == n {
            return Ok(n);
        }
        let guess = search(first, n, |k| data(self, k) > target);
        let probe = guess.saturating_sub(1).max(first);
        let size = exact(self, probe)?;
        if size <= target && size >= floor {
            return Ok(probe + 1);
        }
        let headers = size - data(self, probe);
        let guess = search(first, n, |k| data(self, k) + headers > target);
        // Exact sizes from the guess outward, a step twice as long each time, until the
        // answer is bracketed; then halving. `Err(k)` is an answer found early.
        let over = |plan: &mut Plan, k: usize| -> Result<std::result::Result<bool, usize>> {
            let size = exact(plan, k)?;
            Ok(match size <= target && size >= floor {
                true => Err(k + 1),
                false => Ok(size > target),
            })
        };
        let at = guess.min(n - 1);
        let (mut lo, mut hi) = (first, n);
        let mut step = 1;
        match over(self, at)? {
            Err(k) => return Ok(k),
            Ok(true) => {
                hi = at;
                while hi > lo {
                    let k = hi.saturating_sub(step).max(lo);
                    match over(self, k)? {
                        Err(k) => return Ok(k),
                        Ok(true) => hi = k,
                        Ok(false) => {
                            lo = k + 1;
                            break;
                        }
                    }
                    step *= 2;
                }
            }
            Ok(false) => {
                lo = at + 1;
                while lo < hi {
                    let k = (lo + step - 1).min(hi - 1);
                    match over(self, k)? {
                        Err(k) => return Ok(k),
                        Ok(true) => {
                            hi = k;
                            break;
                        }
                        Ok(false) => lo = k + 1,
                    }
                    step *= 2;
                }
            }
        }
        while lo < hi {
            let mid = (lo + hi) / 2;
            match over(self, mid)? {
                Err(k) => return Ok(k),
                Ok(true) => hi = mid,
                Ok(false) => lo = mid + 1,
            }
        }
        Ok(lo)
    }
}

fn raw_bytes(image: &Image) -> f64 {
    image
        .components
        .iter()
        .map(|c| c.width as f64 * c.height as f64 * c.precision as f64 / 8.0)
        .sum()
}

fn cut_at(b: &Block, lambda: f64) -> u32 {
    b.hull
        .iter()
        .take_while(|(_, s)| *s >= lambda)
        .last()
        .map_or(0, |(p, _)| *p)
}

fn psnr(a: &Image, b: &Image, peak: f64) -> f64 {
    let (se, n) = a
        .components
        .iter()
        .zip(&b.components)
        .fold((0f64, 0usize), |(se, n), (x, y)| {
            let e: f64 = x
                .data
                .iter()
                .zip(&y.data)
                .map(|(&p, &q)| (p as f64 - q as f64).powi(2))
                .sum();
            (se + e, n + x.data.len())
        });
    if se == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (peak * peak * n as f64 / se).log10()
}

fn reduce_depth(image: &Image, bits: u8) -> Image {
    let components = image
        .components
        .iter()
        .map(|c| {
            if c.precision <= bits {
                return c.clone();
            }
            let s = c.precision - bits;
            let (lo, hi) = if c.signed {
                (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
            } else {
                (0, (1i64 << bits) - 1)
            };
            let data = c
                .data
                .par_iter()
                .map(|&v| ((v as i64 + (1 << (s - 1))) >> s).clamp(lo, hi) as i32)
                .collect();
            crate::decode::Component {
                precision: bits,
                data,
                ..*c
            }
        })
        .collect();
    Image { components }
}

fn plan(image: &Image, rows: Option<&Rows>, opts: &Options) -> Result<(Plan, Options)> {
    let reduced = match opts.target_bits {
        Some(0) => return Err(Error::invalid("encoder options", "zero target bits")),
        Some(b) => Some(reduce_depth(image, b)),
        None => None,
    };
    let image = reduced.as_ref().unwrap_or(image);
    // A byte target the default step cannot fill is left short, as the usual coders leave it.
    let (mut plan, o) = (Plan::new(image, rows, opts)?, opts.clone());
    if !o.fixed_planes.is_empty() {
        if o.fixed_planes.len() != o.layers.len() || o.layers.iter().any(|l| *l != Layer::All) {
            return Err(Error::invalid(
                "encoder options",
                "fixed layer allocation needs one unsized layer per row",
            ));
        }
        if plan.ht_used() || plan.detail {
            return Err(Error::invalid(
                "encoder options",
                "fixed layer allocation needs classic blocks and regular subbands",
            ));
        }
        plan.fix_planes(&o.fixed_planes, o.fixed_from_depth);
        return Ok((plan, o));
    }
    plan.layer(&o, image)?;
    Ok((plan, o))
}

impl Plan {
    /// Cuts the coded blocks into the layers of `o`, within its caps.
    fn layer(&mut self, o: &Options, image: &Image) -> Result<()> {
        if o.layers.len() > 1 && self.ht_used() {
            let last = Options {
                layers: o.layers[o.layers.len() - 1..].to_vec(),
                ..o.clone()
            };
            self.rate_control(&last, image)?;
            self.keep_one_ht_set();
        }
        self.settle(o, image)?;
        if let Some(cap) = o.max_bytes
            && self.size(o)? as u64 > cap
        {
            let layers = o.layers.len();
            let capped = Options {
                layers: o
                    .layers
                    .iter()
                    .enumerate()
                    .map(|(l, &layer)| match layer {
                        _ if l + 1 == layers => Layer::Bytes(cap),
                        Layer::Bytes(b) => Layer::Bytes(b.min(cap)),
                        _ => layer,
                    })
                    .collect(),
                ..o.clone()
            };
            self.settle(&capped, image)?;
        }
        Ok(())
    }
}

/// Encodes integer rows pulled from `src` to a raw codestream, holding only a few rows at a
/// time, and the whole image for PSNR targets, regions of interest, Part 2 extensions, depth
/// reduction, per-tile overrides, several tile columns, or byte targets on a source that cannot
/// rewind.
pub fn encode_rows(src: &mut (dyn RowSource + Send), opts: &Options) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    rows_to(src, opts, None, Out::Whole(&mut out))?;
    Ok(out)
}

/// Where a codestream goes: memory that takes it whole, or a writer that takes it in pieces.
enum Out<'a> {
    Whole(&'a mut Vec<u8>),
    Pieces(&'a mut (dyn std::io::Write + Send)),
}

impl Out<'_> {
    fn pieces(&mut self) -> &mut (dyn std::io::Write + Send) {
        match self {
            Out::Whole(v) => *v,
            Out::Pieces(w) => *w,
        }
    }
}

/// Encodes like [`encode_rows`] and writes the codestream to `out`, inside a JP2 file described
/// by `jp2` when given, without keeping a copy of it unless a profile in `rsiz` must be checked.
pub fn encode_rows_to(
    src: &mut (dyn RowSource + Send),
    opts: &Options,
    jp2: Option<&Image>,
    out: &mut (dyn std::io::Write + Send),
) -> Result<()> {
    rows_to(src, opts, jp2, Out::Pieces(out))
}

fn rows_to(
    src: &mut (dyn RowSource + Send),
    opts: &Options,
    jp2: Option<&Image>,
    mut out: Out,
) -> Result<()> {
    let layout = src.layout().to_vec();
    let plain = opts.part2.is_empty()
        && opts.overrides.is_empty()
        && opts.roi.is_none()
        && opts.anchor == (false, false)
        && opts.target_bits.is_none()
        && !opts.layers.iter().any(|l| matches!(l, Layer::Psnr(_)));
    let passes = opts
        .layers
        .iter()
        .any(|l| matches!(l, Layer::Bytes(_) | Layer::Ratio(_)));
    let rewinds = !passes
        || match src.rewind() {
            Ok(()) => true,
            Err(Error::Rewind) => false,
            Err(e) => return Err(e),
        };
    let shell = Image { components: layout };
    let across = opts.tile_size.is_some_and(|(w, _)| {
        shell
            .components
            .iter()
            .any(|c| w + opts.tile_origin.0 < c.width + opts.origin.0)
    });
    if !plain || !rewinds || across || src.samples() != crate::io::Samples::Int {
        let mut image = shell;
        for (c, comp) in image.components.iter_mut().enumerate() {
            src.read(c, comp.height, &mut comp.data)?;
        }
        let cs = encode(&image, opts)?;
        return finish(&cs, opts, jp2, out.pieces());
    }
    let rows = Mutex::new(Feed { src, read: false });
    let checked = opts.rsiz != 0 && opts.rsiz & 0x8000 == 0;
    crate::parallel_with(threads_for(opts, &shell), || {
        let (plan, o) = plan(&shell, Some(&rows), opts)?;
        if checked {
            let cs = plan.write(&o)?;
            crate::profile::guard(&cs, opts.rsiz)?;
            return finish(&cs, opts, jp2, out.pieces());
        }
        if let (Out::Whole(whole), None) = (&mut out, jp2) {
            **whole = plan.write(&o)?;
            return Ok(());
        }
        let s = &plan.siz;
        let (w, h) = (s.width - s.x0, s.height - s.y0);
        plan.write_to(&o, out.pieces(), |n, out| match jp2 {
            Some(image) => out.write_all(&write::jp2_head(image, w, h, n, opts)),
            None => Ok(()),
        })
    })
}

fn finish(
    cs: &[u8],
    opts: &Options,
    jp2: Option<&Image>,
    out: &mut (dyn std::io::Write + Send),
) -> Result<()> {
    match jp2 {
        Some(image) => out.write_all(&wrap_jp2(image, cs, opts)?)?,
        None => out.write_all(cs)?,
    }
    Ok(())
}

/// Samples below which a save runs on one thread: starting more costs about what they save,
/// and much more on a machine busy with other work. The bytes are the same either way.
const ONE_THREAD: u64 = 1 << 15;

/// The threads a save of `image` runs on.
fn threads_for(opts: &Options, image: &Image) -> Option<usize> {
    let samples: u64 = image
        .components
        .iter()
        .map(|c| u64::from(c.width) * u64::from(c.height))
        .sum();
    match samples < ONE_THREAD {
        true => Some(1),
        false => opts.threads,
    }
}

pub(crate) fn encode_unchecked(image: &Image, opts: &Options) -> Result<Vec<u8>> {
    crate::parallel_with(threads_for(opts, image), || {
        let (plan, o) = plan(image, None, opts)?;
        plan.write(&o)
    })
}

/// Encodes `image` to a raw codestream and checks it against the profile in `rsiz`.
pub fn encode(image: &Image, opts: &Options) -> Result<Vec<u8>> {
    let out = encode_unchecked(image, opts)?;
    crate::profile::guard(&out, opts.rsiz)?;
    Ok(out)
}

/// Encodes `image` and wraps the codestream in a JP2 file.
pub fn encode_jp2(image: &Image, opts: &Options) -> Result<Vec<u8>> {
    wrap_jp2(image, &encode(image, opts)?, opts)
}

/// Wraps an existing codestream in a JP2 file described by `image` and `opts`.
pub fn wrap_jp2(image: &Image, codestream: &[u8], opts: &Options) -> Result<Vec<u8>> {
    let s = crate::Codestream::parse(codestream)?.siz;
    Ok(write::jp2(
        image,
        s.width - s.x0,
        s.height - s.y0,
        codestream,
        opts,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Component;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn qfactor_follows_the_guideline_tables() {
        use Orientation::{Hh, Hl, Lh, Ll};
        let close = |a: f64, b: f64| (a - b).abs() < 1e-4;
        // Table 3, 4:2:0.
        for (kind, o, level, want) in [
            (1, Hh, 1, 0.2724),
            (1, Lh, 4, 1.5594),
            (2, Hh, 5, 2.0),
            (2, Ll, 5, 2.0),
        ] {
            assert!(
                close(qfactor_weight(kind, o, level, (2, 2)), want),
                "{kind} {o:?} {level}"
            );
        }
        // Table 4, 4:2:2: HL moves a level, LH stays, HH takes LH's.
        for (kind, o, level, want) in [
            (1, Hh, 1, 0.1220),
            (1, Hl, 1, 0.3626),
            (1, Lh, 2, 0.3626),
            (2, Hl, 3, 1.1673),
            (2, Hh, 3, 0.9141),
        ] {
            assert!(
                close(qfactor_weight(kind, o, level, (2, 1)), want),
                "{kind} {o:?} {level}"
            );
        }
        assert!(close(qfactor_weight(0, Lh, 2, (1, 1)), 0.8378));
        // Weights are raised to 0.86, 0.77, 0.66 and 0.49 at 75, 80, 85 and 90.
        for (q, e) in [(75.0, 0.86), (80.0, 0.77), (85.0, 0.66), (90.0, 0.49)] {
            assert!((qfactor_fade(q).0 - e).abs() < 0.01, "{q}");
        }
        assert_eq!(qfactor_fade(100.0), (0.0, 0.0));
        assert!(close(qfactor_fade(50.0).1, 0.04));
    }

    /// WebAssembly has no threads to start; `scripts/test-wasm.sh` runs this there.
    #[test]
    fn one_thread_saves_without_starting_another() {
        use crate::api::{EncodeSettings, Output, View, encode_image, image_from_samples};
        let (w, h) = (96u32, 80u32);
        let samples: Vec<i32> = (0..w * h * 3).map(|i| (i * 31 % 251) as i32).collect();
        let image = image_from_samples(w, h, 3, 8, false, true, &samples).unwrap();
        let out = Output {
            components: None,
            bits: 8,
            interleaved: true,
            colour: true,
        };
        let kinds = [false];
        for ht in kinds {
            let s = EncodeSettings {
                lossless: true,
                ht,
                layers: 1,
                threads: Some(1),
                ..Default::default()
            };
            let file = encode_image(&image, &s).unwrap();
            let doc = Document::parse(&file).unwrap();
            let p = doc.pixels(&file, &View::default(), &out).unwrap();
            // The pixels come back with an opaque fourth channel.
            let back = p.data.chunks(p.channels as usize).flat_map(|px| &px[..3]);
            assert!(
                back.map(|&b| b as i32).eq(samples.iter().copied()),
                "ht {ht}"
            );
        }
    }

    static TRIP: AtomicU32 = AtomicU32::new(0);

    pub(super) fn trip(image: &Image) {
        if image.components[0].width == TRIP.load(Relaxed) {
            panic!("block job panicked");
        }
    }

    #[test]
    fn path_norms_match_regular_subbands() {
        for depth in 1..20u32 {
            for high in [false, true] {
                for reversible in [false, true] {
                    let mut path = vec![false; depth as usize];
                    path[0] = high;
                    let a = path_norm(&path, reversible);
                    let b = dwt::axis_norm(depth, high, reversible);
                    assert!(
                        (a - b).abs() <= 1e-9 * b,
                        "{depth} {high} {reversible}: {a} {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_pace_is_lost_at_the_same_stripe_however_the_lanes_arrive() {
        // Bytes each of three lanes brings at each of six stripes, for one sample of area.
        const BYTES: [[f64; 3]; 6] = [
            [0.5, 0.1, 0.1],
            [0.9, 0.2, 0.3],
            [1.1, 0.9, 0.7],
            [2.5, 1.0, 0.2],
            [0.1, 0.1, 0.1],
            [0.0, 0.0, 0.0],
        ];
        let strip = |c: usize, i: u32| -> Strips {
            let band = BandData {
                rect: Rect {
                    x0: 0,
                    y0: i,
                    x1: 1,
                    y1: i + 1,
                },
                orientation: Orientation::Hl,
                index: 0,
                samples: Samples::Int(Vec::new()),
                mask: None,
                peak: 0.0,
            };
            vec![(c, Arc::new(band))]
        };
        // Each strip weighed leaves a block coded for it, as `Dispatch::weigh` does.
        let whole = |order: &[(usize, u32)]| {
            let pace = Pace::new(0.5 - SLACK, 1.0);
            let weigh = |c: usize, b: &BandData| {
                let i = b.rect.y0 as usize;
                lock(&pace.coded).insert(3 * i + c, (i, Block::default()));
                Weight {
                    area: 1.0,
                    coded: BYTES[i][c],
                    ..Weight::default()
                }
            };
            let mut out = [None; 6];
            for &(c, i) in order {
                let (whole, strips) = pace.gather((c, i as usize), 3, strip(c, i), weigh);
                for (_, b) in strips {
                    assert!(
                        out[b.rect.y0 as usize]
                            .replace(whole)
                            .is_none_or(|w| w == whole)
                    );
                }
            }
            let mut kept: Vec<usize> = lock(&pace.coded).keys().copied().collect();
            kept.sort();
            (out, kept)
        };
        let in_turn: Vec<(usize, u32)> = (0..6).flat_map(|i| (0..3).map(move |c| (c, i))).collect();
        let want = whole(&in_turn);
        assert_eq!(want.0, [true, true, false, false, false, false].map(Some));
        assert_eq!(want.1, (0..9).collect::<Vec<_>>());
        let orders: [&[(usize, u32)]; 3] = [
            &[
                (2, 0),
                (1, 0),
                (2, 1),
                (2, 2),
                (0, 0),
                (1, 1),
                (0, 1),
                (0, 2),
                (1, 2),
            ],
            &[
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 0),
                (2, 0),
                (2, 1),
                (1, 1),
                (1, 2),
                (2, 2),
            ],
            &[
                (1, 0),
                (1, 1),
                (1, 2),
                (2, 0),
                (2, 1),
                (2, 2),
                (0, 0),
                (0, 1),
                (0, 2),
            ],
        ];
        for order in orders {
            let mut rest: Vec<(usize, u32)> = in_turn.clone();
            rest.retain(|at| !order.contains(at));
            let order = [order, &rest].concat();
            assert_eq!(whole(&order), want, "{order:?}");
        }
    }

    #[test]
    fn a_panicking_block_job_fails_the_encode() {
        TRIP.store(93, Relaxed);
        for layers in [vec![Layer::All], vec![Layer::Bytes(2000)]] {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let image = Image {
                    components: vec![Component {
                        width: 93,
                        height: 1061,
                        precision: 8,
                        signed: false,
                        data: (0..93 * 1061).map(|i| i * 7 % 251).collect(),
                    }],
                };
                let opts = Options {
                    reversible: layers == [Layer::All],
                    layers,
                    threads: Some(4),
                    ..Options::default()
                };
                let r = std::panic::catch_unwind(|| encode(&image, &opts));
                tx.send(r.is_err()).expect("receiver");
            });
            let failed = rx.recv_timeout(std::time::Duration::from_secs(60));
            assert_eq!(failed, Ok(true), "the encode must fail, not hang");
        }
    }
}
