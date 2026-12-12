//! Part 1 marker segment parameters: SIZ, COD, COC, QCD, QCC, RGN, POC.

use crate::error::{Error, Result};
use crate::reader::Reader;

/// Per-component SIZ parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentSiz {
    /// Precision in bits (Ssiz + 1).
    pub precision: u8,
    /// Samples are signed.
    pub signed: bool,
    /// Horizontal sub-sampling (XRsiz).
    pub dx: u8,
    /// Vertical sub-sampling (YRsiz).
    pub dy: u8,
}

/// Image and tile size (SIZ).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Siz {
    /// Capabilities and profile (Rsiz).
    pub rsiz: u16,
    /// Reference grid width (Xsiz).
    pub width: u32,
    /// Reference grid height (Ysiz).
    pub height: u32,
    /// Image area horizontal offset (XOsiz).
    pub x0: u32,
    /// Image area vertical offset (YOsiz).
    pub y0: u32,
    /// Tile width (XTsiz).
    pub tile_width: u32,
    /// Tile height (YTsiz).
    pub tile_height: u32,
    /// Tile grid horizontal offset (XTOsiz).
    pub tile_x0: u32,
    /// Tile grid vertical offset (YTOsiz).
    pub tile_y0: u32,
    /// Component parameters.
    pub components: Vec<ComponentSiz>,
    /// Tiles overlapping their neighbours by one column and one row (T.801 I.4), as the main
    /// COD signals: whether each tile reaches one column right (Hovlp) and one row down (Vovlp)
    /// rather than left and up.
    pub overlap: Option<(bool, bool)>,
}

impl Siz {
    pub(crate) fn parse(r: &mut Reader) -> Result<Siz> {
        let rsiz = r.u16()?;
        let width = r.u32()?;
        let height = r.u32()?;
        let x0 = r.u32()?;
        let y0 = r.u32()?;
        let tile_width = r.u32()?;
        let tile_height = r.u32()?;
        let tile_x0 = r.u32()?;
        let tile_y0 = r.u32()?;
        let count = r.u16()?;
        if count == 0 || count > 16384 {
            return Err(Error::invalid("SIZ", format!("{count} components")));
        }
        let mut components = Vec::with_capacity(count as usize);
        for i in 0..count {
            let s = r.u8()?;
            let dx = r.u8()?;
            let dy = r.u8()?;
            let precision = (s & 0x7F) + 1;
            if precision > 38 {
                return Err(Error::invalid(
                    "SIZ",
                    format!("component {i} has {precision} bits"),
                ));
            }
            if dx == 0 || dy == 0 {
                return Err(Error::invalid(
                    "SIZ",
                    format!("component {i} has a zero sub-sampling factor"),
                ));
            }
            components.push(ComponentSiz {
                precision,
                signed: s & 0x80 != 0,
                dx,
                dy,
            });
        }
        let siz = Siz {
            rsiz,
            width,
            height,
            x0,
            y0,
            tile_width,
            tile_height,
            tile_x0,
            tile_y0,
            components,
            overlap: None,
        };
        siz.validate()?;
        Ok(siz)
    }

    fn validate(&self) -> Result<()> {
        let bad = |d: String| Err(Error::invalid("SIZ", d));
        if self.width <= self.x0 || self.height <= self.y0 {
            return bad(format!(
                "image area {}x{} starts at {},{}",
                self.width, self.height, self.x0, self.y0
            ));
        }
        if self.tile_width == 0 || self.tile_height == 0 {
            return bad("zero tile size".into());
        }
        // Tiles that overlap leftwards or up start a sample before their grid (T.801 I-46,
        // I-47), which the main COD says once it is read.
        let slack = u64::from(self.rsiz & 0x8010 == 0x8010);
        if self.tile_x0 as u64 > self.x0 as u64 + slack
            || self.tile_y0 as u64 > self.y0 as u64 + slack
        {
            return bad("tile grid starts after the image".into());
        }
        if self.tile_x0 as u64 + self.tile_width as u64 <= self.x0 as u64
            || self.tile_y0 as u64 + self.tile_height as u64 <= self.y0 as u64
        {
            return bad("first tile does not cover the image origin".into());
        }
        if self.width > 0x7FFF_FFFF || self.height > 0x7FFF_FFFF {
            return bad("image dimensions exceed 2^31-1".into());
        }
        Ok(())
    }

    /// Takes the tile overlap of the main COD's single sample overlap field (T.801 Table A.11).
    pub(crate) fn take_overlap(&mut self, sso: u16) -> Result<()> {
        if sso & 0x4000 != 0 {
            self.overlap = Some((sso & 0x1000 != 0, sso & 0x2000 != 0));
        }
        let (right, down) = self.overlap.unwrap_or((true, true));
        if self.tile_x0 as u64 > self.x0 as u64 + u64::from(!right)
            || self.tile_y0 as u64 > self.y0 as u64 + u64::from(!down)
        {
            return Err(Error::invalid("SIZ", "tile grid starts after the image"));
        }
        Ok(())
    }

    /// Number of tile columns.
    pub fn tiles_across(&self) -> u32 {
        div_ceil(self.width - self.tile_x0, self.tile_width)
    }

    /// Number of tile rows.
    pub fn tiles_down(&self) -> u32 {
        div_ceil(self.height - self.tile_y0, self.tile_height)
    }

    /// Number of tiles.
    pub fn tile_count(&self) -> u64 {
        self.tiles_across() as u64 * self.tiles_down() as u64
    }

    /// Rsiz signals Part 2 extensions.
    pub fn is_part2(&self) -> bool {
        self.rsiz & 0x8000 != 0
    }

    /// Rsiz signals HTJ2K (Part 15).
    pub fn is_ht(&self) -> bool {
        self.rsiz & 0x4000 != 0
    }

    /// Width of component `c` in samples.
    pub fn component_width(&self, c: usize) -> u32 {
        let dx = self.components[c].dx as u32;
        div_ceil(self.width, dx) - div_ceil(self.x0, dx)
    }

    /// Height of component `c` in samples.
    pub fn component_height(&self, c: usize) -> u32 {
        let dy = self.components[c].dy as u32;
        div_ceil(self.height, dy) - div_ceil(self.y0, dy)
    }

    pub(crate) fn component_index(&self, r: &mut Reader) -> Result<u16> {
        let c = if self.components.len() < 257 {
            r.u8()? as u16
        } else {
            r.u16()?
        };
        if c as usize >= self.components.len() {
            return Err(Error::invalid(
                "component index",
                format!("{c} of {}", self.components.len()),
            ));
        }
        Ok(c)
    }
}

pub(crate) fn div_ceil(a: u32, b: u32) -> u32 {
    (a as u64).div_ceil(b as u64) as u32
}

/// Progression order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progression {
    /// Layer, resolution, component, position.
    Lrcp,
    /// Resolution, layer, component, position.
    Rlcp,
    /// Resolution, position, component, layer.
    Rpcl,
    /// Position, component, resolution, layer.
    Pcrl,
    /// Component, position, resolution, layer.
    Cprl,
}

impl Progression {
    pub(crate) fn from_u8(v: u8) -> Result<Progression> {
        Ok(match v {
            0 => Progression::Lrcp,
            1 => Progression::Rlcp,
            2 => Progression::Rpcl,
            3 => Progression::Pcrl,
            4 => Progression::Cprl,
            _ => return Err(Error::invalid("progression order", v.to_string())),
        })
    }

    /// Four-letter name, such as `LRCP`.
    pub fn name(self) -> &'static str {
        match self {
            Progression::Lrcp => "LRCP",
            Progression::Rlcp => "RLCP",
            Progression::Rpcl => "RPCL",
            Progression::Pcrl => "PCRL",
            Progression::Cprl => "CPRL",
        }
    }
}

/// Code-block style flags (SPcod/SPcoc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockStyle(pub u8);

impl BlockStyle {
    /// Selective arithmetic coding bypass.
    pub fn bypass(self) -> bool {
        self.0 & 0x01 != 0
    }
    /// Reset context probabilities on each pass.
    pub fn reset(self) -> bool {
        self.0 & 0x02 != 0
    }
    /// Terminate on each pass.
    pub fn terminate_all(self) -> bool {
        self.0 & 0x04 != 0
    }
    /// Vertically causal context.
    pub fn vertical_causal(self) -> bool {
        self.0 & 0x08 != 0
    }
    /// Predictable termination.
    pub fn predictable_termination(self) -> bool {
        self.0 & 0x10 != 0
    }
    /// Segmentation symbols.
    pub fn segmentation_symbols(self) -> bool {
        self.0 & 0x20 != 0
    }
    /// HT block coding.
    pub fn ht(self) -> bool {
        self.0 & 0x40 != 0
    }
    /// Mixed HT and classic code-blocks.
    pub fn ht_mixed(self) -> bool {
        self.0 & 0xC0 == 0xC0
    }
}

/// Coding parameters shared by COD and COC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentCoding {
    /// Decomposition levels.
    pub levels: u8,
    /// DFS/ADS index when Part 2 arbitrary decomposition is signalled.
    pub decomposition_index: Option<u8>,
    /// Code-block width exponent.
    pub block_width_exp: u8,
    /// Code-block height exponent.
    pub block_height_exp: u8,
    /// Code-block style.
    pub block_style: BlockStyle,
    /// Wavelet transform: 0 is 9/7, 1 is 5/3, 2 and above an ATK index.
    pub transform: u8,
    /// Single sample overlap parameters (Part 2).
    pub sso: u16,
    /// Precinct width and height exponents, lowest resolution first.
    pub precincts: Vec<(u8, u8)>,
    /// Extended coding style (Part 2 SXcod).
    pub sxcod: u16,
}

impl ComponentCoding {
    pub(crate) fn parse(r: &mut Reader, style: u8, rsiz: u16) -> Result<ComponentCoding> {
        let part2 = rsiz & 0x8000 != 0;
        let raw = r.u8()?;
        // The top bit points at a DFS marker segment. It is taken so without the Part 2 flag
        // as well: more than 32 levels mean nothing else, and such codestreams exist.
        let (levels, decomposition_index) = if raw & 0x80 != 0 {
            (0, Some(raw & 0x7F))
        } else {
            (raw, None)
        };
        if levels > 32 {
            return Err(Error::invalid("decomposition levels", levels.to_string()));
        }
        let xcb = r.u8()?.saturating_add(2);
        let ycb = r.u8()?.saturating_add(2);
        if xcb > 10 || ycb > 10 || xcb + ycb > 12 {
            return Err(Error::invalid(
                "code-block size",
                format!("2^{xcb} x 2^{ycb}"),
            ));
        }
        let block_style = BlockStyle(r.u8()?);
        let transform = r.u8()?;
        let sso = if part2 && rsiz & 0x0010 != 0 {
            r.u16()?
        } else {
            0
        };
        let user_precincts = style & 1 != 0;
        let extended = part2 && style & 0x20 != 0;
        let precincts = if user_precincts && (decomposition_index.is_some() || extended) {
            let rest = r.rest();
            let keep = if extended {
                rest.len().saturating_sub(2)
            } else {
                rest.len()
            };
            let mut sub = Reader::new(&rest[keep..], "SXcod");
            let p = rest[..keep].iter().map(|b| (b & 0x0F, b >> 4)).collect();
            let sxcod = if extended { sub.u16()? } else { 0 };
            return Ok(ComponentCoding {
                levels,
                decomposition_index,
                block_width_exp: xcb,
                block_height_exp: ycb,
                block_style,
                transform,
                sso,
                precincts: p,
                sxcod,
            });
        } else if user_precincts {
            (0..=levels)
                .map(|_| r.u8().map(|b| (b & 0x0F, b >> 4)))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![(15, 15); levels as usize + 1]
        };
        let sxcod = if extended { r.u16()? } else { 0 };
        if precincts.iter().skip(1).any(|&(x, y)| x == 0 || y == 0) {
            return Err(Error::invalid(
                "COD/COC",
                "precinct size 1 above the lowest resolution",
            ));
        }
        Ok(ComponentCoding {
            levels,
            decomposition_index,
            block_width_exp: xcb,
            block_height_exp: ycb,
            block_style,
            transform,
            sso,
            precincts,
            sxcod,
        })
    }

    /// Reversible 5/3 wavelet.
    pub fn reversible(&self) -> bool {
        self.transform == 1
    }

    /// First coding pass coded raw under selective bypass.
    pub fn bypass_start(&self) -> u32 {
        match self.sxcod & 3 {
            0 => 10,
            v => 1 + 3 * (v as u32 - 1),
        }
    }
}

/// Coding style default (COD).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cod {
    /// Coding style flags (Scod).
    pub style: u8,
    /// Progression order.
    pub progression: Progression,
    /// Number of quality layers.
    pub layers: u16,
    /// Multiple component transform (0 none, 1 RCT/ICT, 2 Part 2 MCT).
    pub mct: u8,
    /// Default component coding.
    pub coding: ComponentCoding,
}

impl Cod {
    pub(crate) fn parse(r: &mut Reader, rsiz: u16) -> Result<Cod> {
        let style = r.u8()?;
        let progression = Progression::from_u8(r.u8()?)?;
        let layers = r.u16()?;
        if layers == 0 {
            return Err(Error::invalid("COD", "zero quality layers"));
        }
        let mct = r.u8()?;
        let coding = ComponentCoding::parse(r, style, rsiz)?;
        Ok(Cod {
            style,
            progression,
            layers,
            mct,
            coding,
        })
    }

    /// SOP markers may precede packets.
    pub fn sop(&self) -> bool {
        self.style & 0x02 != 0
    }

    /// EPH markers follow packet headers.
    pub fn eph(&self) -> bool {
        self.style & 0x04 != 0
    }

    /// Code-block anchor point offsets (Part 2).
    pub fn anchor(&self) -> (u32, u32) {
        ((self.style >> 3 & 1) as u32, (self.style >> 4 & 1) as u32)
    }
}

/// Coding style for one component (COC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Coc {
    /// Component index.
    pub component: u16,
    /// Coding style flags (Scoc).
    pub style: u8,
    /// Component coding.
    pub coding: ComponentCoding,
}

/// Quantization style (Sqcd).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantStyle {
    /// No quantization.
    None,
    /// Scalar derived: one step for the LL band, the rest computed.
    ScalarDerived,
    /// Scalar expounded: one step per subband.
    ScalarExpounded,
}

/// Quantization step size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepSize {
    /// Exponent.
    pub exponent: u8,
    /// Mantissa; zero without quantization.
    pub mantissa: u16,
}

/// Quantization parameters (QCD or QCC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantization {
    /// Quantization style.
    pub style: QuantStyle,
    /// Guard bits.
    pub guard_bits: u8,
    /// Step sizes, one per subband or one for derived style.
    pub steps: Vec<StepSize>,
    /// Part 2 deadzone parameters in units of 2^-15.
    pub deadzones: Vec<i16>,
    /// Part 2 trellis coded quantization.
    pub trellis: bool,
}

impl Quantization {
    pub(crate) fn parse(r: &mut Reader) -> Result<Quantization> {
        let s = r.u8()?;
        let guard_bits = s >> 5;
        let (style, deadzone, trellis) = match s & 0x1F {
            0 => (QuantStyle::None, 0, false),
            1 => (QuantStyle::ScalarDerived, 0, false),
            2 => (QuantStyle::ScalarExpounded, 0, false),
            3 => (QuantStyle::ScalarDerived, 2, false),
            4 => (QuantStyle::ScalarExpounded, 1, false),
            5 => (QuantStyle::ScalarExpounded, 2, false),
            9 => (QuantStyle::ScalarDerived, 0, true),
            10 => (QuantStyle::ScalarExpounded, 0, true),
            v => return Err(Error::invalid("quantization style", v.to_string())),
        };
        let mut steps = Vec::new();
        let mut deadzones = Vec::new();
        if deadzone == 1 {
            deadzones.push(r.u16()? as i16);
        }
        match style {
            QuantStyle::None => {
                while !r.is_empty() {
                    steps.push(StepSize {
                        exponent: r.u8()? >> 3,
                        mantissa: 0,
                    });
                }
            }
            QuantStyle::ScalarDerived | QuantStyle::ScalarExpounded => {
                let width = if deadzone == 2 { 4 } else { 2 };
                while r.remaining() >= width {
                    if deadzone == 2 {
                        deadzones.push(r.u16()? as i16);
                    }
                    let v = r.u16()?;
                    steps.push(StepSize {
                        exponent: (v >> 11) as u8,
                        mantissa: v & 0x7FF,
                    });
                }
                if style == QuantStyle::ScalarDerived && steps.len() != 1 {
                    return Err(Error::invalid(
                        "quantization",
                        format!("derived style with {} steps", steps.len()),
                    ));
                }
            }
        }
        if steps.is_empty() {
            return Err(Error::invalid("quantization", "no step sizes"));
        }
        Ok(Quantization {
            style,
            guard_bits,
            steps,
            deadzones,
            trellis,
        })
    }

    /// Deadzone of subband `band` as a fraction of the step size.
    pub fn deadzone(&self, band: usize) -> f64 {
        self.deadzones
            .get(band)
            .or(self.deadzones.first().filter(|_| self.deadzones.len() == 1))
            .map_or(0.0, |&v| v as f64 / 32768.0)
    }
}

/// Quantization for one component (QCC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qcc {
    /// Component index.
    pub component: u16,
    /// Quantization parameters.
    pub quantization: Quantization,
}

/// Region of interest (RGN).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgn {
    /// Component index.
    pub component: u16,
    /// ROI style (Srgn); 0 is max-shift.
    pub style: u8,
    /// Bit-plane shift (SPrgn).
    pub shift: u8,
}

/// One progression order change (POC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PocEntry {
    /// First resolution (RSpoc).
    pub resolution_start: u8,
    /// First component (CSpoc).
    pub component_start: u16,
    /// Layer end, exclusive (LYEpoc).
    pub layer_end: u16,
    /// Resolution end, exclusive (REpoc).
    pub resolution_end: u8,
    /// Component end, exclusive (CEpoc).
    pub component_end: u16,
    /// Progression order.
    pub progression: Progression,
}

pub(crate) fn parse_poc(r: &mut Reader, wide: bool) -> Result<Vec<PocEntry>> {
    let mut out = Vec::new();
    let comp =
        |r: &mut Reader| -> Result<u16> { if wide { r.u16() } else { r.u8().map(u16::from) } };
    while !r.is_empty() {
        let resolution_start = r.u8()?;
        let component_start = comp(r)?;
        let layer_end = r.u16()?;
        let resolution_end = r.u8()?;
        let mut component_end = comp(r)?;
        if component_end == 0 && !wide {
            component_end = 256;
        }
        let progression = Progression::from_u8(r.u8()?)?;
        out.push(PocEntry {
            resolution_start,
            component_start,
            layer_end,
            resolution_end,
            component_end,
            progression,
        });
    }
    if out.is_empty() {
        return Err(Error::invalid("POC", "no progression changes"));
    }
    Ok(out)
}

/// Tile-part length entry (TLM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlmEntry {
    /// Tile index, or `None` when tile-parts are in tile order.
    pub tile: Option<u16>,
    /// Tile-part length in bytes.
    pub length: u32,
}

pub(crate) fn parse_tlm(r: &mut Reader) -> Result<(u8, Vec<TlmEntry>)> {
    let index = r.u8()?;
    let s = r.u8()?;
    let st = (s >> 4) & 0x03;
    let long = s & 0x40 != 0;
    if st == 3 {
        return Err(Error::invalid("TLM", "tile index size 3"));
    }
    let mut out = Vec::new();
    while !r.is_empty() {
        let tile = match st {
            0 => None,
            1 => Some(r.u8()? as u16),
            _ => Some(r.u16()?),
        };
        let length = if long { r.u32()? } else { r.u16()? as u32 };
        out.push(TlmEntry { tile, length });
    }
    Ok((index, out))
}

/// Comment (COM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Comment {
    /// Registration value (Rcom): 0 binary, 1 Latin-1 text.
    pub registration: u16,
    /// Comment bytes.
    pub data: Vec<u8>,
}

impl Comment {
    /// Text of a Latin-1 comment.
    pub fn text(&self) -> Option<String> {
        (self.registration == 1).then(|| self.data.iter().map(|&b| b as char).collect())
    }
}

/// Extended capabilities (CAP).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    /// Parts used (Pcap), bit 32 - n for Part n.
    pub pcap: u32,
    /// Capability words (Ccap), one per set Pcap bit.
    pub ccap: Vec<u16>,
}

impl Capabilities {
    pub(crate) fn parse(r: &mut Reader) -> Result<Capabilities> {
        let pcap = r.u32()?;
        let ccap = (0..pcap.count_ones())
            .map(|_| r.u16())
            .collect::<Result<Vec<_>>>()?;
        Ok(Capabilities { pcap, ccap })
    }

    /// Pcap signals Part `part`.
    pub fn has_part(&self, part: u8) -> bool {
        (1..=32).contains(&part) && self.pcap & (1u32 << (32 - part as u32)) != 0
    }

    /// Part 15 Ccap word, when present.
    pub fn ht_ccap(&self) -> Option<u16> {
        if !self.has_part(15) {
            return None;
        }
        let before = (self.pcap >> (32 - 15 + 1)).count_ones() as usize;
        self.ccap.get(before).copied()
    }
}
