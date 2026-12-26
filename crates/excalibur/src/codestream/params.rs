use crate::error::{Error, Result};
use crate::reader::Reader;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentSiz {
    pub precision: u8,
    pub signed: bool,
    pub dx: u8,
    pub dy: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Siz {
    pub rsiz: u16,
    pub width: u32,
    pub height: u32,
    pub x0: u32,
    pub y0: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tile_x0: u32,
    pub tile_y0: u32,
    pub components: Vec<ComponentSiz>,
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

    pub fn tiles_across(&self) -> u32 {
        div_ceil(self.width - self.tile_x0, self.tile_width)
    }

    pub fn tiles_down(&self) -> u32 {
        div_ceil(self.height - self.tile_y0, self.tile_height)
    }

    pub fn tile_count(&self) -> u64 {
        self.tiles_across() as u64 * self.tiles_down() as u64
    }

    pub fn is_part2(&self) -> bool {
        self.rsiz & 0x8000 != 0
    }

    pub fn is_ht(&self) -> bool {
        self.rsiz & 0x4000 != 0
    }

    pub fn component_width(&self, c: usize) -> u32 {
        let dx = self.components[c].dx as u32;
        div_ceil(self.width, dx) - div_ceil(self.x0, dx)
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progression {
    Lrcp,
    Rlcp,
    Rpcl,
    Pcrl,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockStyle(pub u8);

impl BlockStyle {
    pub fn bypass(self) -> bool {
        self.0 & 0x01 != 0
    }
    pub fn reset(self) -> bool {
        self.0 & 0x02 != 0
    }
    pub fn terminate_all(self) -> bool {
        self.0 & 0x04 != 0
    }
    pub fn vertical_causal(self) -> bool {
        self.0 & 0x08 != 0
    }
    pub fn predictable_termination(self) -> bool {
        self.0 & 0x10 != 0
    }
    pub fn segmentation_symbols(self) -> bool {
        self.0 & 0x20 != 0
    }
    pub fn ht(self) -> bool {
        self.0 & 0x40 != 0
    }
    pub fn ht_mixed(self) -> bool {
        self.0 & 0xC0 == 0xC0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentCoding {
    pub levels: u8,
    pub decomposition_index: Option<u8>,
    pub block_width_exp: u8,
    pub block_height_exp: u8,
    pub block_style: BlockStyle,
    pub transform: u8,
    pub sso: u16,
    pub precincts: Vec<(u8, u8)>,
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

    pub fn reversible(&self) -> bool {
        self.transform == 1
    }

    pub fn bypass_start(&self) -> u32 {
        match self.sxcod & 3 {
            0 => 10,
            v => 1 + 3 * (v as u32 - 1),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cod {
    pub style: u8,
    pub progression: Progression,
    pub layers: u16,
    pub mct: u8,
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

    pub fn sop(&self) -> bool {
        self.style & 0x02 != 0
    }

    pub fn eph(&self) -> bool {
        self.style & 0x04 != 0
    }

    pub fn anchor(&self) -> (u32, u32) {
        ((self.style >> 3 & 1) as u32, (self.style >> 4 & 1) as u32)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Coc {
    pub component: u16,
    pub style: u8,
    pub coding: ComponentCoding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantStyle {
    None,
    ScalarDerived,
    ScalarExpounded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepSize {
    pub exponent: u8,
    pub mantissa: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantization {
    pub style: QuantStyle,
    pub guard_bits: u8,
    pub steps: Vec<StepSize>,
    pub deadzones: Vec<i16>,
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

    pub fn deadzone(&self, band: usize) -> f64 {
        self.deadzones
            .get(band)
            .or(self.deadzones.first().filter(|_| self.deadzones.len() == 1))
            .map_or(0.0, |&v| v as f64 / 32768.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qcc {
    pub component: u16,
    pub quantization: Quantization,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgn {
    pub component: u16,
    pub style: u8,
    pub shift: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PocEntry {
    pub resolution_start: u8,
    pub component_start: u16,
    pub layer_end: u16,
    pub resolution_end: u8,
    pub component_end: u16,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlmEntry {
    pub tile: Option<u16>,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Comment {
    pub registration: u16,
    pub data: Vec<u8>,
}

impl Comment {
    pub fn text(&self) -> Option<String> {
        (self.registration == 1).then(|| self.data.iter().map(|&b| b as char).collect())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    pub pcap: u32,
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

    pub fn has_part(&self, part: u8) -> bool {
        (1..=32).contains(&part) && self.pcap & (1u32 << (32 - part as u32)) != 0
    }

    pub fn ht_ccap(&self) -> Option<u16> {
        if !self.has_part(15) {
            return None;
        }
        let before = (self.pcap >> (32 - 15 + 1)).count_ones() as usize;
        self.ccap.get(before).copied()
    }
}
