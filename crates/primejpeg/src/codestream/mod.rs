//! Codestream markers and main/tile header parameters.

pub mod markers;
pub mod params;
pub mod part2;

use std::collections::BTreeMap;
use std::ops::Range;

use crate::error::{Error, Result};
use crate::reader::Reader;
pub use params::*;
pub use part2::Part2;

/// A marker segment kept unparsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawSegment {
    /// Marker code.
    pub marker: u16,
    /// Offset of the marker.
    pub offset: usize,
    /// Range of the segment body, after the length field.
    pub body: Range<usize>,
}

/// Coding parameters of the main header or one tile-part header.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeaderParams {
    /// COD.
    pub cod: Option<Cod>,
    /// COC by component.
    pub coc: BTreeMap<u16, Coc>,
    /// QCD.
    pub qcd: Option<Quantization>,
    /// QCC by component.
    pub qcc: BTreeMap<u16, Qcc>,
    /// RGN by component.
    pub rgn: BTreeMap<u16, Rgn>,
    /// POC entries.
    pub poc: Vec<PocEntry>,
    /// COM segments.
    pub comments: Vec<Comment>,
    /// Part 2 segments.
    pub part2: Part2,
    /// Segments not interpreted.
    pub other: Vec<RawSegment>,
}

/// One tile-part.
#[derive(Debug, Clone, PartialEq)]
pub struct TilePart {
    /// Tile index (Isot).
    pub tile: u16,
    /// Tile-part index (TPsot).
    pub part: u8,
    /// Number of tile-parts of the tile (TNsot); 0 when not given.
    pub parts: u8,
    /// Offset of the SOT marker.
    pub offset: usize,
    /// Tile-part header parameters.
    pub header: HeaderParams,
    /// PPT segments: index (Zppt) and range of packed headers.
    pub ppt: Vec<(u8, Range<usize>)>,
    /// PLT segments: index (Zplt) and range of packet lengths.
    pub plt: Vec<(u8, Range<usize>)>,
    /// Range of the tile-part body after SOD.
    pub data: Range<usize>,
}

/// A parsed codestream: headers and tile-part positions, no entropy decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct Codestream {
    /// SIZ.
    pub siz: Siz,
    /// CAP, when present.
    pub cap: Option<Capabilities>,
    /// Main header parameters.
    pub main: HeaderParams,
    /// TLM segments: index (Ztlm) and entries.
    pub tlm: Vec<(u8, Vec<TlmEntry>)>,
    /// PLM segments: index (Zplm) and range of packet lengths.
    pub plm: Vec<(u8, Range<usize>)>,
    /// PPM segments: index (Zppm) and range of packed headers.
    pub ppm: Vec<(u8, Range<usize>)>,
    /// Component registration offsets (CRG).
    pub crg: Vec<(u16, u16)>,
    /// Tile-parts in codestream order.
    pub tile_parts: Vec<TilePart>,
    /// An EOC marker ends the codestream.
    pub has_eoc: bool,
    /// Length of the parsed input.
    pub length: usize,
    /// Damage is an error rather than skipped.
    pub strict: bool,
    /// Irreversible (9/7) synthesis in 64-bit rather than 32-bit floating point.
    pub exact: bool,
    /// Irreversible synthesis in floating point throughout, where the last level of
    /// shallow samples would else be in 16-bit fixed point.
    pub precise: bool,
    /// Detail not worth decoding: the error, in levels of an 8-bit picture and in the root
    /// mean square, that the bit-planes left undecoded in a subband may add to a sample.
    /// Zero decodes everything.
    pub tolerance: f32,
    /// Signed samples render with zero as black and the largest value as white, rather than
    /// zero as mid grey; meant for RGB and grey.
    pub true_zero: bool,
    /// Damaged tile-parts skipped while parsing.
    pub warnings: Vec<Error>,
    by_tile: Vec<Vec<u32>>,
    indexed: usize,
}

struct Segment<'a> {
    marker: u16,
    offset: usize,
    body: Reader<'a>,
    range: Range<usize>,
}

fn next_segment<'a>(r: &mut Reader<'a>) -> Result<Segment<'a>> {
    let offset = r.offset();
    let marker = r.u16()?;
    if marker < 0xFF01 {
        return Err(Error::BadMarker {
            expected: "a marker",
            found: marker,
            offset,
        });
    }
    if markers::has_no_segment(marker) {
        let body = r.sub(0, "marker")?;
        return Ok(Segment {
            marker,
            offset,
            body,
            range: r.offset()..r.offset(),
        });
    }
    let len = r.u16()? as usize;
    if len < 2 {
        return Err(Error::invalid(
            markers::name(marker),
            format!("segment length {len}"),
        ));
    }
    let start = r.offset();
    let body = r.sub(len - 2, markers::name(marker))?;
    Ok(Segment {
        marker,
        offset,
        body,
        range: start..start + len - 2,
    })
}

fn header_param(params: &mut HeaderParams, siz: &Siz, seg: &mut Segment) -> Result<bool> {
    let r = &mut seg.body;
    match seg.marker {
        markers::COD => params.cod = Some(Cod::parse(r, siz.rsiz)?),
        markers::COC => {
            let component = siz.component_index(r)?;
            let style = r.u8()?;
            let coding = ComponentCoding::parse(r, style, siz.rsiz)?;
            params.coc.insert(
                component,
                Coc {
                    component,
                    style,
                    coding,
                },
            );
        }
        markers::QCD => params.qcd = Some(Quantization::parse(r)?),
        markers::QCC => {
            let component = siz.component_index(r)?;
            params.qcc.insert(
                component,
                Qcc {
                    component,
                    quantization: Quantization::parse(r)?,
                },
            );
        }
        markers::RGN => {
            let component = siz.component_index(r)?;
            let style = r.u8()?;
            let shift = r.u8()?;
            params.rgn.insert(
                component,
                Rgn {
                    component,
                    style,
                    shift,
                },
            );
        }
        markers::POC => params
            .poc
            .extend(parse_poc(r, siz.components.len() >= 257)?),
        markers::DFS => params.part2.dfs.push(part2::parse_dfs(r)?),
        markers::ADS => params.part2.ads.push(part2::parse_ads(r)?),
        markers::ATK => params.part2.atk.push(part2::parse_atk(r)?),
        markers::CBD => params.part2.cbd = Some(part2::parse_cbd(r)?),
        markers::MCT => params.part2.mct.push(part2::parse_mct(r)?),
        markers::MCC => params.part2.mcc.push(part2::parse_mcc(r)?),
        markers::MCO => params.part2.mco = Some(part2::parse_mco(r)?),
        markers::NLT => params.part2.nlt.push(part2::parse_nlt(r)?),
        markers::DCO => params.part2.dco = Some(part2::parse_dco(r, siz.components.len())?),
        markers::VMS => params.part2.vms.push(part2::parse_vms(r)?),
        markers::COM => {
            let registration = r.u16()?;
            params.comments.push(Comment {
                registration,
                data: r.rest().to_vec(),
            });
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn next_sot(data: &[u8], from: usize) -> Option<usize> {
    data.get(from..)?
        .windows(4)
        .position(|w| w == [0xFF, 0x90, 0x00, 0x0A])
        .map(|p| from + p)
}

impl Codestream {
    /// Parses the main header and locates every tile-part, skipping damaged ones into `warnings`.
    pub fn parse(data: &[u8]) -> Result<Codestream> {
        Self::parse_with(data, false)
    }

    /// Parses a codestream, failing on the first damaged tile-part.
    pub fn parse_strict(data: &[u8]) -> Result<Codestream> {
        Self::parse_with(data, true)
    }

    pub(crate) fn parse_with(data: &[u8], strict: bool) -> Result<Codestream> {
        let mut r = Reader::new(data, "codestream");
        let first = r.u16()?;
        if first != markers::SOC {
            return Err(Error::BadMarker {
                expected: "SOC",
                found: first,
                offset: 0,
            });
        }
        let mut seg = next_segment(&mut r)?;
        if seg.marker != markers::SIZ {
            return Err(Error::BadMarker {
                expected: "SIZ",
                found: seg.marker,
                offset: seg.offset,
            });
        }
        let siz = Siz::parse(&mut seg.body)?;
        let mut cs = Codestream {
            siz,
            cap: None,
            main: HeaderParams::default(),
            tlm: Vec::new(),
            plm: Vec::new(),
            ppm: Vec::new(),
            crg: Vec::new(),
            tile_parts: Vec::new(),
            has_eoc: false,
            length: data.len(),
            strict,
            exact: false,
            precise: false,
            tolerance: 0.0,
            true_zero: false,
            warnings: Vec::new(),
            by_tile: Vec::new(),
            indexed: 0,
        };

        loop {
            if r.is_empty() {
                // A codestream that stops after a main header with all a picture needs is a
                // picture with none of its tiles, as one cut anywhere later is one with some.
                if strict || cs.main.cod.is_none() || cs.main.qcd.is_none() {
                    return Err(Error::Truncated {
                        what: "main header",
                        offset: r.offset(),
                    });
                }
                break;
            }
            if r.peek_u16() == Some(markers::SOT) {
                break;
            }
            let mut seg = next_segment(&mut r)?;
            if header_param(&mut cs.main, &cs.siz, &mut seg)? {
                continue;
            }
            match seg.marker {
                markers::CAP => cs.cap = Some(Capabilities::parse(&mut seg.body)?),
                markers::TLM => cs.tlm.push(parse_tlm(&mut seg.body)?),
                markers::PLM => {
                    let z = seg.body.u8()?;
                    cs.plm.push((z, seg.range.start + 1..seg.range.end));
                }
                markers::PPM => {
                    let z = seg.body.u8()?;
                    cs.ppm.push((z, seg.range.start + 1..seg.range.end));
                }
                markers::CRG => {
                    for _ in 0..cs.siz.components.len() {
                        let x = seg.body.u16()?;
                        let y = seg.body.u16()?;
                        cs.crg.push((x, y));
                    }
                }
                markers::SOD | markers::EOC | markers::SOC => {
                    return Err(Error::BadMarker {
                        expected: "a main header marker",
                        found: seg.marker,
                        offset: seg.offset,
                    });
                }
                _ => cs.main.other.push(RawSegment {
                    marker: seg.marker,
                    offset: seg.offset,
                    body: seg.range.clone(),
                }),
            }
        }
        match &cs.main.cod {
            Some(cod) => cs.siz.take_overlap(cod.coding.sso)?,
            None => return Err(Error::invalid("main header", "COD is missing")),
        }
        if cs.main.qcd.is_none() {
            return Err(Error::invalid("main header", "QCD is missing"));
        }

        let tile_count = cs.siz.tile_count();
        let mut lost = Vec::new();
        while !r.is_empty() {
            let offset = r.offset();
            let mut next = r.clone();
            let part = match r.peek_u16() {
                Some(markers::EOC) => {
                    cs.has_eoc = true;
                    break;
                }
                Some(markers::SOT) => cs.read_tile_part(&mut next, data.len(), tile_count),
                Some(found) => Err(Error::BadMarker {
                    expected: "SOT or EOC",
                    found,
                    offset,
                }),
                None => Err(Error::Truncated {
                    what: "codestream",
                    offset,
                }),
            };
            match part {
                Ok(part) if lost.contains(&part.tile) => {
                    cs.warnings.push(Error::invalid(
                        "tile-part",
                        format!("{} of tile {} follows a damaged one", part.part, part.tile),
                    ));
                    r = next;
                }
                Ok(part) => {
                    cs.tile_parts.push(part);
                    r = next;
                }
                Err(e) if strict => return Err(e),
                Err(e) => {
                    cs.warnings.push(e);
                    if r.peek_u16() == Some(markers::SOT) {
                        lost.extend(
                            data.get(offset + 4..offset + 6)
                                .map(|t| u16::from_be_bytes([t[0], t[1]])),
                        );
                    }
                    let Some(sot) = next_sot(data, offset + 2) else {
                        break;
                    };
                    r = Reader::new(data, "codestream");
                    r.bytes(sot)?;
                }
            }
        }
        if cs.tile_parts.is_empty() {
            let none = Error::invalid("codestream", "no tile-parts");
            if strict {
                return Err(none);
            }
            cs.warnings.push(none);
        }
        let tiles = cs.tile_parts.iter().map(|p| p.tile as usize + 1).max();
        cs.by_tile = vec![Vec::new(); tiles.unwrap_or(0)];
        for (i, p) in cs.tile_parts.iter().enumerate() {
            cs.by_tile[p.tile as usize].push(i as u32);
        }
        cs.indexed = cs.tile_parts.len();
        Ok(cs)
    }

    /// Positions in `tile_parts` of the tile-parts of `tile`, in codestream order.
    pub fn part_indices(&self, tile: u32) -> Vec<usize> {
        if self.indexed != self.tile_parts.len() {
            return (0..self.tile_parts.len())
                .filter(|&i| self.tile_parts[i].tile as u32 == tile)
                .collect();
        }
        self.by_tile
            .get(tile as usize)
            .map_or_else(Vec::new, |v| v.iter().map(|&i| i as usize).collect())
    }

    /// The tile-parts of `tile`, in codestream order.
    pub fn parts(&self, tile: u32) -> impl Iterator<Item = &TilePart> + '_ {
        self.part_indices(tile)
            .into_iter()
            .map(|i| &self.tile_parts[i])
    }

    fn read_tile_part(
        &mut self,
        r: &mut Reader,
        total: usize,
        tile_count: u64,
    ) -> Result<TilePart> {
        let offset = r.offset();
        let mut sot = next_segment(r)?;
        if sot.range.len() != 8 {
            return Err(Error::invalid(
                "SOT",
                format!("segment length {}", sot.range.len() + 2),
            ));
        }
        let tile = sot.body.u16()?;
        let psot = sot.body.u32()? as usize;
        let part = sot.body.u8()?;
        let parts = sot.body.u8()?;
        if tile as u64 >= tile_count {
            return Err(Error::invalid(
                "SOT",
                format!("tile {tile} of {tile_count}"),
            ));
        }
        let mut tp = TilePart {
            tile,
            part,
            parts,
            offset,
            header: HeaderParams::default(),
            ppt: Vec::new(),
            plt: Vec::new(),
            data: 0..0,
        };
        loop {
            let mut seg = next_segment(r)?;
            if seg.marker == markers::SOD {
                break;
            }
            if header_param(&mut tp.header, &self.siz, &mut seg)? {
                continue;
            }
            match seg.marker {
                markers::PPT => {
                    let z = seg.body.u8()?;
                    tp.ppt.push((z, seg.range.start + 1..seg.range.end));
                }
                markers::PLT => {
                    let z = seg.body.u8()?;
                    tp.plt.push((z, seg.range.start + 1..seg.range.end));
                }
                markers::SOT | markers::EOC | markers::SOC | markers::SIZ => {
                    return Err(Error::BadMarker {
                        expected: "a tile-part header marker",
                        found: seg.marker,
                        offset: seg.offset,
                    });
                }
                _ => tp.header.other.push(RawSegment {
                    marker: seg.marker,
                    offset: seg.offset,
                    body: seg.range.clone(),
                }),
            }
        }
        let start = r.offset();
        let end = if psot == 0 {
            let mut end = total;
            if total >= 2
                && total - 2 >= start
                && let Some(eoc) = r.clone().rest().get(total - 2 - start..)
                && eoc == [0xFF, 0xD9]
            {
                end = total - 2;
            }
            end
        } else {
            offset
                .checked_add(psot)
                .filter(|&e| e >= start)
                .ok_or_else(|| {
                    Error::invalid(
                        "SOT",
                        format!("tile-part length {psot} is shorter than its header"),
                    )
                })?
        };
        if end > total {
            let cut = Error::Truncated {
                what: "tile-part data",
                offset: total,
            };
            if self.strict {
                return Err(cut);
            }
            self.warnings.push(cut);
        }
        let end = end.min(total);
        r.bytes(end - start)?;
        tp.data = start..end;
        Ok(tp)
    }

    /// Coding parameters of `component` in `tile` (or the main header for `None`) after COD/COC precedence.
    pub fn coding_for(&self, tile: Option<u16>, component: u16) -> &ComponentCoding {
        let headers: Vec<_> = tile
            .into_iter()
            .flat_map(|t| self.parts(t as u32))
            .map(|p| &p.header)
            .collect();
        for h in &headers {
            if let Some(c) = h.coc.get(&component) {
                return &c.coding;
            }
        }
        for h in headers {
            if let Some(c) = &h.cod {
                return &c.coding;
            }
        }
        if let Some(c) = self.main.coc.get(&component) {
            return &c.coding;
        }
        &self
            .main
            .cod
            .as_ref()
            .expect("COD checked during parse")
            .coding
    }

    /// Number of distinct tiles with at least one tile-part.
    pub fn tiles_seen(&self) -> usize {
        let mut seen: Vec<u16> = self.tile_parts.iter().map(|p| p.tile).collect();
        seen.sort_unstable();
        seen.dedup();
        seen.len()
    }
}
