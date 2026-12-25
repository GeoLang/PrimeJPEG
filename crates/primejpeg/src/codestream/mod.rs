//! Codestream markers and main/tile header parameters.

pub mod markers;
pub mod params;
pub mod part2;

use std::collections::BTreeMap;
use std::ops::Range;

use std::fs::File;
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::io::source;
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
    pub(crate) main_header_end: usize,
    by_tile: Vec<Vec<u32>>,
    indexed: usize,
    walk: SotWalk,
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

// hercules: 12 byte reads take 0.4 to 1 us from the page cache and about 90 us from nvme
const SLOW_READ: Duration = Duration::from_micros(20);

// japan: one cached 12 byte ReadFile in a thousand takes over 20 us, never two in a row
const SLOW_READS_BEFORE_WINDOWS: u32 = 3;

// windows made TCI cold regions (43 KB tile-parts) 2.5x faster and 650 KB tile-parts slower
const WINDOW_BYTES: usize = 256 << 10;

const FIRST_READ_BYTES: usize = 4096;

// linux with the hpet clock takes 1.3 us for each clock read, as long as a cached header read
const CACHED_READS_PER_TIMING: usize = 16;

#[derive(Debug, Clone, Copy, Default)]
struct ReadCounts {
    reads: usize,
    header_bytes: usize,
    consecutive_slow_reads: u32,
    parts: usize,
    part_bytes: usize,
}

#[derive(Debug, Clone)]
struct SotWalk {
    next_sot: usize,
    finished: bool,
    ends_with_eoc: bool,
    seeks_with_tlm: bool,
    damaged_tiles: Vec<u16>,
    counts: ReadCounts,
}

impl PartialEq for SotWalk {
    fn eq(&self, other: &Self) -> bool {
        // disk read times differ between two parses of the same file
        let SotWalk {
            next_sot,
            finished,
            ends_with_eoc,
            seeks_with_tlm,
            damaged_tiles,
            counts: _,
        } = self;
        *next_sot == other.next_sot
            && *finished == other.finished
            && *ends_with_eoc == other.ends_with_eoc
            && *seeks_with_tlm == other.seeks_with_tlm
            && *damaged_tiles == other.damaged_tiles
    }
}

struct HeaderReads<'d> {
    data: &'d [u8],
    file: Option<(File, u64)>,
    held: Vec<u8>,
    held_start: usize,
    counts: ReadCounts,
}

impl<'d> HeaderReads<'d> {
    fn new(data: &'d [u8], counts: ReadCounts) -> Self {
        HeaderReads {
            data,
            // linux reads megabytes around each page fault in a cold mapped file
            file: source::mapped_file(data),
            held: Vec::new(),
            held_start: 0,
            counts,
        }
    }

    fn header_read_bytes(&self) -> usize {
        match self.counts.header_bytes {
            0 => FIRST_READ_BYTES,
            longest => longest.next_multiple_of(256),
        }
    }

    fn bytes(&mut self, start: usize, len: usize) -> Result<&[u8]> {
        let len = len.min(self.data.len().saturating_sub(start));
        let Some((file, base)) = &self.file else {
            return Ok(&self.data[start..start + len]);
        };
        let held = start >= self.held_start && start + len <= self.held_start + self.held.len();
        if !held {
            let counts = &self.counts;
            let short_parts =
                counts.parts > 0 && counts.part_bytes / counts.parts < WINDOW_BYTES / 2;
            let window_len = WINDOW_BYTES.min(self.data.len() - start);
            let slow = counts.consecutive_slow_reads >= SLOW_READS_BEFORE_WINDOWS;
            let window = short_parts && slow && len <= window_len;
            self.held.resize(if window { window_len } else { len }, 0);
            let counts = &mut self.counts;
            let timed = !window
                && (counts.consecutive_slow_reads > 0
                    || counts.reads.is_multiple_of(CACHED_READS_PER_TIMING));
            counts.reads += 1;
            let started = timed.then(Instant::now);
            source::read_exact_at(file, &mut self.held, base + start as u64)?;
            self.held_start = start;
            if let Some(started) = started {
                let slow_read = started.elapsed() > SLOW_READ;
                counts.consecutive_slow_reads = if slow_read {
                    counts.consecutive_slow_reads + 1
                } else {
                    0
                };
            }
        }
        let from = start - self.held_start;
        Ok(&self.held[from..from + len])
    }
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
        let mut cs = Self::parse_main_header(data, strict)?;
        cs.walk_all(data)?;
        Ok(cs)
    }

    pub(crate) fn parse_main_header(data: &[u8], strict: bool) -> Result<Codestream> {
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
            main_header_end: 0,
            by_tile: Vec::new(),
            indexed: 0,
            walk: SotWalk {
                next_sot: 0,
                finished: false,
                ends_with_eoc: false,
                seeks_with_tlm: false,
                damaged_tiles: Vec::new(),
                counts: ReadCounts::default(),
            },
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

        let mut reads = HeaderReads::new(data, ReadCounts::default());
        cs.walk.ends_with_eoc = data.len() >= 2 && reads.bytes(data.len() - 2, 2)? == [0xFF, 0xD9];
        cs.main_header_end = r.offset();
        cs.walk.next_sot = r.offset();
        // PPM and PLM list packets by the order of all tile-parts in the file
        cs.walk.seeks_with_tlm = !cs.tlm.is_empty() && cs.ppm.is_empty() && cs.plm.is_empty();
        Ok(cs)
    }

    pub(crate) fn walk_all(&mut self, data: &[u8]) -> Result<()> {
        self.forget_tlm_tiles();
        self.walk_until(data, |_| false)
    }

    fn forget_tlm_tiles(&mut self) {
        if self.walk.seeks_with_tlm {
            self.walk.seeks_with_tlm = false;
            self.tile_parts.clear();
            self.by_tile.clear();
            self.indexed = 0;
        }
    }

    pub(crate) fn walk_through(&mut self, data: &[u8], tiles: &[u32]) -> Result<()> {
        if !self.walk.seeks_with_tlm {
            return self.walk_sequentially(data, tiles);
        }
        match self.tile_parts_from_tlm(data, tiles) {
            Ok(parts) => {
                parts.into_iter().for_each(|part| self.push_part(part));
                Ok(())
            }
            Err(e) if self.strict => Err(e),
            Err(e) => {
                self.warnings.push(e);
                let mut wanted: Vec<u32> = (0..self.by_tile.len() as u32)
                    .filter(|&t| self.tile_walked(t))
                    .chain(tiles.iter().copied())
                    .collect();
                wanted.sort_unstable();
                wanted.dedup();
                self.forget_tlm_tiles();
                self.walk_sequentially(data, &wanted)
            }
        }
    }

    fn tile_parts_from_tlm(&self, data: &[u8], tiles: &[u32]) -> Result<Vec<TilePart>> {
        let mut segments: Vec<_> = self.tlm.iter().collect();
        segments.sort_by_key(|(index, _)| *index);
        let mut wanted: BTreeMap<u32, Vec<Range<usize>>> = tiles
            .iter()
            .filter(|&&t| !self.tile_walked(t))
            .map(|&t| (t, Vec::new()))
            .collect();
        let mut end = self.walk.next_sot;
        for (i, entry) in segments.into_iter().flat_map(|(_, e)| e).enumerate() {
            let start = end;
            end = start.saturating_add(entry.length as usize);
            let tile = entry.tile.map_or(i as u32, u32::from);
            if let Some(ranges) = wanted.get_mut(&tile) {
                ranges.push(start..end);
            }
        }
        let mut reads = HeaderReads::new(data, self.walk.counts);
        if end != data.len() && (end > data.len() || reads.bytes(end, 2)? != [0xFF, 0xD9]) {
            return Err(Error::invalid(
                "TLM",
                format!("tile-parts end at {end} of {} bytes", data.len()),
            ));
        }
        let tile_count = self.siz.tile_count();
        let mut parts = Vec::new();
        for (tile, ranges) in wanted {
            if ranges.is_empty() {
                return Err(Error::invalid(
                    "TLM",
                    format!("no tile-part of tile {tile}"),
                ));
            }
            for (k, range) in ranges.iter().enumerate() {
                let ends_with_eoc = self.walk.ends_with_eoc;
                let part = self
                    .tile_part_at(&mut reads, range.start, ends_with_eoc, tile_count)
                    .ok()
                    .filter(|p| {
                        p.tile as u32 == tile
                            && p.part as usize == k
                            && p.data.end == range.end
                            && (p.parts == 0 || p.parts as usize == ranges.len())
                    })
                    .ok_or_else(|| {
                        let at = range.start;
                        let what = format!("tile-part {k} of tile {tile} is not at {at}");
                        Error::invalid("TLM", what)
                    })?;
                parts.push(part);
            }
        }
        Ok(parts)
    }

    fn walk_sequentially(&mut self, data: &[u8], tiles: &[u32]) -> Result<()> {
        let mut missing = tiles.iter().filter(|&&t| !self.tile_walked(t)).count();
        if missing == 0 {
            return Ok(());
        }
        self.walk_until(data, |cs| {
            let part = cs
                .tile_parts
                .last()
                .expect("called after a tile-part is added");
            let walked = cs.by_tile[part.tile as usize].len();
            if walked == part.parts as usize && tiles.binary_search(&(part.tile as u32)).is_ok() {
                missing -= 1;
            }
            missing == 0
        })
    }

    pub(crate) fn tile_walked(&self, tile: u32) -> bool {
        if self.walk.finished {
            return true;
        }
        let Some(parts) = self.by_tile.get(tile as usize) else {
            return false;
        };
        if self.walk.seeks_with_tlm {
            return !parts.is_empty();
        }
        parts.last().is_some_and(|&i| {
            let expected = self.tile_parts[i as usize].parts as usize;
            expected != 0 && parts.len() >= expected
        })
    }

    fn walk_until(&mut self, data: &[u8], mut done: impl FnMut(&Codestream) -> bool) -> Result<()> {
        if self.walk.finished {
            return Ok(());
        }
        let tile_count = self.siz.tile_count();
        let ends_with_eoc = self.walk.ends_with_eoc;
        let mut reads = HeaderReads::new(data, self.walk.counts);
        let mut offset = self.walk.next_sot;
        while offset < data.len() {
            let head = reads.bytes(offset, reads.header_read_bytes())?;
            let marker = head.get(..2).map(|m| u16::from_be_bytes([m[0], m[1]]));
            let tile = head.get(4..6).map(|t| u16::from_be_bytes([t[0], t[1]]));
            let part = match marker {
                Some(markers::EOC) => {
                    self.has_eoc = true;
                    offset = data.len();
                    break;
                }
                Some(markers::SOT) => self
                    .tile_part_at(&mut reads, offset, ends_with_eoc, tile_count)
                    .and_then(|part| self.cut_to_length(part, data.len())),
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
                Ok(part) if self.walk.damaged_tiles.contains(&part.tile) => {
                    self.warnings.push(Error::invalid(
                        "tile-part",
                        format!("{} of tile {} follows a damaged one", part.part, part.tile),
                    ));
                    offset = part.data.end;
                }
                Ok(part) => {
                    reads.counts.parts += 1;
                    reads.counts.header_bytes =
                        reads.counts.header_bytes.max(part.data.start - offset);
                    reads.counts.part_bytes += part.data.end - offset;
                    offset = part.data.end;
                    self.push_part(part);
                    if done(self) {
                        break;
                    }
                }
                Err(e) if self.strict => return Err(e),
                Err(e) => {
                    self.warnings.push(e);
                    if marker == Some(markers::SOT) {
                        self.walk.damaged_tiles.extend(tile);
                    }
                    let Some(sot) = next_sot(data, offset + 2) else {
                        offset = data.len();
                        break;
                    };
                    offset = sot;
                }
            }
        }
        self.walk.next_sot = offset;
        self.walk.counts = reads.counts;
        if offset < data.len() {
            return Ok(());
        }
        self.walk.finished = true;
        if self.tile_parts.is_empty() {
            let none = Error::invalid("codestream", "no tile-parts");
            if self.strict {
                return Err(none);
            }
            self.warnings.push(none);
        }
        Ok(())
    }

    fn push_part(&mut self, part: TilePart) {
        let tile = part.tile as usize;
        if self.by_tile.len() <= tile {
            self.by_tile.resize(tile + 1, Vec::new());
        }
        self.by_tile[tile].push(self.tile_parts.len() as u32);
        self.tile_parts.push(part);
        self.indexed = self.tile_parts.len();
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
        &self,
        r: &mut Reader,
        total: usize,
        ends_with_eoc: bool,
        tile_count: u64,
    ) -> Result<TilePart> {
        let offset = r.offset();
        let mut sot = next_segment(r)?;
        if sot.marker != markers::SOT {
            return Err(Error::BadMarker {
                expected: "SOT",
                found: sot.marker,
                offset,
            });
        }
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
            match ends_with_eoc && total - 2 >= start {
                true => total - 2,
                false => total,
            }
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
        tp.data = start..end;
        Ok(tp)
    }

    fn tile_part_at(
        &self,
        reads: &mut HeaderReads,
        offset: usize,
        ends_with_eoc: bool,
        tile_count: u64,
    ) -> Result<TilePart> {
        let total = reads.data.len();
        let mut len = reads.header_read_bytes();
        loop {
            let bytes = reads.bytes(offset, len)?;
            let short = offset + bytes.len() < total;
            let mut r = Reader::at(bytes, offset, "codestream");
            match self.read_tile_part(&mut r, total, ends_with_eoc, tile_count) {
                Err(Error::Truncated { .. }) if short => len *= 2,
                result => return result,
            }
        }
    }

    fn cut_to_length(&mut self, mut tp: TilePart, total: usize) -> Result<TilePart> {
        if tp.data.end > total {
            let cut = Error::Truncated {
                what: "tile-part data",
                offset: total,
            };
            if self.strict {
                return Err(cut);
            }
            self.warnings.push(cut);
            tp.data.end = total;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Source;

    #[test]
    fn equality_ignores_read_times() {
        let image = crate::decode::Image {
            components: vec![crate::decode::Component {
                width: 8,
                height: 8,
                precision: 8,
                signed: false,
                data: vec![0; 64],
            }],
        };
        let bytes = crate::encode::encode(&image, &crate::encode::Options::default()).unwrap();
        let cs = Codestream::parse(&bytes).unwrap();
        let mut slow = cs.clone();
        slow.walk.counts.consecutive_slow_reads += 1;
        assert_eq!(slow, cs);
        slow.walk.next_sot += 1;
        assert_ne!(slow, cs);
    }

    #[test]
    fn header_reads_from_windows_match_the_mapped_bytes() {
        let bytes: Vec<u8> = (0..3 * WINDOW_BYTES + 100)
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        let path = std::env::temp_dir().join(format!("primejpeg-windows-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let source = Source::open(&path).unwrap();
        let counts = ReadCounts {
            consecutive_slow_reads: SLOW_READS_BEFORE_WINDOWS,
            parts: 1,
            part_bytes: 1,
            ..ReadCounts::default()
        };
        let mut reads = HeaderReads::new(&source, counts);
        assert!(reads.file.is_some());
        let ends = [WINDOW_BYTES - 6, WINDOW_BYTES + 100, 3 * WINDOW_BYTES + 90];
        for (start, len) in [
            (10, 12),
            (5000, 4096),
            (ends[0], 12),
            (ends[1], 4096),
            (ends[2], 4096),
        ] {
            let end = (start + len).min(bytes.len());
            assert_eq!(
                reads.bytes(start, len).unwrap(),
                &bytes[start..end],
                "{start}+{len}"
            );
        }
        drop(source);
        std::fs::remove_file(&path).unwrap();
    }
}
