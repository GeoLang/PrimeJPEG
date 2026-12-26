use std::ops::Range;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::reader::Reader;

pub const SIGNATURE: [u8; 12] = [
    0, 0, 0, 0x0C, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

const SUPERBOXES: [&[u8; 4]; 14] = [
    b"jp2h", b"res ", b"uinf", b"asoc", b"jpch", b"jplh", b"cgrp", b"ftbl", b"drep", b"dtbl",
    b"comp", b"jclx", b"j2cx", b"grp ",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JBox {
    pub kind: [u8; 4],
    pub offset: usize,
    pub payload: Range<usize>,
    pub children: Vec<JBox>,
}

impl JBox {
    pub fn kind_str(&self) -> String {
        self.kind
            .iter()
            .map(|&b| {
                if b.is_ascii_graphic() || b == b' ' {
                    b as char
                } else {
                    '?'
                }
            })
            .collect()
    }

    pub fn find<'b>(&'b self, kind: &[u8; 4]) -> Option<&'b JBox> {
        self.children.iter().find(|b| &b.kind == kind)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageHeader {
    pub height: u32,
    pub width: u32,
    pub components: u16,
    pub bits: u8,
    pub compression: u8,
    pub colourspace_unknown: bool,
    pub ipr: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Colour {
    Enumerated {
        precedence: u8,
        approx: u8,
        space: u32,
        params: Range<usize>,
    },
    Icc {
        method: u8,
        precedence: u8,
        approx: u8,
        profile: Range<usize>,
    },
    Other {
        method: u8,
        precedence: u8,
        approx: u8,
        body: Range<usize>,
    },
}

impl Colour {
    pub fn precedence(&self) -> i8 {
        match self {
            Colour::Enumerated { precedence, .. }
            | Colour::Icc { precedence, .. }
            | Colour::Other { precedence, .. } => *precedence as i8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Depth {
    pub bits: u8,
    pub signed: bool,
}

impl Depth {
    fn from_byte(b: u8) -> Depth {
        Depth {
            bits: (b & 0x7F) + 1,
            signed: b & 0x80 != 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Palette {
    pub entries: u16,
    pub columns: Vec<Depth>,
    pub values: Vec<Vec<i32>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mapping {
    pub component: u16,
    pub palette_column: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelKind {
    Colour,
    Opacity,
    PremultipliedOpacity,
    Unspecified(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelDef {
    pub channel: u16,
    pub kind: ChannelKind,
    pub association: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resolution {
    pub vertical: (u16, u16, i8),
    pub horizontal: (u16, u16, i8),
}

fn fraction(v: f64) -> (u16, u16, i8) {
    let mut best = (0u16, 1u16, 0i8);
    let mut miss = f64::INFINITY;
    for d in [1u16, 127] {
        for e in -9i8..=9 {
            let n = (v * d as f64 / 10f64.powi(e as i32)).round();
            if !(1.0..=65535.0).contains(&n) {
                continue;
            }
            let err = (n / d as f64 * 10f64.powi(e as i32) - v).abs();
            if err < miss {
                (best, miss) = ((n as u16, d, e), err);
            }
        }
    }
    best
}

impl Resolution {
    pub fn from_per_metre(h: f64, v: f64) -> Resolution {
        Resolution {
            vertical: fraction(v),
            horizontal: fraction(h),
        }
    }

    pub fn per_metre(&self) -> (f64, f64) {
        let f = |(n, d, e): (u16, u16, i8)| {
            if d == 0 {
                0.0
            } else {
                n as f64 / d as f64 * 10f64.powi(e as i32)
            }
        };
        (f(self.horizontal), f(self.vertical))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Integer,
    Mantissa,
    Exponent,
    Fixed(u16),
    Float(u16),
    Reserved(u16),
}

impl PixelFormat {
    fn from_u16(v: u16) -> PixelFormat {
        match (v >> 12, v & 0xFFF) {
            (0, 0) => PixelFormat::Integer,
            (1, 0) => PixelFormat::Mantissa,
            (2, 0) => PixelFormat::Exponent,
            (3, f) => PixelFormat::Fixed(f),
            (4, m) => PixelFormat::Float(m),
            _ => PixelFormat::Reserved(v),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opacity {
    LastChannel,
    Premultiplied,
    ChromaKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Registration {
    pub codestream: u16,
    pub scale: (u8, u8),
    pub offset: (u8, u8),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registrations {
    pub grid: (u16, u16),
    entries: Arc<[Registration]>,
    moved_from: u16,
    moved_by: u16,
}

impl Registrations {
    pub fn new(grid: (u16, u16), entries: Vec<Registration>) -> Registrations {
        Registrations {
            grid,
            entries: entries.into(),
            moved_from: 0,
            moved_by: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = Registration> + '_ {
        self.entries.iter().map(|&entry| match entry.codestream {
            c if c >= self.moved_from => Registration {
                codestream: c + self.moved_by,
                ..entry
            },
            _ => entry,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CodestreamHeader {
    pub image: Option<ImageHeader>,
    pub depths: Arc<[Depth]>,
    pub palette: Option<Arc<Palette>>,
    pub mapping: Option<Arc<[Mapping]>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Layer {
    pub colours: Arc<[Colour]>,
    pub channels: Option<Arc<[ChannelDef]>>,
    pub opacity: Option<Opacity>,
    pub formats: Option<Arc<[(u16, PixelFormat)]>>,
    pub registration: Option<Registrations>,
    pub capture: Option<Resolution>,
    pub display: Option<Resolution>,
}

impl Layer {
    pub fn codestreams(&self, index: usize) -> Vec<u16> {
        match &self.registration {
            Some(r) if !r.is_empty() => r.iter().map(|r| r.codestream).collect(),
            _ => vec![index as u16],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stream {
    Box(Range<usize>),
    Fragments(Vec<Range<usize>>),
    External(Vec<(Option<Arc<str>>, u64, u64)>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Requirements {
    pub standard: Vec<u16>,
    pub vendor: Vec<[u8; 16]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Meta {
    Xml(String),
    Uuid { id: [u8; 16], data: Range<usize> },
    UuidInfo { ids: Vec<[u8; 16]>, url: String },
    Label(String),
    Numbers(Vec<u32>),
    Association(Vec<Meta>),
    Regions(Vec<RegionDesc>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionDesc {
    pub coded: bool,
    pub kind: u8,
    pub priority: u8,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

fn boxed(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
    out.extend(kind);
    out.extend(body);
    out
}

pub fn label_box(text: &str) -> Vec<u8> {
    boxed(b"lbl ", text.as_bytes())
}

pub fn xml_box(text: &str) -> Vec<u8> {
    boxed(b"xml ", text.as_bytes())
}

pub fn numbers_box(numbers: &[u32]) -> Vec<u8> {
    boxed(
        b"nlst",
        &numbers
            .iter()
            .flat_map(|n| n.to_be_bytes())
            .collect::<Vec<_>>(),
    )
}

pub fn regions_box(regions: &[RegionDesc]) -> Vec<u8> {
    let mut body = vec![regions.len() as u8];
    for r in regions {
        body.extend([r.coded as u8, r.kind, r.priority]);
        for v in [r.x, r.y, r.width, r.height] {
            body.extend(v.to_be_bytes());
        }
    }
    boxed(b"roid", &body)
}

pub fn association_box(children: &[Vec<u8>]) -> Vec<u8> {
    boxed(b"asoc", &children.concat())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Jp2 {
    pub brand: [u8; 4],
    pub minor_version: u32,
    pub compatible: Vec<[u8; 4]>,
    pub boxes: Vec<JBox>,
    pub header: Option<ImageHeader>,
    pub colours: Arc<[Colour]>,
    pub requirements: Option<Requirements>,
    pub codestreams: Vec<Stream>,
    pub codestream_headers: Vec<CodestreamHeader>,
    pub layers: Vec<Layer>,
    pub metadata: Vec<Meta>,
    pub containers: Vec<Container>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Container {
    pub first_layer: usize,
    pub groups: Vec<(usize, usize)>,
    pub repeats: usize,
    pub threads: Vec<Vec<JBox>>,
    pub life_start: u32,
}

impl Container {
    pub fn width(&self) -> usize {
        self.groups.iter().map(|g| g.1).sum()
    }

    pub fn layer(&self, g: usize, i: usize) -> Option<usize> {
        let &(first, n) = self.groups.get(g)?;
        let (r, j) = (i / n.max(1), i % n.max(1));
        (r < self.repeats).then(|| self.first_layer + r * self.width() + first + j)
    }
}

pub fn is_jp2(data: &[u8]) -> bool {
    data.starts_with(&SIGNATURE)
}

fn read_boxes(r: &mut Reader, depth: u32) -> Result<Vec<JBox>> {
    if depth > 32 {
        return Err(Error::invalid("box tree", "nested more than 32 levels"));
    }
    let mut out = Vec::new();
    while !r.is_empty() {
        // Fewer bytes than a box header are no box: the end of a file with something after
        // it, or of a box whose stated length is a little off.
        if r.remaining() < 8 {
            break;
        }
        let offset = r.offset();
        let lbox = r.u32()? as u64;
        let mut kind = [0u8; 4];
        kind.copy_from_slice(r.bytes(4)?);
        let (header, length) = match lbox {
            0 => (8u64, 8 + r.remaining() as u64),
            1 => (16u64, r.u64()?),
            n => (8u64, n),
        };
        if length < header {
            return Err(Error::invalid(
                "box",
                format!(
                    "'{}' at byte {offset} has length {length}",
                    String::from_utf8_lossy(&kind)
                ),
            ));
        }
        let mut body_len =
            usize::try_from(length - header).map_err(|_| Error::invalid("box", "too large"))?;
        if body_len > r.remaining() {
            if depth == 0 && &kind != b"jp2c" && !out.is_empty() {
                break;
            }
            if &kind == b"jp2c" || depth > 0 {
                body_len = r.remaining();
            }
        }
        let mut body = r.sub(body_len, "box")?;
        let payload = body.offset()..body.offset() + body_len;
        let children = if &kind == b"dtbl" && body_len >= 2 {
            // A count of data references comes before them.
            let mut after = body.clone();
            after.bytes(2)?;
            read_boxes(&mut after, depth + 1)
                .ok()
                .filter(|c| c.iter().any(|b| &b.kind == b"url "))
                .map_or_else(|| read_boxes(&mut body, depth + 1), Ok)?
        } else if SUPERBOXES.contains(&&kind) {
            read_boxes(&mut body, depth + 1)?
        } else {
            Vec::new()
        };
        out.push(JBox {
            kind,
            offset,
            payload,
            children,
        });
    }
    Ok(out)
}

fn fourcc(r: &mut Reader) -> Result<[u8; 4]> {
    let mut c = [0u8; 4];
    c.copy_from_slice(r.bytes(4)?);
    Ok(c)
}

fn uuid(r: &mut Reader) -> Result<[u8; 16]> {
    let mut c = [0u8; 16];
    c.copy_from_slice(r.bytes(16)?);
    Ok(c)
}

fn image_header(data: &[u8], b: &JBox) -> Result<ImageHeader> {
    let mut r = Reader::new(&data[b.payload.clone()], "ihdr");
    Ok(ImageHeader {
        height: r.u32()?,
        width: r.u32()?,
        components: r.u16()?,
        bits: r.u8()?,
        compression: r.u8()?,
        colourspace_unknown: r.u8()? != 0,
        ipr: r.u8()? != 0,
    })
}

fn colour(data: &[u8], b: &JBox) -> Result<Colour> {
    let mut r = Reader::new(&data[b.payload.clone()], "colr");
    let method = r.u8()?;
    let precedence = r.u8()?;
    let approx = r.u8()?;
    let rest = b.payload.start + 3..b.payload.end;
    Ok(match method {
        1 => Colour::Enumerated {
            precedence,
            approx,
            space: r.u32()?,
            params: b.payload.start + 7..b.payload.end,
        },
        2 | 3 => Colour::Icc {
            method,
            precedence,
            approx,
            profile: rest,
        },
        _ => Colour::Other {
            method,
            precedence,
            approx,
            body: rest,
        },
    })
}

fn palette(data: &[u8], b: &JBox) -> Result<Palette> {
    let mut r = Reader::new(&data[b.payload.clone()], "pclr");
    let entries = r.u16()?;
    let n = r.u8()?;
    if entries == 0 || entries > 1024 || n == 0 {
        return Err(Error::invalid(
            "pclr",
            format!("{entries} entries, {n} columns"),
        ));
    }
    let columns: Vec<Depth> = (0..n)
        .map(|_| r.u8().map(Depth::from_byte))
        .collect::<Result<_>>()?;
    if columns.iter().any(|d| d.bits > 32) {
        return Err(Error::invalid("pclr", "column deeper than 32 bits"));
    }
    let mut values = vec![Vec::with_capacity(entries as usize); n as usize];
    for _ in 0..entries {
        for (c, d) in columns.iter().enumerate() {
            let bytes = r.bytes((d.bits as usize).div_ceil(8))?;
            let mut v = bytes.iter().fold(0u64, |a, &x| (a << 8) | x as u64);
            v &= (1u64 << d.bits) - 1;
            let v = if d.signed && v >> (d.bits - 1) != 0 {
                v as i64 - (1i64 << d.bits)
            } else {
                v as i64
            };
            values[c].push(v as i32);
        }
    }
    Ok(Palette {
        entries,
        columns,
        values,
    })
}

fn mapping(data: &[u8], b: &JBox) -> Result<Vec<Mapping>> {
    let mut r = Reader::new(&data[b.payload.clone()], "cmap");
    let mut out = Vec::new();
    while r.remaining() >= 4 {
        let component = r.u16()?;
        let kind = r.u8()?;
        let column = r.u8()?;
        out.push(Mapping {
            component,
            palette_column: (kind == 1).then_some(column),
        });
    }
    Ok(out)
}

fn channels(data: &[u8], b: &JBox) -> Result<Vec<ChannelDef>> {
    let mut r = Reader::new(&data[b.payload.clone()], "cdef");
    let n = r.u16()?;
    (0..n)
        .map(|_| {
            let channel = r.u16()?;
            let kind = match r.u16()? {
                0 => ChannelKind::Colour,
                1 => ChannelKind::Opacity,
                2 => ChannelKind::PremultipliedOpacity,
                k => ChannelKind::Unspecified(k),
            };
            Ok(ChannelDef {
                channel,
                kind,
                association: r.u16()?,
            })
        })
        .collect()
}

fn formats(data: &[u8], b: &JBox) -> Result<Vec<(u16, PixelFormat)>> {
    let mut r = Reader::new(&data[b.payload.clone()], "pxfm");
    let n = r.u16()?;
    (0..n)
        .map(|_| Ok((r.u16()?, PixelFormat::from_u16(r.u16()?))))
        .collect()
}

fn resolution(data: &[u8], b: &JBox) -> Result<Resolution> {
    let mut r = Reader::new(&data[b.payload.clone()], "res");
    let vn = r.u16()?;
    let vd = r.u16()?;
    let hn = r.u16()?;
    let hd = r.u16()?;
    let ve = r.u8()? as i8;
    let he = r.u8()? as i8;
    Ok(Resolution {
        vertical: (vn, vd, ve),
        horizontal: (hn, hd, he),
    })
}

fn registration(data: &[u8], b: &JBox) -> Result<Registrations> {
    let mut r = Reader::new(&data[b.payload.clone()], "creg");
    let grid = (r.u16()?, r.u16()?);
    let mut out = Vec::new();
    while r.remaining() >= 6 {
        out.push(Registration {
            codestream: r.u16()?,
            scale: (r.u8()?, r.u8()?),
            offset: (r.u8()?, r.u8()?),
        });
    }
    Ok(Registrations::new(grid, out))
}

fn requirements(data: &[u8], b: &JBox) -> Result<Requirements> {
    let mut r = Reader::new(&data[b.payload.clone()], "rreq");
    let ml = r.u8()? as usize;
    r.bytes(2 * ml)?;
    let nsf = r.u16()?;
    let mut standard = Vec::new();
    for _ in 0..nsf {
        standard.push(r.u16()?);
        r.bytes(ml)?;
    }
    let nvf = r.u16()?;
    let mut vendor = Vec::new();
    for _ in 0..nvf {
        vendor.push(uuid(&mut r)?);
        r.bytes(ml)?;
    }
    Ok(Requirements { standard, vendor })
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .trim_end_matches('\0')
        .to_string()
}

fn url(data: &[u8], b: &JBox) -> String {
    text(data.get(b.payload.start + 4..b.payload.end).unwrap_or(&[]))
}

fn metadata(data: &[u8], boxes: &[JBox]) -> Vec<Meta> {
    boxes.iter().filter_map(|b| meta_item(data, b)).collect()
}

fn meta_item(data: &[u8], b: &JBox) -> Option<Meta> {
    let body = &data[b.payload.clone()];
    Some(match &b.kind {
        b"xml " => Meta::Xml(text(body)),
        b"lbl " => Meta::Label(text(body)),
        b"uuid" if body.len() >= 16 => Meta::Uuid {
            id: uuid(&mut Reader::new(body, "uuid")).ok()?,
            data: b.payload.start + 16..b.payload.end,
        },
        b"nlst" => Meta::Numbers(
            body.as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        b"uinf" => {
            let ids = b
                .find(b"ulst")
                .and_then(|l| {
                    let mut r = Reader::new(&data[l.payload.clone()], "ulst");
                    let n = r.u16().ok()?;
                    (0..n).map(|_| uuid(&mut r).ok()).collect()
                })
                .unwrap_or_default();
            Meta::UuidInfo {
                ids,
                url: b.find(b"url ").map(|u| url(data, u)).unwrap_or_default(),
            }
        }
        b"asoc" => Meta::Association(metadata(data, &b.children)),
        b"roid" => Meta::Regions(
            body.get(1..)?
                .as_chunks::<19>()
                .0
                .iter()
                .take(body[0] as usize)
                .map(|c| {
                    let at = |i: usize| u32::from_be_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
                    RegionDesc {
                        coded: c[0] == 1,
                        kind: c[1],
                        priority: c[2],
                        x: at(3),
                        y: at(7),
                        width: at(11),
                        height: at(15),
                    }
                })
                .collect(),
        ),
        _ => return None,
    })
}

pub fn meta_box(m: &Meta) -> Option<Vec<u8>> {
    Some(match m {
        Meta::Xml(t) => xml_box(t),
        Meta::Label(t) => label_box(t),
        Meta::Numbers(n) => numbers_box(n),
        Meta::Regions(r) => regions_box(r),
        Meta::Association(c) => {
            association_box(&c.iter().map(meta_box).collect::<Option<Vec<_>>>()?)
        }
        Meta::Uuid { .. } | Meta::UuidInfo { .. } => return None,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetaEdit {
    Remove(usize),
    Replace(usize, Vec<u8>),
    Add(Vec<u8>),
}

pub fn edit_metadata(file: &[u8], edits: &[MetaEdit]) -> Result<Vec<u8>> {
    let f = Jp2::parse(file)?;
    let meta: Vec<&JBox> = f
        .boxes
        .iter()
        .filter(|b| meta_item(file, b).is_some())
        .collect();
    let mut out = file.to_vec();
    let mut added = Vec::new();
    for e in edits {
        let (n, new) = match e {
            MetaEdit::Remove(n) => (Some(*n), None),
            MetaEdit::Replace(n, b) => (Some(*n), Some(b)),
            MetaEdit::Add(b) => (None, Some(b)),
        };
        if let Some(n) = n {
            let b = meta
                .get(n)
                .ok_or_else(|| Error::invalid("metadata", format!("no metadata box {n}")))?;
            out[b.offset + 4..b.offset + 8].copy_from_slice(b"free");
        }
        if let Some(b) = new {
            added.extend_from_slice(b);
        }
    }
    if !added.is_empty() {
        // A last box running to the end of the file is given its length, so boxes can follow.
        if let Some(last) = f.boxes.last() {
            let at = last.offset;
            if out[at..at + 4] == [0; 4] {
                let len = u32::try_from(file.len() - at).map_err(|_| {
                    Error::invalid("metadata", "the last box is too long to follow")
                })?;
                out[at..at + 4].copy_from_slice(&len.to_be_bytes());
            }
        }
        out.extend(added);
    }
    Ok(out)
}

fn codestream_header(data: &[u8], h: &JBox, base: &CodestreamHeader) -> Result<CodestreamHeader> {
    let mut out = base.clone();
    if let Some(b) = h.find(b"ihdr") {
        out.image = Some(image_header(data, b)?);
    }
    if let Some(b) = h.find(b"bpcc") {
        out.depths = data[b.payload.clone()]
            .iter()
            .map(|&x| Depth::from_byte(x))
            .collect();
    }
    if let Some(b) = h.find(b"pclr") {
        out.palette = Some(palette(data, b)?.into());
    }
    if let Some(b) = h.find(b"cmap") {
        out.mapping = Some(mapping(data, b)?.into());
    }
    Ok(out)
}

fn layer(data: &[u8], h: &JBox, base: &Layer) -> Result<Layer> {
    let mut out = base.clone();
    let colours: Vec<Colour> = h
        .children
        .iter()
        .chain(h.find(b"cgrp").into_iter().flat_map(|g| g.children.iter()))
        .filter(|b| &b.kind == b"colr")
        .map(|b| colour(data, b))
        .collect::<Result<_>>()?;
    if !colours.is_empty() {
        out.colours = colours.into();
    }
    if let Some(b) = h.find(b"cdef") {
        out.channels = Some(channels(data, b)?.into());
    }
    if let Some(b) = h.find(b"pxfm") {
        out.formats = Some(formats(data, b)?.into());
    }
    if let Some(b) = h.find(b"opct") {
        out.opacity = match data[b.payload.clone()].first() {
            Some(0) => Some(Opacity::LastChannel),
            Some(1) => Some(Opacity::Premultiplied),
            Some(2) => Some(Opacity::ChromaKey),
            _ => None,
        };
    }
    if let Some(b) = h.find(b"creg") {
        out.registration = Some(registration(data, b)?);
    }
    // A resolution only says how large the picture is meant to be shown: one that cannot be
    // read is left out, not a reason to refuse the picture.
    if let Some(res) = h.find(b"res ") {
        out.capture = res.find(b"resc").and_then(|b| resolution(data, b).ok());
        out.display = res.find(b"resd").and_then(|b| resolution(data, b).ok());
    }
    Ok(out)
}

fn fragments(data: &[u8], ftbl: &JBox, urls: &[Arc<str>]) -> Result<Stream> {
    let flst = ftbl
        .find(b"flst")
        .ok_or_else(|| Error::invalid("ftbl", "no flst box"))?;
    let mut r = Reader::new(&data[flst.payload.clone()], "flst");
    let n = r.u16()?;
    let mut parts = Vec::new();
    let mut linked = Vec::new();
    for _ in 0..n {
        let off = r.u64()?;
        let len = r.u32()? as u64;
        let dr = r.u16()?;
        linked.push((
            (dr != 0).then(|| {
                urls.get(dr as usize - 1)
                    .cloned()
                    .unwrap_or_else(|| format!("data reference {dr}").into())
            }),
            off,
            len,
        ));
        if dr != 0 || linked.len() > parts.len() + 1 {
            continue;
        }
        let end = off
            .checked_add(len)
            .filter(|&e| e <= data.len() as u64)
            .ok_or_else(|| {
                Error::invalid(
                    "flst",
                    format!("fragment at {off} of {len} bytes is outside the file"),
                )
            })?;
        parts.push(off as usize..end as usize);
    }
    if parts.len() < linked.len() {
        return Ok(Stream::External(linked));
    }
    Ok(Stream::Fragments(parts))
}

impl Jp2 {
    pub fn parse(data: &[u8]) -> Result<Jp2> {
        if !is_jp2(data) {
            return Err(Error::invalid("JP2 file", "signature box missing"));
        }
        let boxes = read_boxes(&mut Reader::new(data, "JP2 file"), 0)?;
        let ftyp = boxes
            .get(1)
            .filter(|b| &b.kind == b"ftyp")
            .ok_or_else(|| Error::invalid("JP2 file", "ftyp box is not second"))?;
        let mut fr = Reader::new(&data[ftyp.payload.clone()], "ftyp");
        let brand = fourcc(&mut fr)?;
        let minor_version = fr.u32()?;
        let mut compatible = Vec::new();
        while fr.remaining() >= 4 {
            compatible.push(fourcc(&mut fr)?);
        }

        let jp2h = boxes.iter().find(|b| &b.kind == b"jp2h");
        let empty = JBox {
            kind: *b"jp2h",
            offset: 0,
            payload: 0..0,
            children: Vec::new(),
        };
        let base_cs = codestream_header(data, jp2h.unwrap_or(&empty), &Default::default())?;
        let base_layer = layer(data, jp2h.unwrap_or(&empty), &Default::default())?;

        let urls: Vec<Arc<str>> = boxes
            .iter()
            .filter(|b| &b.kind == b"dtbl")
            .flat_map(|d| d.children.iter().filter(|u| &u.kind == b"url "))
            .map(|u| url(data, u).into())
            .collect();
        // Top-level codestreams come first, then those of Multiple Codestream boxes in order.
        fn streams(
            data: &[u8],
            boxes: &[JBox],
            urls: &[Arc<str>],
            out: &mut Vec<Stream>,
        ) -> Result<()> {
            for b in boxes {
                match &b.kind {
                    b"jp2c" => out.push(Stream::Box(b.payload.clone())),
                    b"ftbl" => out.push(fragments(data, b, urls)?),
                    b"j2cx" => streams(data, &b.children, urls, out)?,
                    _ => {}
                }
            }
            Ok(())
        }
        let mut codestreams = Vec::new();
        streams(data, &boxes, &urls, &mut codestreams)?;
        let mut codestream_headers: Vec<CodestreamHeader> = boxes
            .iter()
            .filter(|b| &b.kind == b"jpch")
            .map(|h| codestream_header(data, h, &base_cs))
            .collect::<Result<_>>()?;
        let mut layers: Vec<Layer> = boxes
            .iter()
            .filter(|b| &b.kind == b"jplh")
            .map(|h| layer(data, h, &base_layer))
            .collect::<Result<_>>()?;
        if layers.is_empty() {
            layers.push(base_layer.clone());
        }
        let containers = extensions(
            data,
            &boxes,
            codestreams.len(),
            (&base_cs, &base_layer),
            &mut codestream_headers,
            &mut layers,
        )?;
        codestream_headers.resize(
            codestreams.len().max(codestream_headers.len()).max(1),
            base_cs.clone(),
        );

        Ok(Jp2 {
            brand,
            minor_version,
            compatible,
            header: base_cs.image.clone(),
            colours: base_layer.colours.clone(),
            requirements: boxes
                .iter()
                .find(|b| &b.kind == b"rreq")
                .map(|b| requirements(data, b))
                .transpose()?,
            metadata: metadata(data, &boxes),
            codestreams,
            codestream_headers,
            layers,
            boxes,
            containers,
        })
    }
}

const MAX_REPEATED: usize = 1 << 22;

fn extensions(
    data: &[u8],
    boxes: &[JBox],
    total: usize,
    (base_cs, base_layer): (&CodestreamHeader, &Layer),
    headers: &mut Vec<CodestreamHeader>,
    layers: &mut Vec<Layer>,
) -> Result<Vec<Container>> {
    let bad = |d: &str| Error::invalid("compositing layer extensions", d.to_string());
    let c_top = headers.len();
    let mut out = Vec::new();
    let all: Vec<&JBox> = boxes.iter().filter(|b| &b.kind == b"jclx").collect();
    for (k, x) in all.iter().enumerate() {
        let info = x
            .children
            .first()
            .filter(|b| &b.kind == b"jlxi")
            .map(|b| &data[b.payload.clone()])
            .filter(|b| b.len() >= 20)
            .ok_or_else(|| bad("no info box first"))?;
        let word = |i: usize| u32::from_be_bytes([info[i], info[i + 1], info[i + 2], info[i + 3]]);
        let (c_prev, l_prev) = (headers.len(), layers.len());
        let jpch: Vec<CodestreamHeader> = x
            .children
            .iter()
            .filter(|b| &b.kind == b"jpch")
            .map(|h| codestream_header(data, h, base_cs))
            .collect::<Result<_>>()?;
        let mut repeats = word(0) as usize;
        if repeats == 0 && k + 1 == all.len() && !jpch.is_empty() {
            repeats = total.saturating_sub(c_prev) / jpch.len();
        }
        let mut groups = Vec::new();
        let mut threads = Vec::new();
        let mut base = Vec::new();
        let mut sets: Vec<JBox> = Vec::new();
        let mut open = false;
        for b in &x.children {
            match &b.kind {
                b"jplh" => {
                    if !open {
                        if !sets.is_empty() {
                            threads.push(std::mem::take(&mut sets));
                        }
                        groups.push((base.len(), 0));
                        open = true;
                    }
                    base.push(layer(data, b, base_layer)?);
                    groups.last_mut().expect("opened").1 += 1;
                }
                b"inst" => {
                    open = false;
                    sets.push(b.clone());
                }
                _ => {}
            }
        }
        if !sets.is_empty() {
            threads.push(sets);
        }
        if repeats
            .saturating_mul(jpch.len() + base.len())
            .saturating_add(headers.len() + layers.len())
            > MAX_REPEATED
        {
            return Err(bad("too many repeated layers"));
        }
        let (new_headers, new_layers) = (repeats * jpch.len(), repeats * base.len());
        let bytes = (headers.len() + new_headers) * size_of::<CodestreamHeader>()
            + (layers.len() + new_layers) * size_of::<Layer>();
        crate::reserve_later(bytes as u64)?;
        headers.reserve(new_headers);
        layers.reserve(new_layers);
        let moved_by = |r: usize| c_prev - c_top + r * jpch.len();
        let highest = base
            .iter()
            .filter_map(|l| l.registration.as_ref())
            .flat_map(|g| g.entries.iter())
            .map(|e| e.codestream as usize)
            .max();
        let moves = repeats > 0 && highest.is_some_and(|c| c >= c_top);
        if moves && highest.is_some_and(|c| c + moved_by(repeats - 1) > u16::MAX as usize) {
            return Err(bad("codestream index past 65535"));
        }
        for r in 0..repeats {
            headers.extend(jpch.iter().cloned());
            for l in &base {
                let mut l = l.clone();
                if let Some(g) = l.registration.as_mut().filter(|_| moves) {
                    // No index moved here passes 65535, so neither number does.
                    (g.moved_from, g.moved_by) = (c_top as u16, moved_by(r) as u16);
                }
                layers.push(l);
            }
        }
        out.push(Container {
            first_layer: l_prev,
            groups,
            repeats,
            threads,
            life_start: if info.len() >= 24 { word(20) } else { 0 },
        });
    }
    Ok(out)
}

pub fn colour_space_name(space: u32) -> &'static str {
    match space {
        0 => "bi-level",
        1 => "YCbCr(1)",
        3 => "YCbCr(2)",
        4 => "YCbCr(3)",
        9 => "PhotoYCC",
        11 => "CMY",
        12 => "CMYK",
        13 => "YCCK",
        14 => "CIELab",
        15 => "bi-level(2)",
        16 => "sRGB",
        17 => "greyscale",
        18 => "sYCC",
        19 => "CIEJab",
        20 => "e-sRGB",
        21 => "ROMM-RGB",
        22 => "YPbPr(1125/60)",
        23 => "YPbPr(1250/50)",
        24 => "e-sYCC",
        25 => "scRGB",
        26 => "scRGB greyscale",
        _ => "other",
    }
}

pub fn restricted_icc(p: &[u8]) -> bool {
    let tag = |s: &[u8; 4]| crate::render::icc_tag(p, s).is_some();
    let class = p.get(12..16).is_some_and(|c| c == b"scnr" || c == b"mntr");
    let tags = match p.get(16..20) {
        Some(b"GRAY") => tag(b"kTRC"),
        Some(b"RGB ") => [b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC"]
            .into_iter()
            .all(tag),
        _ => false,
    };
    class && tags && p.get(20..24) == Some(b"XYZ ")
}

pub fn colour_space_from_name(name: &str) -> Option<u32> {
    let key = |s: &str| {
        s.chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_ascii_lowercase()
    };
    let want = key(name);
    match want.as_str() {
        "grey" | "gray" | "slum" => return Some(17),
        "bilevel1" => return Some(0),
        "bilevel2" => return Some(15),
        _ => {}
    }
    name.parse().ok().or_else(|| {
        (0..=26).find(|&s| colour_space_name(s) != "other" && key(colour_space_name(s)) == want)
    })
}

pub fn gamma_profile(gamma: f64, beta: f64, primaries: Option<([f64; 6], [f64; 2])>) -> Vec<u8> {
    let s15 = |v: f64| ((v * 65536.0).round() as i32).to_be_bytes();
    let xyz = |v: [f64; 3]| {
        let mut b = b"XYZ \0\0\0\0".to_vec();
        v.iter().for_each(|&x| b.extend(s15(x)));
        b
    };
    let knee = if beta > 0.0 && gamma > 1.0 {
        beta / (gamma - 1.0)
    } else {
        0.0
    };
    let power = |v: f64| ((v + beta) / (1.0 + beta)).powf(gamma);
    let light = |v: f64| {
        if v < knee {
            v * power(knee) / knee
        } else {
            power(v)
        }
    };
    let mut curve = b"curv\0\0\0\0".to_vec();
    curve.extend(1024u32.to_be_bytes());
    for i in 0..1024 {
        let v = light(i as f64 / 1023.0).clamp(0.0, 1.0);
        curve.extend(((v * 65535.0).round() as u16).to_be_bytes());
    }
    let d50 = [0.9642, 1.0, 0.8249];
    let text = format!("gamma {gamma} beta {beta}");
    let mut desc = b"desc\0\0\0\0".to_vec();
    desc.extend((text.len() as u32 + 1).to_be_bytes());
    desc.extend(text.as_bytes());
    desc.extend([0; 1 + 8 + 3 + 67]);
    let mut tags: Vec<([u8; 4], Vec<u8>)> = vec![
        (*b"desc", desc),
        (*b"cprt", b"text\0\0\0\0No copyright\0".to_vec()),
        (*b"wtpt", xyz(d50)),
    ];
    let space = match primaries {
        None => {
            tags.push((*b"kTRC", curve));
            b"GRAY"
        }
        Some((p, w)) => {
            let at = |x: f64, y: f64| [x / y, 1.0, (1.0 - x - y) / y];
            let m = [at(p[0], p[1]), at(p[2], p[3]), at(p[4], p[5])];
            let m = [0, 1, 2].map(|r| [m[0][r], m[1][r], m[2][r]]);
            let scale = crate::render::mul(&crate::render::inv3(&m), at(w[0], w[1]));
            let m = m.map(|row| [0, 1, 2].map(|c| row[c] * scale[c]));
            let bradford = [
                [0.8951, 0.2664, -0.1614],
                [-0.7502, 1.7135, 0.0367],
                [0.0389, -0.0685, 1.0296],
            ];
            let (cone_src, cone_dst) = (
                crate::render::mul(&bradford, at(w[0], w[1])),
                crate::render::mul(&bradford, d50),
            );
            let gain = [0, 1, 2].map(|i| {
                let mut row = [0.0; 3];
                row[i] = cone_dst[i] / cone_src[i];
                row
            });
            let adapt = crate::render::matmul(
                &crate::render::inv3(&bradford),
                &crate::render::matmul(&gain, &bradford),
            );
            let m = crate::render::matmul(&adapt, &m);
            for (i, sig) in [b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().enumerate() {
                tags.push((*sig, xyz([m[0][i], m[1][i], m[2][i]])));
            }
            for sig in [b"rTRC", b"gTRC", b"bTRC"] {
                tags.push((*sig, curve.clone()));
            }
            b"RGB "
        }
    };
    let mut body = Vec::new();
    let mut table = (tags.len() as u32).to_be_bytes().to_vec();
    let start = 128 + 4 + 12 * tags.len();
    let mut placed: Vec<(&[u8], usize)> = Vec::new();
    for (sig, data) in &tags {
        let at = match placed.iter().find(|(d, _)| *d == data.as_slice()) {
            Some(&(_, p)) => p,
            None => {
                let p = body.len();
                body.extend(data);
                body.resize(body.len().next_multiple_of(4), 0);
                placed.push((data, p));
                p
            }
        };
        table.extend(sig);
        table.extend(((start + at) as u32).to_be_bytes());
        table.extend((data.len() as u32).to_be_bytes());
    }
    let mut out = vec![0u8; 128];
    out[0..4].copy_from_slice(&((start + body.len()) as u32).to_be_bytes());
    out[8..12].copy_from_slice(&0x0220_0000u32.to_be_bytes());
    out[12..16].copy_from_slice(b"scnr");
    out[16..20].copy_from_slice(space);
    out[20..24].copy_from_slice(b"XYZ ");
    out[36..40].copy_from_slice(b"acsp");
    for (i, v) in d50.iter().enumerate() {
        out[68 + 4 * i..72 + 4 * i].copy_from_slice(&s15(*v));
    }
    out.extend(table);
    out.extend(body);
    out
}
