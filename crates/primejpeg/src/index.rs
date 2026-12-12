//! JPIP index boxes (T.808 Annex I): a Codestream Index box locating the headers, tile-parts,
//! packets and packet headers of a JP2 family file's codestream.

use crate::codestream::{Codestream, markers};
use crate::decode::t2;
use crate::error::{Error, Result};
use crate::jp2::{self, Jp2, Stream};

/// Marker segments of a main or tile header (`mhix`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Header {
    /// Length of the main header, or of the first tile-part header of a tile.
    pub length: u64,
    /// Marker code, offset of the length parameter and segment length, grouped by marker code.
    pub segments: Vec<(u16, u64, u16)>,
}

/// Offset and length of each element of each tile, offsets from the start of the codestream;
/// `(0, 0)` where an element is missing.
pub type Rows = Vec<Vec<(u64, u64)>>;

/// The contents of a Codestream Index box.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Index {
    /// File offset of the codestream (`cptr`).
    pub offset: u64,
    /// Codestream length.
    pub length: u64,
    /// The main header (`mhix`).
    pub main: Header,
    /// Tile-parts of each tile, SOT through the last packet (`tpix`).
    pub tile_parts: Rows,
    /// Tile-part headers of each tile (`thix`).
    pub tile_headers: Vec<Header>,
    /// Packets of each component (`ppix`): precincts in sequence-number order, layers within.
    pub packets: Vec<Rows>,
    /// Packet headers in the same order (`phix`); empty when headers are packed into PPM or PPT.
    pub packet_headers: Vec<Rows>,
}

fn segments(data: &[u8], mut at: usize, end: u16) -> Result<Vec<(u16, u64, u16)>> {
    let mut out = Vec::new();
    loop {
        let code = data
            .get(at..at + 2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
            .ok_or(Error::Truncated {
                what: "header",
                offset: at,
            })?;
        if code == end {
            break;
        }
        let len = data
            .get(at + 2..at + 4)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
            .ok_or(Error::Truncated {
                what: "header",
                offset: at,
            })?;
        out.push((code, at as u64 + 2, len));
        at += 2 + len as usize;
    }
    out.sort_by_key(|s| s.0);
    Ok(out)
}

/// Indexes `cs`, whose bytes `data` start at `offset` in the file.
pub fn build(cs: &Codestream, data: &[u8], offset: u64) -> Result<Index> {
    let first = cs.tile_parts.first().map_or(data.len(), |p| p.offset);
    let tiles = cs.siz.tile_count() as usize;
    let comps = cs.siz.components.len();
    let packed = !cs.ppm.is_empty() || cs.tile_parts.iter().any(|p| !p.ppt.is_empty());
    let mut ix = Index {
        offset,
        length: data.len() as u64,
        main: Header {
            length: first as u64,
            segments: segments(data, 2, markers::SOT)?,
        },
        tile_parts: Vec::with_capacity(tiles),
        tile_headers: Vec::with_capacity(tiles),
        packets: vec![Vec::with_capacity(tiles); comps],
        packet_headers: vec![Vec::with_capacity(tiles); if packed { 0 } else { comps }],
    };
    for t in 0..tiles as u32 {
        let parts: Vec<_> = cs.parts(t).collect();
        ix.tile_parts.push(
            parts
                .iter()
                .map(|p| (p.offset as u64, (p.data.end - p.offset) as u64))
                .collect(),
        );
        let mut head = Header {
            length: parts
                .first()
                .map_or(0, |p| (p.data.start - p.offset) as u64),
            segments: Vec::new(),
        };
        for p in &parts {
            head.segments
                .extend(segments(data, p.offset, markers::SOD)?);
        }
        head.segments.sort_by_key(|s| s.0);
        ix.tile_headers.push(head);
        if parts.is_empty() {
            ix.packets.iter_mut().for_each(|c| c.push(Vec::new()));
            ix.packet_headers
                .iter_mut()
                .for_each(|c| c.push(Vec::new()));
            continue;
        }
        let (tile, spans) = t2::packet_lengths(cs, data, t)?;
        let mut starts = Vec::with_capacity(parts.len());
        let mut at = 0;
        for p in &parts {
            starts.push((at, p.data.start));
            at += p.data.len();
        }
        let place = |x: usize| {
            let k = starts.partition_point(|s| s.0 <= x).saturating_sub(1);
            (starts[k].1 + x - starts[k].0) as u64
        };
        let mut rows: Vec<Vec<(u64, u64)>> = Vec::with_capacity(comps);
        let mut heads: Vec<Vec<(u64, u64)>> = Vec::with_capacity(comps);
        let mut base: Vec<Vec<usize>> = Vec::with_capacity(comps);
        for tc in &tile.components {
            let mut b = Vec::with_capacity(tc.resolutions.len());
            let mut n = 0;
            for r in &tc.resolutions {
                b.push(n);
                n += r.precinct_count() as usize;
            }
            base.push(b);
            let cells = n * tile.layers as usize;
            rows.push(vec![(0, 0); cells]);
            heads.push(vec![(0, 0); cells]);
        }
        let mut prev = 0;
        for (s, lens) in &spans {
            let start = prev;
            prev = s.end;
            let Some(k) = base
                .get(s.component)
                .and_then(|b| b.get(s.resolution as usize))
                .map(|b| (b + s.precinct as usize) * tile.layers as usize + s.layer as usize)
            else {
                continue;
            };
            if s.end < start || k >= rows[s.component].len() {
                continue;
            }
            let body: usize = lens.iter().flat_map(|l| &l.2).map(|seg| seg.2).sum();
            rows[s.component][k] = (place(start), (s.end - start) as u64);
            heads[s.component][k] = (place(start), (s.end - start).saturating_sub(body) as u64);
        }
        for (c, mut row) in rows.into_iter().enumerate() {
            trim(&mut row);
            ix.packets[c].push(row);
        }
        for (c, mut row) in heads.into_iter().enumerate().take(ix.packet_headers.len()) {
            trim(&mut row);
            ix.packet_headers[c].push(row);
        }
    }
    Ok(ix)
}

fn trim(row: &mut Vec<(u64, u64)>) {
    while row.last() == Some(&(0, 0)) {
        row.pop();
    }
}

fn jbox(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    match u32::try_from(body.len() + 8) {
        Ok(n) => out.extend_from_slice(&n.to_be_bytes()),
        Err(_) => {
            out.extend_from_slice(&1u32.to_be_bytes());
            out.extend_from_slice(kind);
            out.extend_from_slice(&(body.len() as u64 + 16).to_be_bytes());
            out.extend_from_slice(body);
            return;
        }
    }
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
}

fn header_len(b: &[u8]) -> usize {
    if b[..4] == [0, 0, 0, 1] { 16 } else { 8 }
}

fn manifested(out: &mut Vec<u8>, kind: &[u8; 4], lead: &[u8], children: &[Vec<u8>]) {
    let mut manf = Vec::new();
    for c in children {
        manf.extend_from_slice(&c[..header_len(c)]);
    }
    let mut body = lead.to_vec();
    jbox(&mut body, b"manf", &manf);
    children.iter().for_each(|c| body.extend_from_slice(c));
    jbox(out, kind, &body);
}

fn mhix(h: &Header) -> Vec<u8> {
    let mut body = h.length.to_be_bytes().to_vec();
    for (i, &(code, off, len)) in h.segments.iter().enumerate() {
        let left = h.segments[i + 1..]
            .iter()
            .take_while(|s| s.0 == code)
            .count();
        body.extend_from_slice(&code.to_be_bytes());
        body.extend_from_slice(&(left.min(u16::MAX as usize) as u16).to_be_bytes());
        body.extend_from_slice(&off.to_be_bytes());
        body.extend_from_slice(&len.to_be_bytes());
    }
    let mut out = Vec::new();
    jbox(&mut out, b"mhix", &body);
    out
}

fn faix(rows: &Rows) -> Vec<u8> {
    let nmax = rows.iter().map(Vec::len).max().unwrap_or(0) as u64;
    let wide = nmax > u32::MAX as u64
        || rows.len() as u64 > u32::MAX as u64
        || rows
            .iter()
            .flatten()
            .any(|&(o, l)| o.max(l) > u32::MAX as u64);
    let mut body = vec![wide as u8];
    let mut put = |v: u64| match wide {
        true => body.extend_from_slice(&v.to_be_bytes()),
        false => body.extend_from_slice(&(v as u32).to_be_bytes()),
    };
    put(nmax);
    put(rows.len() as u64);
    for row in rows {
        for j in 0..nmax as usize {
            let (o, l) = row.get(j).copied().unwrap_or_default();
            put(o);
            put(l);
        }
    }
    let mut out = Vec::new();
    jbox(&mut out, b"faix", &body);
    out
}

/// The Codestream Index box for `ix`.
pub fn to_box(ix: &Index) -> Vec<u8> {
    let mut cptr = vec![0, 0, 0, 0];
    cptr.extend_from_slice(&ix.offset.to_be_bytes());
    cptr.extend_from_slice(&ix.length.to_be_bytes());
    let mut tables = vec![mhix(&ix.main)];
    let mut tpix = Vec::new();
    jbox(&mut tpix, b"tpix", &faix(&ix.tile_parts));
    tables.push(tpix);
    let mut thix = Vec::new();
    let heads: Vec<_> = ix.tile_headers.iter().map(mhix).collect();
    manifested(&mut thix, b"thix", &[], &heads);
    tables.push(thix);
    for (kind, comps) in [(b"ppix", &ix.packets), (b"phix", &ix.packet_headers)] {
        if comps.is_empty() {
            continue;
        }
        let mut b = Vec::new();
        manifested(
            &mut b,
            kind,
            &[],
            &comps.iter().map(faix).collect::<Vec<_>>(),
        );
        tables.push(b);
    }
    let mut lead = Vec::new();
    jbox(&mut lead, b"cptr", &cptr);
    let mut out = Vec::new();
    manifested(&mut out, b"cidx", &lead, &tables);
    out
}

fn boxes(mut b: &[u8]) -> Result<Vec<([u8; 4], &[u8])>> {
    let bad = || Error::invalid("index box", "box overruns its container");
    let mut out = Vec::new();
    while !b.is_empty() {
        let head = b.get(..8).ok_or_else(bad)?;
        let kind = [head[4], head[5], head[6], head[7]];
        let (skip, len) = match u32::from_be_bytes([head[0], head[1], head[2], head[3]]) {
            0 => (8, b.len()),
            1 => {
                let x = b.get(8..16).ok_or_else(bad)?;
                (16, u64::from_be_bytes(x.try_into().unwrap()) as usize)
            }
            n => (8, n as usize),
        };
        if len < skip || len > b.len() {
            return Err(bad());
        }
        out.push((kind, &b[skip..len]));
        b = &b[len..];
    }
    Ok(out)
}

struct Fields<'a>(&'a [u8]);

impl Fields<'_> {
    fn take(&mut self, n: usize) -> Result<u64> {
        let v = self
            .0
            .get(..n)
            .ok_or_else(|| Error::invalid("index box", "field past the end of its box"))?;
        self.0 = &self.0[n..];
        Ok(v.iter().fold(0, |a, &x| a << 8 | x as u64))
    }
}

fn parse_mhix(body: &[u8]) -> Result<Header> {
    let mut f = Fields(body);
    let mut h = Header {
        length: f.take(8)?,
        segments: Vec::new(),
    };
    while !f.0.is_empty() {
        let code = f.take(2)? as u16;
        f.take(2)?;
        h.segments.push((code, f.take(8)?, f.take(2)? as u16));
    }
    Ok(h)
}

fn parse_faix(body: &[u8]) -> Result<Rows> {
    let mut f = Fields(body);
    let (w, aux) = match f.take(1)? {
        0 => (4, 0),
        1 => (8, 0),
        2 => (4, 4),
        3 => (8, 4),
        v => return Err(Error::invalid("faix", format!("version {v}"))),
    };
    let (nmax, m) = (f.take(w)? as usize, f.take(w)? as usize);
    if (nmax as u128 * m as u128) * (2 * w + aux) as u128 > f.0.len() as u128 {
        return Err(Error::invalid("faix", "fewer entries than NMAX by M"));
    }
    (0..m)
        .map(|_| {
            let mut row = (0..nmax)
                .map(|_| {
                    let e = (f.take(w)?, f.take(w)?);
                    f.take(aux)?;
                    Ok(e)
                })
                .collect::<Result<Vec<_>>>()?;
            trim(&mut row);
            Ok(row)
        })
        .collect()
}

fn listed<'a>(body: &'a [u8], kind: &[u8; 4]) -> Result<Vec<&'a [u8]>> {
    let all = boxes(body)?;
    let Some((b"manf", manf)) = all.first().map(|(k, b)| (k, *b)) else {
        return Err(Error::invalid("index box", "no manifest first"));
    };
    let rest = &all[1..];
    let mut heads = manf;
    for (k, _) in rest {
        let n = header_len(heads);
        if heads.len() < n || &heads[4..8] != k {
            return Err(Error::invalid("manf", "does not match the boxes after it"));
        }
        heads = &heads[n..];
    }
    rest.iter()
        .map(|(k, b)| match k == kind {
            true => Ok(*b),
            false => Err(Error::invalid("index box", "unexpected box in a table")),
        })
        .collect()
}

/// Reads a Codestream Index box's contents.
pub fn parse(body: &[u8]) -> Result<Index> {
    let all = boxes(body)?;
    let mut ix = Index::default();
    let Some((b"cptr", cptr)) = all.first().map(|(k, b)| (k, *b)) else {
        return Err(Error::invalid("cidx", "no codestream finder first"));
    };
    let mut f = Fields(cptr);
    if f.take(2)? != 0 || f.take(2)? != 0 {
        return Err(Error::Unsupported {
            what: "cidx",
            detail: "a codestream in another file or in fragments".into(),
        });
    }
    (ix.offset, ix.length) = (f.take(8)?, f.take(8)?);
    for (kind, b) in &all[1..] {
        match kind {
            b"mhix" => ix.main = parse_mhix(b)?,
            b"tpix" => {
                let inner = boxes(b)?;
                if let [(kind, f)] = inner.as_slice()
                    && kind == b"faix"
                {
                    ix.tile_parts = parse_faix(f)?;
                }
            }
            b"thix" => {
                ix.tile_headers = listed(b, b"mhix")?
                    .into_iter()
                    .map(parse_mhix)
                    .collect::<Result<_>>()?
            }
            b"ppix" => {
                ix.packets = listed(b, b"faix")?
                    .into_iter()
                    .map(parse_faix)
                    .collect::<Result<_>>()?
            }
            b"phix" => {
                ix.packet_headers = listed(b, b"faix")?
                    .into_iter()
                    .map(parse_faix)
                    .collect::<Result<_>>()?
            }
            _ => {}
        }
    }
    Ok(ix)
}

/// The index of a JP2 family file's first codestream, when it has one.
pub fn read(file: &[u8]) -> Result<Option<Index>> {
    if !jp2::is_jp2(file) {
        return Ok(None);
    }
    let f = Jp2::parse(file)?;
    f.boxes
        .iter()
        .find(|b| &b.kind == b"cidx")
        .map(|b| parse(&file[b.payload.clone()]))
        .transpose()
}

/// `file` with its index boxes replaced by a Codestream Index box for its codestream.
pub fn append(file: &[u8]) -> Result<Vec<u8>> {
    if !jp2::is_jp2(file) {
        return Err(Error::Unsupported {
            what: "index boxes",
            detail: "a raw codestream has no boxes to hold them".into(),
        });
    }
    let f = Jp2::parse(file)?;
    let mut out = Vec::with_capacity(file.len());
    for b in &f.boxes {
        match &b.kind {
            b"cidx" | b"fidx" | b"iptr" => {}
            k if file[b.offset..b.offset + 4] == [0; 4] => {
                jbox(&mut out, k, &file[b.payload.clone()])
            }
            _ => out.extend_from_slice(&file[b.offset..b.payload.end]),
        }
    }
    let f = Jp2::parse(&out)?;
    let [Stream::Box(r)] = f.codestreams.as_slice() else {
        return Err(Error::Unsupported {
            what: "index boxes",
            detail: "only a file with one contiguous codestream is indexed".into(),
        });
    };
    let data = &out[r.clone()];
    let ix = build(&Codestream::parse(data)?, data, r.start as u64)?;
    out.extend_from_slice(&to_box(&ix));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Document;
    use crate::decode::{Component, Image};
    use crate::encode::{self, Layer, Packed, TilePartSplit};

    fn file(packed: Option<Packed>) -> Vec<u8> {
        let (w, h) = (300u32, 200);
        let image = Image {
            components: (0..3)
                .map(|c| Component {
                    width: w,
                    height: h,
                    precision: 8,
                    signed: false,
                    data: (0..w * h)
                        .map(|i| ((i * 13 + c * 71) % 251) as i32)
                        .collect(),
                })
                .collect(),
        };
        let opts = encode::Options {
            tile_size: Some((128, 128)),
            layers: vec![
                Layer::Bytes(8_000),
                Layer::Bytes(30_000),
                Layer::Bytes(60_000),
            ],
            precincts: vec![(6, 6)],
            tile_parts: Some(TilePartSplit::Resolution),
            sop: true,
            eph: true,
            packed,
            ..encode::Options::default()
        };
        let cs = encode::encode(&image, &opts).unwrap();
        encode::wrap_jp2(&image, &cs, &opts).unwrap()
    }

    fn word(f: &[u8], at: u64) -> u16 {
        u16::from_be_bytes([f[at as usize], f[at as usize + 1]])
    }

    #[test]
    fn written_indexes_read_back_and_point_at_what_they_name() {
        for packed in [None, Some(Packed::Tile)] {
            let src = file(packed);
            let out = append(&src).unwrap();
            let ix = read(&out).unwrap().expect("cidx");
            let doc = Document::parse(&out).unwrap();
            let data = &out[ix.offset as usize..(ix.offset + ix.length) as usize];
            let again = build(&Codestream::parse(data).unwrap(), data, ix.offset).unwrap();
            assert_eq!(ix, again);
            let want = Document::parse(&src).unwrap().decode(&src).unwrap();
            assert_eq!(doc.decode(&out).unwrap(), want);
            assert_eq!(append(&out).unwrap(), out);
            let base = ix.offset;
            assert_eq!(word(&out, base), markers::SOC);
            assert_eq!(word(&out, base + ix.main.length), markers::SOT);
            for h in std::iter::once(&ix.main).chain(&ix.tile_headers) {
                for &(code, off, len) in &h.segments {
                    assert_eq!(word(&out, base + off - 2), code);
                    assert_eq!(word(&out, base + off), len);
                }
            }
            assert_eq!(ix.tile_parts.len(), 6);
            let mut parts = 0;
            for (t, row) in ix.tile_parts.iter().enumerate() {
                assert_eq!(row.len(), doc.codestream.parts(t as u32).count());
                for &(off, len) in row {
                    assert_eq!(word(&out, base + off), markers::SOT);
                    parts += len;
                }
            }
            let sots = ix
                .tile_headers
                .iter()
                .flat_map(|h| &h.segments)
                .filter(|s| s.0 == markers::SOT)
                .count();
            assert_eq!(sots, doc.codestream.tile_parts.len());
            let packets: u64 = ix.packets.iter().flatten().flatten().map(|p| p.1).sum();
            let heads: u64 = doc
                .codestream
                .tile_parts
                .iter()
                .map(|p| (p.data.start - p.offset) as u64)
                .sum();
            assert_eq!(packets + heads, parts, "{packed:?}");
            for (c, comp) in ix.packet_headers.iter().enumerate() {
                for (t, row) in comp.iter().enumerate() {
                    for (k, &(off, len)) in row.iter().enumerate() {
                        let (poff, plen) = ix.packets[c][t][k];
                        assert!(off == poff && len <= plen);
                        if len > 0 {
                            assert_eq!(word(&out, base + off), markers::SOP);
                            assert_eq!(word(&out, base + off + len - 2), markers::EPH);
                        }
                    }
                }
            }
            assert_eq!(ix.packet_headers.is_empty(), packed.is_some());
        }
    }
}
