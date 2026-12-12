//! Codestream profiles (Rsiz): cinema, broadcast and IMF constraints.

use crate::Document;
use crate::codestream::{
    Codestream, ComponentCoding, HeaderParams, PocEntry, Progression, markers,
};
use crate::decode::Image;
use crate::decode::geom;
use crate::decode::t2::packet_spans;
use crate::encode::{self, Layer, Options, TilePartSplit};
use crate::error::{Error, Result};

/// Profile family signalled in Rsiz.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Profile 0.
    Profile0,
    /// Profile 1.
    Profile1,
    /// 2K digital cinema.
    Cinema2k,
    /// 4K digital cinema.
    Cinema4k,
    /// Scalable 2K digital cinema.
    Scalable2k,
    /// Scalable 4K digital cinema.
    Scalable4k,
    /// Long-term storage cinema.
    LongTerm,
    /// Broadcast contribution, single tile.
    BroadcastSingle,
    /// Broadcast contribution, multi-tile.
    BroadcastMulti,
    /// Broadcast contribution, multi-tile reversible.
    BroadcastReversible,
    /// IMF 2K.
    Imf2k,
    /// IMF 4K.
    Imf4k,
    /// IMF 8K.
    Imf8k,
    /// IMF 2K reversible.
    Imf2kReversible,
    /// IMF 4K reversible.
    Imf4kReversible,
    /// IMF 8K reversible.
    Imf8kReversible,
}

use Family::*;

/// A profile with its levels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Profile {
    /// Family.
    pub family: Family,
    /// Main level for broadcast and IMF.
    pub mainlevel: u8,
    /// Sub-level for IMF.
    pub sublevel: u8,
    /// HTJ2K variant.
    pub ht: bool,
    /// Frame rate for sample and bit rate limits.
    pub fps: Option<f64>,
}

/// A broken profile rule.
#[derive(Debug, Clone, PartialEq)]
pub struct Violation {
    /// Clause or table of the rule.
    pub rule: &'static str,
    /// What breaks it.
    pub detail: String,
    /// Ratio of the actual size to the byte limit, for size rules.
    pub excess: Option<f64>,
}

/// Result of a profile check.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Rsiz of the codestream.
    pub rsiz: u16,
    /// Profile checked against.
    pub profile: Option<Profile>,
    /// Rules broken.
    pub violations: Vec<Violation>,
    /// Observations that do not break a rule.
    pub notes: Vec<String>,
}

type Caps = (f64, f64, Option<(f64, f64)>);
type Grouping = (usize, Box<dyn Fn(usize, u32, u16, u32) -> usize>);

const IMF_SUBLEVELS: [u8; 12] = [0, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const LEVEL_MSAMPLES: [f64; 12] = [
    0.0, 65.0, 130.0, 195.0, 260.0, 520.0, 1200.0, 2400.0, 4800.0, 9600.0, 19200.0, 38400.0,
];
const BROADCAST_MBITS: [f64; 12] = [
    0.0, 200.0, 200.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 12800.0, 25600.0, 51200.0,
];
const IMF_MBITS: [f64; 10] = [
    0.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 12800.0, 25600.0, 51200.0,
];

const NAMES: [(&str, Family); 16] = [
    ("profile0", Profile0),
    ("profile1", Profile1),
    ("cinema2k", Cinema2k),
    ("cinema4k", Cinema4k),
    ("cinema2k-scalable", Scalable2k),
    ("cinema4k-scalable", Scalable4k),
    ("cinema-lts", LongTerm),
    ("broadcast-single", BroadcastSingle),
    ("broadcast-multi", BroadcastMulti),
    ("broadcast-reversible", BroadcastReversible),
    ("imf2k", Imf2k),
    ("imf4k", Imf4k),
    ("imf8k", Imf8k),
    ("imf2k-rev", Imf2kReversible),
    ("imf4k-rev", Imf4kReversible),
    ("imf8k-rev", Imf8kReversible),
];

impl Family {
    fn is_cinema(self) -> bool {
        matches!(self, Cinema2k | Cinema4k | Scalable2k | Scalable4k)
    }
    fn is_broadcast(self) -> bool {
        matches!(self, BroadcastSingle | BroadcastMulti | BroadcastReversible)
    }
    fn is_imf(self) -> bool {
        matches!(
            self,
            Imf2k | Imf4k | Imf8k | Imf2kReversible | Imf4kReversible | Imf8kReversible
        )
    }
    fn is_imf_reversible(self) -> bool {
        matches!(self, Imf2kReversible | Imf4kReversible | Imf8kReversible)
    }
    fn table(self) -> &'static str {
        match self {
            Profile0 | Profile1 => "Table A.45",
            Cinema2k | Cinema4k | Scalable2k | Scalable4k | LongTerm => "Table A.46",
            BroadcastSingle | BroadcastMulti | BroadcastReversible => "Table A.48",
            Imf2k | Imf4k | Imf8k => "Table A.51",
            _ => "Table A.52",
        }
    }
    fn strict(self) -> bool {
        !matches!(self, Profile0 | Profile1)
    }
}

impl Profile {
    /// A profile of `family` with default levels and no frame rate.
    pub fn new(family: Family) -> Profile {
        Profile {
            family,
            mainlevel: if family == BroadcastReversible { 6 } else { 0 },
            sublevel: 0,
            ht: false,
            fps: None,
        }
    }

    /// Rsiz value of this profile.
    pub fn rsiz(&self) -> u16 {
        let ml = self.mainlevel as u16 & 0xF;
        let sl = (self.sublevel as u16 & 0xF) << 4;
        let base = match self.family {
            Profile0 => 1,
            Profile1 => 2,
            Cinema2k => 3,
            Cinema4k => 4,
            Scalable2k => 5,
            Scalable4k => 6,
            LongTerm => 7,
            BroadcastSingle => 0x0100 | ml,
            BroadcastMulti => 0x0200 | ml,
            BroadcastReversible => 0x0300 | ml,
            Imf2k => 0x0400 | sl | ml,
            Imf4k => 0x0500 | sl | ml,
            Imf8k => 0x0600 | sl | ml,
            Imf2kReversible => 0x0700 | sl | ml,
            Imf4kReversible => 0x0800 | sl | ml,
            Imf8kReversible => 0x0900 | sl | ml,
        };
        if self.ht { base | 0x4000 } else { base }
    }

    /// Profile signalled by `rsiz`; `None` for Part 2 or no profile.
    pub fn from_rsiz(rsiz: u16) -> Option<Profile> {
        if rsiz & 0x8000 != 0 {
            return None;
        }
        let ht = rsiz & 0x4000 != 0;
        let r = rsiz & 0x3FFF;
        let ml = (r & 0xF) as u8;
        let sl = ((r >> 4) & 0xF) as u8;
        let (family, mainlevel, sublevel) = match r {
            1 => (Profile0, 0, 0),
            2 => (Profile1, 0, 0),
            3 => (Cinema2k, 0, 0),
            4 => (Cinema4k, 0, 0),
            5 => (Scalable2k, 0, 0),
            6 => (Scalable4k, 0, 0),
            7 => (LongTerm, 0, 0),
            0x0100..=0x010F => (BroadcastSingle, ml, 0),
            0x0200..=0x020F => (BroadcastMulti, ml, 0),
            0x0300..=0x030F => (BroadcastReversible, ml, 0),
            0x0400..=0x09FF => (
                [
                    Imf2k,
                    Imf4k,
                    Imf8k,
                    Imf2kReversible,
                    Imf4kReversible,
                    Imf8kReversible,
                ][(r >> 8) as usize - 4],
                ml,
                sl,
            ),
            _ => return None,
        };
        Some(Profile {
            family,
            mainlevel,
            sublevel,
            ht,
            fps: None,
        })
    }

    /// Parses a name such as `cinema2k`, `broadcast-single@3` or `imf4k-ht@6.2`.
    pub fn parse(name: &str) -> Result<Profile> {
        let bad = || {
            Error::invalid(
                "profile",
                format!(
                    "unknown profile '{name}'; known: {}, cinema2k-48 and an @level or @main.sub suffix, -ht for IMF",
                    NAMES.iter().map(|n| n.0).collect::<Vec<_>>().join(" ")
                ),
            )
        };
        let lower = name.to_ascii_lowercase();
        let (base, level) = match lower.split_once('@') {
            Some((b, l)) => (b.to_string(), Some(l.to_string())),
            None => (lower.clone(), None),
        };
        let (base, ht) = match base.strip_suffix("-ht") {
            Some(b) => (b.to_string(), true),
            None => (base, false),
        };
        let (base, fps) = match base.strip_suffix("-48") {
            Some(b) if b == "cinema2k" => (b.to_string(), Some(48.0)),
            _ => (base, None),
        };
        let family = NAMES
            .iter()
            .find(|n| n.0 == base)
            .map(|n| n.1)
            .ok_or_else(bad)?;
        let mut p = Profile::new(family);
        p.fps = fps;
        if ht && !family.is_imf() {
            return Err(bad());
        }
        p.ht = ht;
        if let Some(l) = level {
            if !(family.is_broadcast() || family.is_imf()) {
                return Err(bad());
            }
            let (m, s) = match l.split_once('.') {
                Some((m, s)) => (m, Some(s)),
                None => (l.as_str(), None),
            };
            p.mainlevel = m.parse().map_err(|_| bad())?;
            if let Some(s) = s {
                if !family.is_imf() {
                    return Err(bad());
                }
                p.sublevel = s.parse().map_err(|_| bad())?;
            }
            if p.mainlevel > 15 || p.sublevel > 15 {
                return Err(bad());
            }
        }
        Ok(p)
    }

    /// Name in the form accepted by [`Profile::parse`].
    pub fn name(&self) -> String {
        let base = NAMES
            .iter()
            .find(|n| n.1 == self.family)
            .map_or("", |n| n.0);
        let mut s = base.to_string();
        if self.ht {
            s.push_str("-ht");
        }
        if self.family.is_imf() {
            s.push_str(&format!("@{}.{}", self.mainlevel, self.sublevel));
        } else if self.family.is_broadcast() {
            s.push_str(&format!("@{}", self.mainlevel));
        }
        s
    }

    fn cinema_fps(&self) -> f64 {
        self.fps.unwrap_or(24.0)
    }

    fn caps(&self) -> Option<Caps> {
        let f = self.cinema_fps() * 8.0;
        match self.family {
            Cinema2k | Cinema4k => Some(((250e6 / f).floor(), (200e6 / f).floor(), None)),
            Scalable2k | Scalable4k => Some((
                (500e6 / f).floor(),
                (400e6 / f).floor(),
                Some(((250e6 / f).floor(), (200e6 / f).floor())),
            )),
            _ => None,
        }
    }

    fn rate_limits(&self) -> (Option<f64>, Option<f64>) {
        let ml = self.mainlevel as usize;
        let samples = LEVEL_MSAMPLES.get(ml).copied().filter(|&v| v > 0.0);
        match self.family {
            BroadcastReversible => (
                (ml == 6 || ml == 7).then_some(520.0),
                (ml == 6).then_some(1600.0),
            ),
            f if f.is_broadcast() => (
                samples,
                BROADCAST_MBITS.get(ml).copied().filter(|&v| v > 0.0),
            ),
            f if f.is_imf() => (
                samples,
                IMF_MBITS
                    .get(self.sublevel as usize)
                    .copied()
                    .filter(|&v| v > 0.0),
            ),
            _ => (None, None),
        }
    }

    /// Byte limit of one frame, when the profile or its rate limits give one.
    pub fn frame_bytes(&self) -> Option<f64> {
        if let Some((total, _, layer0)) = self.caps() {
            return Some(layer0.map_or(total, |_| total));
        }
        let (_, mbits) = self.rate_limits();
        Some((mbits? * 1e6 / (self.fps? * 8.0)).floor())
    }

    /// Sets the encoder options the profile requires for `image`.
    pub fn apply(&self, o: &mut Options, image: &Image) {
        let f = self.family;
        o.rsiz = self.rsiz();
        let comps = image.components.len();
        let first = &image.components[0];
        let (w, h) = (first.width, first.height);
        if f != Profile1 {
            o.origin = (0, 0);
            o.tile_origin = (0, 0);
        }
        if f.strict() {
            o.progression = Progression::Cprl;
            o.tlm = true;
            o.tile_parts = Some(TilePartSplit::Component);
            o.modes = crate::codestream::BlockStyle(0);
            o.roi = None;
            o.packed = None;
            o.poc.clear();
            if f != LongTerm {
                o.precincts.clear();
            }
        }
        let single = |o: &mut Options| o.tile_size = None;
        match f {
            Profile0 => {
                if o.block.0 != o.block.1 || !(5..=6).contains(&o.block.0) {
                    o.block = (6, 6);
                }
                o.modes = crate::codestream::BlockStyle(o.modes.0 & 0x34);
                o.packed = None;
                if o.tile_size != Some((128, 128)) {
                    o.tile_size = None;
                }
                let need = levels_for(w.max(h), 128);
                o.levels = o.levels.max(need);
            }
            Profile1 => {
                o.block = (o.block.0.min(6), o.block.1.min(6));
                if o.tile_size.is_none() {
                    let need = levels_for(w.max(h), 128);
                    o.levels = o.levels.max(need);
                }
            }
            Cinema2k | Cinema4k | Scalable2k | Scalable4k => {
                single(o);
                o.block = (5, 5);
                o.levels = match f {
                    Cinema2k | Scalable2k => o.levels.min(5),
                    _ if o.levels == 5 => 6,
                    _ => o.levels.clamp(1, 6),
                };
                o.mct = Some(comps == 3);
                o.reversible = false;
                let (total, _, layer0) = self.caps().expect("cinema caps");
                if matches!(f, Scalable2k | Scalable4k) {
                    o.sop = false;
                    o.eph = false;
                    o.plt = true;
                    o.reversible = false;
                    o.layers = vec![
                        Layer::Bytes(layer0.expect("layer 0 cap").0 as u64),
                        Layer::Bytes(total as u64),
                    ];
                } else if !o.reversible {
                    o.layers = vec![Layer::Bytes(total as u64)];
                } else {
                    o.layers = vec![Layer::All];
                }
            }
            LongTerm => {
                o.tile_size = o.tile_size.filter(|&(tw, th)| tw >= 1024 && th >= 512);
                o.block = (o.block.0.min(6), o.block.1.min(6));
                o.modes = crate::codestream::BlockStyle(0);
                o.sop = true;
                o.eph = true;
                o.plt = true;
                let need = levels_for(w.max(h), 64);
                o.levels = o.levels.max(need);
                o.layers.truncate(5);
                if !o.precincts.is_empty() {
                    o.precincts = o
                        .precincts
                        .iter()
                        .map(|&(x, y)| (x.max(o.block.0 + 1), y.max(o.block.1 + 1)))
                        .collect();
                }
            }
            BroadcastSingle | BroadcastMulti | BroadcastReversible => {
                if f == BroadcastSingle {
                    single(o);
                }
                if !(5..=7).contains(&o.block.0) || !(5..=6).contains(&o.block.1) {
                    o.block = (6, 6);
                }
                o.levels = o.levels.clamp(1, 5);
                o.reversible = f == BroadcastReversible;
                o.layers.truncate(1);
                if o.layers.is_empty() || o.reversible && o.layers == [Layer::Interpolated] {
                    o.layers = vec![Layer::All];
                }
            }
            _ => {
                if !f.is_imf_reversible() {
                    single(o);
                }
                o.block = (5, 5);
                let xt = o.tile_size.map_or(w, |t| t.0);
                let max = imf_levels(f, xt);
                o.levels = o.levels.clamp(1, max);
                o.reversible = f.is_imf_reversible();
                o.layers.truncate(1);
            }
        }
        self.finish(o);
    }

    /// Completes `o` after layer and rate settings: Rsiz, HT mode, precincts and progression.
    pub fn finish(&self, o: &mut Options) {
        let f = self.family;
        o.rsiz = self.rsiz();
        if self.ht {
            o.modes = crate::codestream::BlockStyle(0x40);
        }
        if (f.is_cinema() || f.is_broadcast() || f.is_imf()) && o.precincts.is_empty() {
            let mut p = vec![(8u8, 8u8); o.levels as usize];
            p.push((7, 7));
            o.precincts = p;
        }
        let nl = o.levels;
        let cprl = |rs: u8, le: u16, re: u8| PocEntry {
            resolution_start: rs,
            component_start: 0,
            layer_end: le,
            resolution_end: re,
            component_end: 3,
            progression: Progression::Cprl,
        };
        match f {
            _ if !o.poc.is_empty() => {}
            Cinema4k => o.poc = vec![cprl(0, 1, nl), cprl(nl, 1, nl + 1)],
            Scalable2k => o.poc = vec![cprl(0, 1, nl + 1), cprl(0, 2, nl + 1)],
            Scalable4k => {
                o.poc = vec![
                    cprl(0, 1, nl),
                    cprl(nl, 1, nl + 1),
                    cprl(0, 2, nl),
                    cprl(nl, 2, nl + 1),
                ]
            }
            _ => {}
        }
        if let Some(cap) = self.frame_bytes() {
            for l in o.layers.iter_mut() {
                if let Layer::Bytes(b) = l {
                    *b = (*b).min(cap as u64);
                }
            }
            if !o.reversible && o.layers.last() == Some(&Layer::All) {
                *o.layers.last_mut().expect("layer") = Layer::Bytes(cap as u64);
            }
        }
    }
}

fn levels_for(size: u32, limit: u32) -> u8 {
    let mut n = 0u8;
    while size.div_ceil(1 << n) > limit && n < 32 {
        n += 1;
    }
    n
}

fn imf_levels(f: Family, xt: u32) -> u8 {
    let cap = match f {
        Imf2k | Imf2kReversible => 5,
        Imf4k | Imf4kReversible => 6,
        _ => 7,
    };
    if !f.is_imf_reversible() {
        return cap;
    }
    let by_tile = match xt {
        0..=2047 => 4,
        2048..=4095 => 5,
        4096..=8191 => 6,
        _ => 7,
    };
    by_tile.min(cap)
}

struct Checker<'a> {
    out: &'a mut Vec<Violation>,
}

impl Checker<'_> {
    fn fail(&mut self, rule: &'static str, detail: String) {
        self.out.push(Violation {
            rule,
            detail,
            excess: None,
        });
    }

    fn budget(&mut self, rule: &'static str, what: &str, bytes: f64, cap: f64) {
        if bytes > cap {
            self.out.push(Violation {
                rule,
                detail: format!("{what} is {bytes} bytes, more than the {cap} allowed"),
                excess: Some(bytes / cap),
            });
        }
    }
}

fn main_segments<'a>(data: &'a [u8], cs: &Codestream) -> impl Iterator<Item = u16> + use<'a> {
    let end = cs.tile_parts.first().map_or(data.len(), |p| p.offset);
    let mut pos = 2usize;
    std::iter::from_fn(move || {
        let head = data.get(pos..pos + 4).filter(|_| pos + 4 <= end)?;
        let marker = u16::from_be_bytes([head[0], head[1]]);
        pos += 2 + u16::from_be_bytes([head[2], head[3]]) as usize;
        Some(marker)
    })
}

fn headers_with(cs: &Codestream, f: impl Fn(&HeaderParams) -> bool) -> bool {
    cs.tile_parts.iter().any(|p| f(&p.header))
}

fn tile_codings(cs: &Codestream) -> Vec<(u32, usize, ComponentCoding)> {
    let mut out = Vec::new();
    for t in 0..cs.siz.tile_count() as u32 {
        for c in 0..cs.siz.components.len() {
            out.push((t, c, cs.coding_for(Some(t as u16), c as u16).clone()));
        }
    }
    out
}

/// Checks the first codestream of a raw codestream or JP2 file; `wanted` defaults to the Rsiz profile.
pub fn check(file: &[u8], wanted: Option<Profile>) -> Result<Report> {
    let doc = Document::parse_strict(file)?;
    check_codestream_parsed(&doc.codestream, doc.codestream_bytes(file), wanted)
}

/// Checks a raw codestream; `wanted` defaults to the Rsiz profile.
pub fn check_codestream(data: &[u8], wanted: Option<Profile>) -> Result<Report> {
    let cs = Codestream::parse_strict(data)?;
    check_codestream_parsed(&cs, data, wanted)
}

fn check_codestream_parsed(
    cs: &Codestream,
    data: &[u8],
    wanted: Option<Profile>,
) -> Result<Report> {
    let siz = &cs.siz;
    let mut violations = Vec::new();
    let mut notes = Vec::new();
    let signalled = Profile::from_rsiz(siz.rsiz);
    let profile = match wanted {
        Some(w) => {
            if siz.rsiz != w.rsiz() {
                violations.push(Violation {
                    rule: "Table A.10 Rsiz",
                    detail: format!(
                        "Rsiz is 0x{:04X} but {} needs 0x{:04X}",
                        siz.rsiz,
                        w.name(),
                        w.rsiz()
                    ),
                    excess: None,
                });
            }
            Some(w)
        }
        None => signalled,
    };
    let Some(p) = profile else {
        if siz.rsiz != 0 && siz.rsiz & 0x8000 == 0 && siz.rsiz & 0x4000 == 0 {
            violations.push(Violation {
                rule: "Table A.10 Rsiz",
                detail: format!("Rsiz 0x{:04X} is a reserved value", siz.rsiz),
                excess: None,
            });
        } else {
            notes.push(format!(
                "Rsiz 0x{:04X} names no restricted profile; nothing to check",
                siz.rsiz
            ));
        }
        return Ok(Report {
            rsiz: siz.rsiz,
            profile: None,
            violations,
            notes,
        });
    };
    let f = p.family;
    let mut k = Checker {
        out: &mut violations,
    };
    let t = f.table();
    let nc = siz.components.len();
    let cod = cs.main.cod.as_ref().expect("COD checked during parse");
    let codings = tile_codings(cs);

    if f.is_broadcast() {
        let ok = match f {
            BroadcastReversible => matches!(p.mainlevel, 6 | 7),
            _ => p.mainlevel <= 11,
        };
        if !ok {
            k.fail(
                "Table A.10 Rsiz",
                format!("broadcast mainlevel {} is not defined", p.mainlevel),
            );
        }
    }
    if f.is_imf() {
        if p.mainlevel > 11 {
            k.fail(
                "Table A.53",
                format!("IMF mainlevel {} is not defined", p.mainlevel),
            );
        } else if p.mainlevel > 0 && p.sublevel > IMF_SUBLEVELS[p.mainlevel as usize]
            || p.mainlevel == 0 && p.sublevel > 0
        {
            k.fail(
                "Table A.53",
                format!(
                    "sublevel {} is not allowed at mainlevel {}",
                    p.sublevel, p.mainlevel
                ),
            );
        }
    }

    let has_cap15 = cs.cap.as_ref().is_some_and(|c| c.has_part(15));
    let any_ht = codings.iter().any(|(_, _, c)| c.block_style.ht());
    if p.ht {
        if !has_cap15 {
            k.fail(
                "HT profile",
                "the CAP marker does not signal Part 15".into(),
            );
        }
        if siz.rsiz & 0x4000 == 0 {
            k.fail(
                "HT profile",
                "Rsiz does not set the extended capabilities bit".into(),
            );
        }
    } else if any_ht {
        k.fail(
            "Table A.10 Rsiz",
            "HT code-blocks need the HT variant of the profile".into(),
        );
    }

    let (w, h) = (siz.width, siz.height);
    let size_cap = match f {
        Cinema2k | Scalable2k => Some((2048, 1080)),
        Cinema4k | Scalable4k => Some((4096, 2160)),
        LongTerm => Some((16384, 8640)),
        Imf2k | Imf2kReversible => Some((2048, 1556)),
        Imf4k | Imf4kReversible => Some((4096, 3112)),
        Imf8k | Imf8kReversible => Some((8192, 6224)),
        _ => None,
    };
    if let Some((mw, mh)) = size_cap
        && (w > mw || h > mh)
    {
        k.fail(t, format!("image size {w}x{h} exceeds {mw}x{mh}"));
    }
    if f != Profile1 && (siz.x0 | siz.y0 | siz.tile_x0 | siz.tile_y0) != 0 {
        k.fail(
            t,
            format!(
                "image origin {},{} and tile origin {},{} must be 0",
                siz.x0, siz.y0, siz.tile_x0, siz.tile_y0
            ),
        );
    }
    let one_tile = siz.tile_width as u64 + siz.tile_x0 as u64 >= w as u64
        && siz.tile_height as u64 + siz.tile_y0 as u64 >= h as u64;
    let tiles = siz.tile_count();
    let (tw, th) = (siz.tile_width, siz.tile_height);
    let tiles_ok = match f {
        Profile0 => one_tile || (tw == 128 && th == 128),
        Profile1 => {
            let m = siz
                .components
                .iter()
                .map(|c| c.dx.min(c.dy) as u32)
                .min()
                .unwrap_or(1);
            one_tile || (tw == th && tw / m <= 1024)
        }
        LongTerm => one_tile || (tw >= 1024 && th >= 512),
        BroadcastMulti | BroadcastReversible => {
            let rects: Vec<_> = (0..tiles as u32).map(|i| geom::tile_rect(siz, i)).collect();
            let same = rects
                .iter()
                .all(|r| r.width() == rects[0].width() && r.height() == rects[0].height());
            one_tile || (tiles == 4 && same && h / 4 <= th && th <= h && w / 2 <= tw && tw <= w)
        }
        Imf2kReversible => one_tile || (tw == th && tw == 1024),
        Imf4kReversible => one_tile || (tw == th && [1024, 2048].contains(&tw)),
        Imf8kReversible => one_tile || (tw == th && [1024, 2048, 4096].contains(&tw)),
        _ => one_tile,
    };
    if !tiles_ok {
        k.fail(
            t,
            format!(
                "{tiles} tiles of {tw}x{th} is not an allowed tiling for {}",
                p.name()
            ),
        );
    }

    let subs: Vec<(u8, u8)> = siz.components.iter().map(|c| (c.dx, c.dy)).collect();
    let sub_ok = match f {
        Profile0 => subs
            .iter()
            .all(|&(x, y)| [1, 2, 4].contains(&x) && [1, 2, 4].contains(&y)),
        Cinema2k | Cinema4k | Scalable2k | Scalable4k => subs.iter().all(|&s| s == (1, 1)),
        f if f.is_broadcast() => {
            subs.iter().all(|s| s.1 == 1)
                && (subs.iter().all(|s| s.0 == 1)
                    || subs
                        .iter()
                        .enumerate()
                        .all(|(i, s)| s.0 == if i == 0 || i == 3 { 1 } else { 2 }))
        }
        f if f.is_imf() => {
            subs.iter().all(|s| s.1 == 1)
                && (subs.iter().all(|s| s.0 == 1)
                    || subs
                        .iter()
                        .enumerate()
                        .all(|(i, s)| s.0 == if i == 0 { 1 } else { 2 }))
        }
        _ => true,
    };
    if !sub_ok {
        k.fail(t, format!("sub-sampling {subs:?} is not allowed"));
    }
    let count_ok = match f {
        Cinema2k | Cinema4k | Scalable2k | Scalable4k => nc == 3,
        LongTerm => nc <= 8,
        f if f.is_broadcast() => nc <= 4,
        f if f.is_imf() => nc <= 3,
        _ => true,
    };
    if !count_ok {
        k.fail(t, format!("{nc} components"));
    }
    let depth = match f {
        Cinema2k | Cinema4k | Scalable2k | Scalable4k => Some((12, 12)),
        f if f.is_broadcast() => Some((8, 12)),
        f if f.is_imf() => Some((8, 16)),
        _ => None,
    };
    if let Some((lo, hi)) = depth {
        for (i, c) in siz.components.iter().enumerate() {
            if c.signed || c.precision < lo || c.precision > hi {
                k.fail(
                    t,
                    format!(
                        "component {i} has {} bits{}; {} unsigned are required",
                        c.precision,
                        if c.signed { " signed" } else { "" },
                        if lo == hi {
                            format!("{lo} bits")
                        } else {
                            format!("{lo} to {hi} bits")
                        }
                    ),
                );
            }
        }
    }

    let rgns: Vec<u8> = cs
        .main
        .rgn
        .values()
        .chain(cs.tile_parts.iter().flat_map(|p| p.header.rgn.values()))
        .map(|r| r.shift)
        .collect();
    if f.strict() {
        if !rgns.is_empty() {
            k.fail(t, "region of interest (RGN) is not allowed".into());
        }
    } else if rgns.iter().any(|&s| s > 37) {
        k.fail(t, "RGN shift above 37".into());
    }
    if f != Profile1 {
        if !cs.ppm.is_empty() || cs.tile_parts.iter().any(|p| !p.ppt.is_empty()) {
            k.fail(t, "packed packet headers (PPM, PPT) are not allowed".into());
        }
        if headers_with(cs, |h| h.cod.is_some() || !h.coc.is_empty()) {
            k.fail(t, "COD and COC are allowed in the main header only".into());
        }
        if (f == Profile0 || f.is_broadcast() || f.is_imf() || f.is_cinema() || f == LongTerm)
            && headers_with(cs, |h| h.qcd.is_some() || !h.qcc.is_empty())
        {
            k.fail(t, "QCD and QCC are allowed in the main header only".into());
        }
    }

    let levels: Vec<u8> = codings.iter().map(|(_, _, c)| c.levels).collect();
    let same_levels = levels.iter().all(|&l| l == levels[0]);
    let level_range = match f {
        Cinema2k | Scalable2k => Some((0, 5)),
        Cinema4k | Scalable4k => Some((1, 6)),
        f if f.is_broadcast() => Some((1, 5)),
        f if f.is_imf() => Some((1, imf_levels(f, tw.min(w)))),
        _ => None,
    };
    if f.strict() && !same_levels {
        k.fail(
            t,
            "every component of every tile needs the same number of decomposition levels".into(),
        );
    }
    if let Some((lo, hi)) = level_range
        && let Some(&l) = levels.iter().find(|&&l| l < lo || l > hi)
    {
        k.fail(
            t,
            format!("{l} decomposition levels; {lo} to {hi} are allowed"),
        );
    }
    let ll_limit = match f {
        Profile0 | Profile1 => Some(128),
        LongTerm => Some(64),
        _ => None,
    };
    if let Some(limit) = ll_limit {
        for (ti, c, cc) in &codings {
            if *c >= 4 && f != LongTerm {
                continue;
            }
            let d = 1u64 << cc.levels.min(40);
            let (span_x, span_y) = if f == Profile1 {
                let r = geom::tile_rect(siz, *ti);
                (
                    (r.x1 as u64).div_ceil(d) - (r.x0 as u64).div_ceil(d),
                    (r.y1 as u64).div_ceil(d) - (r.y0 as u64).div_ceil(d),
                )
            } else if one_tile {
                (
                    ((w - siz.x0) as u64).div_ceil(d),
                    ((h - siz.y0) as u64).div_ceil(d),
                )
            } else {
                (0, 0)
            };
            if span_x > limit || span_y > limit {
                k.fail(
                    t,
                    format!(
                        "the lowest resolution of component {c} in tile {ti} is {span_x}x{span_y}, above {limit}x{limit}"
                    ),
                );
                break;
            }
        }
    }

    let layer_counts: Vec<u16> = std::iter::once(cod.layers)
        .chain(
            cs.tile_parts
                .iter()
                .filter_map(|p| p.header.cod.as_ref().map(|c| c.layers)),
        )
        .collect();
    let layer_range = match f {
        Cinema2k | Cinema4k => Some((1, 1)),
        Scalable2k | Scalable4k => Some((2, 2)),
        LongTerm => Some((1, 5)),
        f if f.is_broadcast() || f.is_imf() => Some((1, 1)),
        _ => None,
    };
    if let Some((lo, hi)) = layer_range
        && let Some(&l) = layer_counts.iter().find(|&&l| l < lo || l > hi)
    {
        k.fail(t, format!("{l} quality layers; {lo} to {hi} are allowed"));
    }

    let mut block_seen = None;
    let mut transform_seen = None;
    for (ti, c, cc) in &codings {
        let (x, y) = (cc.block_width_exp, cc.block_height_exp);
        let ok = match f {
            Profile0 => (x, y) == (5, 5) || (x, y) == (6, 6),
            Profile1 | LongTerm => x <= 6 && y <= 6,
            f if f.is_broadcast() => (5..=7).contains(&x) && (5..=6).contains(&y),
            _ => (x, y) == (5, 5),
        };
        if !ok {
            k.fail(
                t,
                format!(
                    "code-blocks of {}x{} in component {c}, tile {ti}",
                    1u32 << x,
                    1u32 << y
                ),
            );
        }
        if f.is_broadcast() && block_seen.is_some_and(|b| b != (x, y)) {
            k.fail(t, "code-block sizes differ between components".into());
        }
        block_seen = Some((x, y));
        let style = cc.block_style.0;
        let allowed = match f {
            Profile0 => 0x34,
            Profile1 => 0xFF,
            LongTerm => 0x35,
            _ if p.ht => 0x40,
            _ => 0,
        };
        let style_ok = if p.ht && f.is_imf() {
            style == 0x40
        } else {
            style & !allowed == 0
        };
        if !style_ok {
            k.fail(
                t,
                format!("code-block style 0x{style:02X} in component {c}, tile {ti}"),
            );
        }
        let need = match f {
            Scalable2k | Scalable4k | BroadcastSingle | BroadcastMulti | Imf2k | Imf4k | Imf8k => {
                Some(false)
            }
            BroadcastReversible | Imf2kReversible | Imf4kReversible | Imf8kReversible => Some(true),
            _ => None,
        };
        if let Some(rev) = need
            && cc.reversible() != rev
        {
            k.fail(
                t,
                format!(
                    "component {c}, tile {ti} uses the {} wavelet; the profile needs {}",
                    if cc.reversible() { "5/3" } else { "9/7" },
                    if rev { "5/3" } else { "9/7" }
                ),
            );
        }
        if f.strict() && transform_seen.is_some_and(|r| r != cc.transform) {
            k.fail(t, "the wavelet differs between components".into());
        }
        transform_seen = Some(cc.transform);
        let std_prec = f.is_cinema() || f.is_broadcast() || f.is_imf();
        if std_prec {
            let bad = cc
                .precincts
                .iter()
                .enumerate()
                .any(|(r, &pp)| pp != if r == 0 { (7, 7) } else { (8, 8) });
            if bad {
                k.fail(
                    t,
                    format!(
                        "precincts {:?} in component {c}, tile {ti}; 128x128 at the lowest resolution and 256x256 elsewhere are required",
                        cc.precincts
                    ),
                );
            }
        }
        if f == LongTerm
            && cc
                .precincts
                .iter()
                .any(|&(px, py)| px < cc.block_width_exp || py < cc.block_height_exp)
        {
            k.fail(t, "precincts smaller than the code-blocks".into());
        }
        if f == Profile0 {
            let r = geom::tile_rect(siz, *ti);
            let comp = &siz.components[*c];
            let tcr = geom::tile_component_rect(r, comp.dx, comp.dy);
            for res in geom::resolutions(tcr, cc) {
                if res.rect.width() <= 128 && res.rect.height() <= 128 && res.precinct_count() > 1 {
                    k.fail(
                        t,
                        format!(
                            "resolution {} of component {c}, tile {ti} is at most 128x128 but has {} precincts",
                            res.r,
                            res.precinct_count()
                        ),
                    );
                    break;
                }
            }
        }
    }

    let sop = cod.sop();
    let eph = cod.eph();
    let user_precincts = cod.style & 1 != 0;
    match f {
        Cinema2k | Cinema4k if !user_precincts => {
            k.fail(t, "Scod must signal user-defined precincts".into());
        }
        Scalable2k | Scalable4k if sop || eph || !user_precincts => {
            k.fail(
                t,
                "Scod must signal precincts and neither SOP nor EPH".into(),
            );
        }
        LongTerm if !(sop && eph) => {
            k.fail(t, "every packet needs SOP and EPH markers".into());
        }
        _ => {}
    }
    if f.strict() {
        let progs = std::iter::once(cod.progression).chain(
            cs.tile_parts
                .iter()
                .filter_map(|p| p.header.cod.as_ref().map(|c| c.progression)),
        );
        for pr in progs {
            if pr != Progression::Cprl {
                k.fail(t, format!("{} progression; CPRL is required", pr.name()));
            }
        }
    }

    let tile_pocs = cs.tile_parts.iter().any(|p| !p.header.poc.is_empty());
    let main_pocs = cs.main.poc.clone();
    let nl = levels.first().copied().unwrap_or(0);
    let poc = |rs: u8, le: u16, re: u8| PocEntry {
        resolution_start: rs,
        component_start: 0,
        layer_end: le,
        resolution_end: re,
        component_end: 3,
        progression: Progression::Cprl,
    };
    let expected_poc: Option<Vec<PocEntry>> = match f {
        Cinema4k => Some(vec![poc(0, 1, nl), poc(nl, 1, nl + 1)]),
        Scalable2k => Some(vec![poc(0, 1, nl + 1), poc(0, 2, nl + 1)]),
        Scalable4k => Some(vec![
            poc(0, 1, nl),
            poc(nl, 1, nl + 1),
            poc(0, 2, nl),
            poc(nl, 2, nl + 1),
        ]),
        _ => None,
    };
    let poc_segments = main_segments(data, cs)
        .filter(|&m| m == markers::POC)
        .count();
    match (f, expected_poc) {
        (Profile0, _) => {
            let first = cs
                .main
                .poc
                .first()
                .into_iter()
                .chain(cs.tile_parts.iter().filter_map(|p| p.header.poc.first()));
            for e in first {
                if e.resolution_start != 0 || e.component_start != 0 {
                    k.fail(
                        t,
                        "the first progression change must start at resolution 0, component 0"
                            .into(),
                    );
                    break;
                }
            }
        }
        (Profile1, _) => {}
        (_, Some(want)) => {
            if tile_pocs || main_pocs != want || poc_segments != 1 {
                k.fail(
                    t,
                    format!(
                        "exactly one main-header POC with {:?} is required, found {:?}{}",
                        want,
                        main_pocs,
                        if tile_pocs { " and tile POCs" } else { "" }
                    ),
                );
            }
        }
        _ => {
            if tile_pocs || !main_pocs.is_empty() {
                k.fail(t, "progression order changes (POC) are not allowed".into());
            }
        }
    }

    if f == Profile0 {
        let firsts: Vec<_> = cs.tile_parts.iter().filter(|p| p.part == 0).collect();
        let last_first = cs.tile_parts.iter().rposition(|p| p.part == 0).unwrap_or(0);
        let first_later = cs.tile_parts.iter().position(|p| p.part > 0);
        let ordered = firsts.iter().enumerate().all(|(i, p)| p.tile as usize == i)
            && firsts.len() as u64 == tiles;
        if !ordered || first_later.is_some_and(|x| x < last_first) {
            k.fail(
                t,
                "the first tile-part of every tile must come first, in tile order".into(),
            );
        }
    }

    let groups: Option<Grouping> = match f {
        Cinema2k | LongTerm => Some((nc, Box::new(|c, _, _, _| c))),
        f if f.is_broadcast() || f.is_imf() => Some((nc, Box::new(|c, _, _, _| c))),
        Cinema4k => Some((6, Box::new(|c, r, _, nl| c + 3 * usize::from(r == nl)))),
        Scalable2k => Some((6, Box::new(|c, _, l, _| c + 3 * l as usize))),
        Scalable4k => Some((
            12,
            Box::new(|c, r, l, nl| c + 3 * usize::from(r == nl) + 6 * l as usize),
        )),
        _ => None,
    };
    let mut part_bytes: Vec<Vec<(f64, f64)>> = vec![Vec::new(); tiles as usize];
    for tp in &cs.tile_parts {
        let total = (tp.data.end - tp.offset) as f64;
        let plt: usize = tp.plt.iter().map(|(_, r)| r.len() + 5).sum();
        part_bytes[tp.tile as usize].push((total, total - plt as f64));
    }
    if let Some((count, group)) = &groups {
        for ti in 0..tiles as u32 {
            let parts: Vec<_> = cs.parts(ti).collect();
            if parts.len() != *count {
                k.fail(
                    t,
                    format!(
                        "tile {ti} has {} tile-parts; {count} are required",
                        parts.len()
                    ),
                );
                continue;
            }
            let spans = match packet_spans(cs, data, ti) {
                Ok(s) => s,
                Err(e) => {
                    k.fail(t, format!("the packets of tile {ti} cannot be read: {e}"));
                    continue;
                }
            };
            let mut bounds = Vec::new();
            let mut acc = 0;
            for p in &parts {
                acc += p.data.len();
                bounds.push(acc);
            }
            let mut start = 0usize;
            let mut wrong = None;
            for s in &spans {
                let part = bounds.partition_point(|&b| b <= start);
                let nl = cs.coding_for(Some(ti as u16), s.component as u16).levels as u32;
                if group(s.component, s.resolution, s.layer, nl) != part {
                    wrong = Some((s.component, s.resolution, s.layer, part));
                    break;
                }
                start = s.end;
            }
            if let Some((c, r, l, part)) = wrong {
                k.fail(
                    t,
                    format!(
                        "tile {ti}: the packet of component {c}, resolution {r}, layer {l} sits in tile-part {part}"
                    ),
                );
            }
            if matches!(f, Scalable2k | Scalable4k | LongTerm) {
                for (pi, p) in parts.iter().enumerate() {
                    let lens: usize = p
                        .plt
                        .iter()
                        .map(|(_, r)| data[r.clone()].iter().filter(|&&b| b & 0x80 == 0).count())
                        .sum();
                    let first = if pi == 0 { 0 } else { bounds[pi - 1] };
                    let packets = spans
                        .iter()
                        .scan(0usize, |s, x| {
                            let st = *s;
                            *s = x.end;
                            Some(st)
                        })
                        .filter(|&st| st >= first && st < bounds[pi])
                        .count();
                    if lens != packets {
                        k.fail(
                            t,
                            format!(
                                "tile {ti}, tile-part {pi}: PLT lists {lens} of {packets} packets"
                            ),
                        );
                    }
                }
            }
        }
    }
    if f.strict() {
        let entries: Vec<_> = cs.tlm.iter().flat_map(|(_, e)| e.iter()).collect();
        let complete = entries.len() == cs.tile_parts.len()
            && entries.iter().zip(&cs.tile_parts).all(|(e, p)| {
                e.length as usize == p.data.end - p.offset && e.tile.is_none_or(|x| x == p.tile)
            });
        if !complete {
            k.fail(
                t,
                format!(
                    "TLM must list all {} tile-parts, found {} entries",
                    cs.tile_parts.len(),
                    entries.len()
                ),
            );
        }
    }

    if let Some((total_cap, comp_cap, layer0)) = p.caps() {
        let fps = p.cinema_fps();
        let max_fps = if matches!(f, Cinema2k | Scalable2k) {
            60.0
        } else {
            30.0
        };
        if fps > max_fps {
            k.fail(t, format!("{fps} frames per second is above {max_fps}"));
        }
        let main = cs.tile_parts.first().map_or(data.len(), |p| p.offset) as f64;
        let parts = &part_bytes[0];
        let scalable = layer0.is_some();
        let size = |i: usize| {
            parts
                .get(i)
                .map_or(0.0, |b| if scalable { b.1 } else { b.0 })
        };
        let plt_total: f64 = parts.iter().map(|b| b.0 - b.1).sum();
        let total = data.len() as f64 - if scalable { plt_total } else { 0.0 };
        k.budget(t, &format!("the frame at {fps} fps"), total, total_cap);
        for c in 0..3 {
            let bytes = match f {
                Cinema2k | Cinema4k => size(c),
                Scalable2k => size(c) + size(c + 3),
                _ => size(c) + size(c + 6),
            };
            k.budget(t, &format!("component {c}"), bytes, comp_cap);
        }
        if let Some((l0_total, l0_comp)) = layer0 {
            let n = if f == Scalable2k { 3 } else { 6 };
            let l0: f64 = main + (0..n).map(size).sum::<f64>() + 2.0;
            k.budget(t, "quality layer 0", l0, l0_total);
            for c in 0..3 {
                k.budget(t, &format!("layer 0 of component {c}"), size(c), l0_comp);
            }
        }
    }
    let (msamples, mbits) = p.rate_limits();
    if msamples.is_some() || mbits.is_some() {
        match p.fps {
            None => notes.push(format!(
                "the {} limits depend on the frame rate; give one to check them",
                p.name()
            )),
            Some(fps) => {
                let avg: f64 = siz
                    .components
                    .iter()
                    .map(|c| 1.0 / (c.dx as f64 * c.dy as f64))
                    .sum();
                if let Some(m) = msamples {
                    let rate = avg * w as f64 * h as f64 * fps / 1e6;
                    if rate > m {
                        k.fail(
                            t,
                            format!("{rate:.1} Msamples/s at {fps} fps is above the level's {m}"),
                        );
                    }
                }
                if let Some(m) = mbits {
                    let cap = (m * 1e6 / (fps * 8.0)).floor();
                    k.budget(
                        t,
                        &format!("the frame at {fps} fps"),
                        data.len() as f64,
                        cap,
                    );
                }
            }
        }
    }
    Ok(Report {
        rsiz: siz.rsiz,
        profile: Some(p),
        violations,
        notes,
    })
}

fn describe(violations: &[Violation]) -> String {
    violations
        .iter()
        .map(|v| format!("[{}] {}", v.rule, v.detail))
        .collect::<Vec<_>>()
        .join("; ")
}

pub(crate) fn guard(codestream: &[u8], rsiz: u16) -> Result<()> {
    if rsiz == 0 || rsiz & 0x8000 != 0 {
        return Ok(());
    }
    let report = check_codestream(codestream, None)?;
    if report.violations.is_empty() {
        Ok(())
    } else {
        Err(Error::invalid(
            "profile",
            format!(
                "refusing to write a stream labelled Rsiz 0x{rsiz:04X} that breaks it: {}",
                describe(&report.violations)
            ),
        ))
    }
}

/// Encodes and re-rates until the codestream meets `profile`, or fails if it cannot.
pub fn encode(image: &Image, opts: &Options, profile: &Profile) -> Result<Vec<u8>> {
    let (msamples, mbits) = profile.rate_limits();
    if (msamples.is_some() || mbits.is_some()) && profile.fps.is_none() {
        return Err(Error::invalid(
            "profile",
            format!(
                "{} limits the sample and bit rates; give the frame rate so they can be enforced",
                profile.name()
            ),
        ));
    }
    if opts.roi.is_some() && profile.family.strict() {
        return Err(Error::invalid(
            "profile",
            format!(
                "refusing to write a {} stream: [{}] region of interest (RGN) is not allowed",
                profile.name(),
                profile.family.table()
            ),
        ));
    }
    let mut o = opts.clone();
    o.rsiz = profile.rsiz();
    for _ in 0..10 {
        let cs = encode::encode_unchecked(image, &o)?;
        let report = check_codestream(&cs, Some(*profile))?;
        if report.violations.is_empty() {
            return Ok(cs);
        }
        let over = report
            .violations
            .iter()
            .map(|v| v.excess)
            .collect::<Option<Vec<f64>>>();
        let shrinkable = o.layers.iter().any(|l| matches!(l, Layer::Bytes(_)));
        match over {
            Some(r) if shrinkable => {
                let ratio = r.iter().fold(1f64, |a, &b| a.max(b));
                for l in o.layers.iter_mut() {
                    if let Layer::Bytes(b) = l {
                        *b = ((*b as f64) / ratio * 0.995) as u64;
                    }
                }
            }
            _ => {
                return Err(Error::invalid(
                    "profile",
                    format!(
                        "refusing to write a {} stream: {}",
                        profile.name(),
                        describe(&report.violations)
                    ),
                ));
            }
        }
    }
    Err(Error::invalid(
        "profile",
        format!("could not meet the {} byte limits", profile.name()),
    ))
}

/// A profile of one's own: limits read from text, one `key = value` a line, `#` starting a comment.
/// Keys: `max_bytes`, `max_bits_per_pixel`, `levels` (N or MIN-MAX), `block` (WxH, the largest
/// allowed), `ht`, `reversible` (yes or no), `tiles` (none or WxH), `order`, `layers` (N or
/// MIN-MAX), `components`, `max_bits` (sample precision), `precincts` (yes for explicit ones, no
/// for none), and `sop`, `eph`, `tlm`, `plt` (yes to require, no to forbid).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rules {
    /// Codestream bytes at most.
    pub max_bytes: Option<u64>,
    /// Codestream bits per pixel of the reference grid at most.
    pub max_bits_per_pixel: Option<f64>,
    /// Decomposition levels allowed.
    pub levels: Option<(u8, u8)>,
    /// Largest code-block width and height.
    pub block: Option<(u32, u32)>,
    /// HT block coding required or forbidden.
    pub ht: Option<bool>,
    /// The reversible wavelet required or forbidden.
    pub reversible: Option<bool>,
    /// Tiles: `Some(None)` for a single tile, else their size.
    pub tiles: Option<Option<(u32, u32)>>,
    /// Progression order.
    pub order: Option<Progression>,
    /// Quality layers allowed.
    pub layers: Option<(u16, u16)>,
    /// Number of components.
    pub components: Option<usize>,
    /// Largest sample precision.
    pub max_bits: Option<u8>,
    /// Explicit precincts required or forbidden.
    pub precincts: Option<bool>,
    /// SOP, EPH, TLM and PLT markers required or forbidden.
    pub markers: [Option<bool>; 4],
}

const MARKERS: [&str; 4] = ["sop", "eph", "tlm", "plt"];

impl Rules {
    /// Reads rules; an unknown key or a bad value is an error naming its line.
    pub fn parse(text: &str) -> Result<Rules> {
        let mut r = Rules::default();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let bad = || Error::invalid("profile rules", format!("line {}: {line}", n + 1));
            let (k, v) = line.split_once('=').ok_or_else(bad)?;
            let (k, v) = (k.trim(), v.trim());
            let num = |s: &str| s.trim().parse::<u64>().map_err(|_| bad());
            let span = |s: &str| -> Result<(u64, u64)> {
                match s.split_once('-') {
                    Some((a, b)) => Ok((num(a)?, num(b)?)),
                    None => num(s).map(|n| (n, n)),
                }
            };
            let size = |s: &str| -> Result<(u32, u32)> {
                let (a, b) = s.split_once('x').ok_or_else(bad)?;
                Ok((num(a)? as u32, num(b)? as u32))
            };
            let yes = |s: &str| match s {
                "yes" | "true" | "required" => Ok(true),
                "no" | "false" | "forbidden" => Ok(false),
                _ => Err(bad()),
            };
            match k {
                "max_bytes" => r.max_bytes = Some(num(v)?),
                "max_bits_per_pixel" => r.max_bits_per_pixel = Some(v.parse().map_err(|_| bad())?),
                "levels" => r.levels = Some(span(v).map(|(a, b)| (a as u8, b as u8))?),
                "block" => r.block = Some(size(v)?),
                "ht" => r.ht = Some(yes(v)?),
                "reversible" => r.reversible = Some(yes(v)?),
                "tiles" => r.tiles = Some(if v == "none" { None } else { Some(size(v)?) }),
                "order" => {
                    use crate::codestream::Progression::*;
                    r.order = Some(match v.to_ascii_uppercase().as_str() {
                        "LRCP" => Lrcp,
                        "RLCP" => Rlcp,
                        "RPCL" => Rpcl,
                        "PCRL" => Pcrl,
                        "CPRL" => Cprl,
                        _ => return Err(bad()),
                    })
                }
                "layers" => r.layers = Some(span(v).map(|(a, b)| (a as u16, b as u16))?),
                "components" => r.components = Some(num(v)? as usize),
                "max_bits" => r.max_bits = Some(num(v)? as u8),
                "precincts" => r.precincts = Some(yes(v)?),
                m => match MARKERS.iter().position(|&x| x == m) {
                    Some(i) => r.markers[i] = Some(yes(v)?),
                    None => return Err(bad()),
                },
            }
        }
        Ok(r)
    }

    /// Encode options that meet the rules where an option can: levels, block size, HT,
    /// reversibility, tiles, order and markers.
    pub fn options(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some((_, hi)) = self.levels {
            out.extend([
                "--levels".into(),
                hi.min(5).max(self.levels.map_or(0, |l| l.0)).to_string(),
            ]);
        }
        if let Some((w, h)) = self.block {
            out.extend(["--blocks".into(), format!("{}x{}", w.min(64), h.min(64))]);
        }
        if self.ht == Some(true) {
            out.push("--ht".into());
        }
        match self.reversible {
            Some(true) => out.push("--lossless".into()),
            Some(false) => out.push("--irreversible".into()),
            None => {}
        }
        if let Some(Some((w, h))) = self.tiles {
            out.extend(["--tiles".into(), format!("{w}x{h}")]);
        }
        if let Some(o) = self.order {
            out.extend(["--order".into(), o.name().into()]);
        }
        for (i, m) in MARKERS.iter().enumerate() {
            if self.markers[i] == Some(true) {
                out.push(format!("--{m}"));
            }
        }
        if let Some(b) = self.max_bytes {
            out.extend(["--max-bytes".into(), b.to_string()]);
        }
        out
    }

    /// What in the first codestream of `file` breaks the rules.
    pub fn check(&self, file: &[u8]) -> Result<Vec<Violation>> {
        let doc = Document::parse_strict(file)?;
        let cs = &doc.codestream;
        let data = doc.codestream_bytes(file);
        let s = &cs.siz;
        let mut out = Vec::new();
        let mut fail = |rule: &'static str, detail: String| {
            out.push(Violation {
                rule,
                detail,
                excess: None,
            })
        };
        if let Some(m) = self.max_bytes.filter(|&m| data.len() as u64 > m) {
            fail("max_bytes", format!("{} bytes, over {m}", data.len()));
        }
        let pixels = (s.width - s.x0) as f64 * (s.height - s.y0) as f64;
        if let Some(m) = self
            .max_bits_per_pixel
            .filter(|&m| data.len() as f64 * 8.0 / pixels > m)
        {
            fail(
                "max_bits_per_pixel",
                format!(
                    "{:.4} bits a pixel, over {m}",
                    data.len() as f64 * 8.0 / pixels
                ),
            );
        }
        if let Some(n) = self.components.filter(|&n| n != s.components.len()) {
            fail(
                "components",
                format!("{} components, not {n}", s.components.len()),
            );
        }
        if let Some(m) = self.max_bits
            && let Some(c) = s.components.iter().find(|c| c.precision > m)
        {
            fail("max_bits", format!("{}-bit samples, over {m}", c.precision));
        }
        let single = (s.tile_width, s.tile_height) == (s.width - s.tile_x0, s.height - s.tile_y0);
        match self.tiles {
            Some(None) if !single => fail(
                "tiles",
                format!("tiles of {}x{}, not one", s.tile_width, s.tile_height),
            ),
            Some(Some(t)) if (s.tile_width, s.tile_height) != t => fail(
                "tiles",
                format!(
                    "tiles of {}x{}, not {}x{}",
                    s.tile_width, s.tile_height, t.0, t.1
                ),
            ),
            _ => {}
        }
        if let Some(cod) = &cs.main.cod {
            if let Some(o) = self.order.filter(|&o| o != cod.progression) {
                fail(
                    "order",
                    format!("{} order, not {}", cod.progression.name(), o.name()),
                );
            }
            if let Some((lo, hi)) = self
                .layers
                .filter(|&(lo, hi)| cod.layers < lo || cod.layers > hi)
            {
                fail("layers", format!("{} layers, not {lo} to {hi}", cod.layers));
            }
            for (i, on) in [cod.style & 2 != 0, cod.style & 4 != 0]
                .into_iter()
                .enumerate()
            {
                if let Some(want) = self.markers[i].filter(|&w| w != on) {
                    fail(
                        MARKERS[i],
                        format!(
                            "{} markers {}",
                            MARKERS[i].to_uppercase(),
                            if want { "missing" } else { "present" }
                        ),
                    );
                }
            }
        }
        let present = [
            !cs.tlm.is_empty(),
            cs.tile_parts.iter().any(|p| !p.plt.is_empty()),
        ];
        for (k, on) in present.into_iter().enumerate() {
            let i = k + 2;
            if let Some(want) = self.markers[i].filter(|&w| w != on) {
                fail(
                    MARKERS[i],
                    format!(
                        "{} markers {}",
                        MARKERS[i].to_uppercase(),
                        if want { "missing" } else { "present" }
                    ),
                );
            }
        }
        for (t, c, cc) in tile_codings(cs) {
            let at = format!("tile {t} component {c}");
            if let Some((lo, hi)) = self
                .levels
                .filter(|&(lo, hi)| cc.levels < lo || cc.levels > hi)
            {
                fail(
                    "levels",
                    format!("{at}: {} levels, not {lo} to {hi}", cc.levels),
                );
            }
            if let Some((w, h)) = self.block {
                let (bw, bh) = (1u32 << cc.block_width_exp, 1u32 << cc.block_height_exp);
                if bw > w || bh > h {
                    fail("block", format!("{at}: blocks of {bw}x{bh}, over {w}x{h}"));
                }
            }
            if let Some(want) = self.ht.filter(|&w| w != cc.block_style.ht()) {
                fail(
                    "ht",
                    format!(
                        "{at}: HT block coding {}",
                        if want { "missing" } else { "present" }
                    ),
                );
            }
            if let Some(want) = self.reversible.filter(|&w| w != (cc.transform == 1)) {
                fail(
                    "reversible",
                    format!(
                        "{at}: {} wavelet",
                        if want { "irreversible" } else { "reversible" }
                    ),
                );
            }
            let explicit = cc.precincts.iter().any(|&p| p != (15, 15));
            if let Some(want) = self.precincts.filter(|&w| w != explicit) {
                fail(
                    "precincts",
                    format!(
                        "{at}: precincts {}",
                        if want { "missing" } else { "present" }
                    ),
                );
            }
        }
        out.dedup_by(|a, b| a.rule == b.rule && a.detail == b.detail);
        Ok(out)
    }
}
