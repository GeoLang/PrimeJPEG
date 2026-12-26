use crate::error::{Error, Result};
use crate::reader::Reader;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Part2 {
    pub dfs: Vec<Dfs>,
    pub ads: Vec<Ads>,
    pub atk: Vec<Atk>,
    pub cbd: Option<Cbd>,
    pub mct: Vec<MctSegment>,
    pub mcc: Vec<MccSegment>,
    pub mco: Option<Vec<u8>>,
    pub nlt: Vec<Nlt>,
    pub dco: Option<Vec<f64>>,
    pub vms: Vec<Vms>,
}

impl Part2 {
    pub fn is_empty(&self) -> bool {
        *self == Part2::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dfs {
    pub index: u16,
    pub splits: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ads {
    pub index: u8,
    pub sublevels: Vec<u8>,
    pub structure: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiftingStep {
    pub offset: Option<i8>,
    pub epsilon: u8,
    pub beta: f64,
    pub coeffs: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Atk {
    pub index: u8,
    pub reversible: bool,
    pub whole_sample: bool,
    pub odd_first: bool,
    pub symmetric_extension: bool,
    pub k: f64,
    pub steps: Vec<LiftingStep>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cbd {
    pub depths: Vec<(u8, bool)>,
    pub count: usize,
}

impl Cbd {
    pub fn depth(&self, i: usize) -> (u8, bool) {
        self.depths
            .get(i)
            .or(self.depths.last())
            .copied()
            .unwrap_or((8, false))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MctSegment {
    pub z: u16,
    pub imct: u16,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MccSegment {
    pub z: u16,
    pub index: u8,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum NltKind {
    None,
    Gamma {
        e: f64,
        s: f64,
        t: f64,
        a: f64,
        b: f64,
    },
    Lut {
        dmin: f64,
        dmax: f64,
        bits: u8,
        values: Vec<u32>,
    },
    SignMagnitude,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Nlt {
    pub component: u16,
    pub precision: u8,
    pub signed: bool,
    pub kind: NltKind,
    pub complement: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vms {
    pub component: u16,
    pub min_level: u8,
    pub respect_blocks: bool,
    pub window: u8,
    pub bits_retained: u8,
    pub alpha: u8,
    pub beta: u8,
}

fn two_bit_string(r: &mut Reader, count: usize) -> Result<Vec<u8>> {
    let bytes = r.bytes(count.div_ceil(4))?;
    Ok((0..count)
        .map(|i| (bytes[i / 4] >> (6 - 2 * (i % 4))) & 3)
        .collect())
}

fn f128_to_f64(b: &[u8]) -> f64 {
    let sign = if b[0] & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = (((b[0] & 0x7F) as i32) << 8) | b[1] as i32;
    let mut mant = 0u64;
    for &x in &b[2..9] {
        mant = (mant << 8) | x as u64;
    }
    let frac = mant as f64 / 2f64.powi(56);
    if exp == 0 {
        return sign * frac * 2f64.powi(-16382);
    }
    sign * (1.0 + frac) * 2f64.powi(exp - 16383)
}

pub(crate) fn number(r: &mut Reader, kind: u8) -> Result<f64> {
    Ok(match kind {
        0 => r.u8()? as i8 as f64,
        1 => r.u16()? as i16 as f64,
        2 => f32::from_bits(r.u32()?) as f64,
        3 => f64::from_bits(r.u64()?),
        4 => f128_to_f64(r.bytes(16)?),
        _ => return Err(Error::invalid("number type", kind.to_string())),
    })
}

pub(crate) fn parse_dfs(r: &mut Reader) -> Result<Dfs> {
    let index = r.u16()?;
    let n = r.u8()? as usize;
    Ok(Dfs {
        index,
        splits: two_bit_string(r, n)?,
    })
}

pub(crate) fn parse_ads(r: &mut Reader) -> Result<Ads> {
    let index = r.u8()?;
    let n = r.u8()? as usize;
    let sublevels = two_bit_string(r, n)?;
    let n = if r.is_empty() { 0 } else { r.u8()? as usize };
    Ok(Ads {
        index,
        sublevels,
        structure: two_bit_string(r, n)?,
    })
}

pub(crate) fn parse_atk(r: &mut Reader) -> Result<Atk> {
    let s = r.u16()?;
    let index = (s & 0xFF) as u8;
    if index < 2 {
        return Err(Error::invalid("ATK", format!("index {index}")));
    }
    let kind = ((s >> 8) & 7) as u8;
    let whole_sample = s & 0x0800 != 0;
    let reversible = s & 0x1000 != 0;
    let odd_first = s & 0x2000 != 0;
    let symmetric_extension = s & 0x4000 != 0;
    let k = if reversible { 1.0 } else { number(r, kind)? };
    let n = r.u8()?;
    let mut steps = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let offset = if whole_sample {
            None
        } else {
            Some(r.u8()? as i8)
        };
        let (epsilon, beta) = if reversible {
            (r.u8()?, number(r, kind)?)
        } else {
            (0, 0.0)
        };
        let count = r.u8()?;
        let coeffs = (0..count)
            .map(|_| number(r, kind))
            .collect::<Result<Vec<_>>>()?;
        steps.push(LiftingStep {
            offset,
            epsilon,
            beta,
            coeffs,
        });
    }
    if !k.is_finite() || k == 0.0 {
        return Err(Error::invalid("ATK", "scaling factor"));
    }
    Ok(Atk {
        index,
        reversible,
        whole_sample,
        odd_first,
        symmetric_extension: symmetric_extension || whole_sample,
        k,
        steps,
    })
}

pub(crate) fn parse_cbd(r: &mut Reader) -> Result<Cbd> {
    let n = r.u16()?;
    let count = (n & 0x7FFF) as usize;
    let stored = if n & 0x8000 != 0 { 1 } else { count };
    let depths = (0..stored)
        .map(|_| r.u8().map(|b| (((b & 0x7F) + 1).min(38), b & 0x80 != 0)))
        .collect::<Result<Vec<_>>>()?;
    if count == 0 {
        return Err(Error::invalid("CBD", "no components"));
    }
    Ok(Cbd { depths, count })
}

pub(crate) fn parse_mct(r: &mut Reader) -> Result<MctSegment> {
    let z = r.u16()?;
    let imct = r.u16()?;
    if z == 0 {
        r.u16()?;
    }
    Ok(MctSegment {
        z,
        imct,
        data: r.rest().to_vec(),
    })
}

pub(crate) fn parse_mcc(r: &mut Reader) -> Result<MccSegment> {
    let z = r.u16()?;
    let index = r.u8()?;
    if z == 0 {
        r.u16()?;
    }
    Ok(MccSegment {
        z,
        index,
        data: r.rest().to_vec(),
    })
}

pub(crate) fn parse_mco(r: &mut Reader) -> Result<Vec<u8>> {
    let n = r.u8()?;
    Ok(r.bytes(n as usize)?.to_vec())
}

fn fixed_8_16(r: &mut Reader) -> Result<f64> {
    let b = r.bytes(3)?;
    Ok(b[0] as f64 + u16::from_be_bytes([b[1], b[2]]) as f64 / 65536.0)
}

pub(crate) fn parse_nlt(r: &mut Reader) -> Result<Nlt> {
    let component = r.u16()?;
    let bd = r.u8()?;
    let t = r.u8()?;
    let kind = match t {
        0 => NltKind::None,
        1 => NltKind::Gamma {
            e: fixed_8_16(r)?,
            s: fixed_8_16(r)?,
            t: fixed_8_16(r)?,
            a: fixed_8_16(r)?,
            b: fixed_8_16(r)?,
        },
        2 | 4 => {
            let points = r.u16()? as usize + 1;
            let dmin = r.u32()? as f64 / u32::MAX as f64;
            let dmax = r.u32()? as f64 / u32::MAX as f64;
            let bits = r.u8()?;
            if !(1..=32).contains(&bits) {
                return Err(Error::invalid("NLT", format!("{bits}-bit table values")));
            }
            let values = (0..points)
                .map(|_| match bits {
                    1..=8 => r.u8().map(u32::from),
                    9..=16 => r.u16().map(u32::from),
                    _ => r.u32(),
                })
                .collect::<Result<Vec<_>>>()?;
            NltKind::Lut {
                dmin,
                dmax,
                bits,
                values,
            }
        }
        3 => NltKind::SignMagnitude,
        t => return Err(Error::invalid("NLT", format!("type {t}"))),
    };
    Ok(Nlt {
        component,
        precision: ((bd & 0x7F) + 1).min(38),
        signed: bd & 0x80 != 0,
        kind,
        complement: t == 4,
    })
}

pub(crate) fn parse_dco(r: &mut Reader, components: usize) -> Result<Vec<f64>> {
    let kind = r.u8()?;
    (0..components)
        .map(|_| match kind {
            0 => r.u8().map(f64::from),
            1 => r.u16().map(|v| v as i16 as f64),
            2 => r.u32().map(|v| f32::from_bits(v) as f64),
            3 => r.u64().map(f64::from_bits),
            _ => Err(Error::invalid("DCO", format!("offset type {kind}"))),
        })
        .collect()
}

pub(crate) fn parse_vms(r: &mut Reader) -> Result<Vms> {
    let component = r.u16()?;
    let s = r.u8()?;
    Ok(Vms {
        component,
        min_level: s & 0x7F,
        respect_blocks: s & 0x80 != 0,
        window: r.u8()?,
        bits_retained: r.u8()?,
        alpha: r.u8()?,
        beta: r.u8()?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MctArray {
    Dependency,
    Decorrelation,
    Offset,
}

pub fn mct_array(segments: &[&MctSegment], index: u8, kind: MctArray) -> Result<Option<Vec<f64>>> {
    if index == 0 {
        return Ok(None);
    }
    let want = match kind {
        MctArray::Dependency => 0,
        MctArray::Decorrelation => 1,
        MctArray::Offset => 2,
    };
    let mut parts: Vec<&&MctSegment> = segments
        .iter()
        .filter(|s| (s.imct & 0xFF) as u8 == index && (s.imct >> 8) & 3 == want)
        .collect();
    if parts.is_empty() {
        return Err(Error::invalid(
            "MCC",
            format!("refers to missing MCT array {index}"),
        ));
    }
    parts.sort_by_key(|s| s.z);
    let ty = (parts[0].imct >> 10) & 3;
    let bytes: Vec<u8> = parts.iter().flat_map(|s| s.data.iter().copied()).collect();
    let mut r = Reader::new(&bytes, "MCT");
    let mut out = Vec::new();
    while !r.is_empty() {
        out.push(match ty {
            0 => r.u16()? as i16 as f64,
            1 => r.u32()? as i32 as f64,
            2 => f32::from_bits(r.u32()?) as f64,
            _ => f64::from_bits(r.u64()?),
        });
    }
    Ok(Some(out))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Collection {
    pub kind: u8,
    pub inputs: Vec<u16>,
    pub outputs: Vec<u16>,
    pub t: u32,
    pub offset: u32,
}

pub fn mcc_collections(segments: &[&MccSegment]) -> Result<Vec<Collection>> {
    let mut parts: Vec<&&MccSegment> = segments.iter().collect();
    parts.sort_by_key(|s| s.z);
    let bytes: Vec<u8> = parts.iter().flat_map(|s| s.data.iter().copied()).collect();
    let mut r = Reader::new(&bytes, "MCC");
    let count = r.u16()?;
    let mut out = Vec::new();
    let indices = |r: &mut Reader| -> Result<Vec<u16>> {
        let n = r.u16()?;
        let wide = n & 0x8000 != 0;
        (0..n & 0x7FFF)
            .map(|_| if wide { r.u16() } else { r.u8().map(u16::from) })
            .collect()
    };
    for _ in 0..count {
        let kind = r.u8()? & 3;
        let inputs = indices(&mut r)?;
        let outputs = indices(&mut r)?;
        let t = r.bytes(3)?;
        let t = (t[0] as u32) << 16 | (t[1] as u32) << 8 | t[2] as u32;
        let offset = if kind == 3 { r.u32()? } else { 0 };
        out.push(Collection {
            kind,
            inputs,
            outputs,
            t,
            offset,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_two_bit_strings() {
        let d = parse_dfs(&mut Reader::new(&[0, 1, 3, 0x6C], "t")).unwrap();
        assert_eq!(d.splits, vec![1, 2, 3]);
        let a = parse_ads(&mut Reader::new(&[1, 2, 0xE0, 8, 0x05, 0x56], "t")).unwrap();
        assert_eq!(a.sublevels, vec![3, 2]);
        assert_eq!(a.structure, vec![0, 0, 1, 1, 1, 1, 1, 2]);
    }

    #[test]
    fn reads_quad_floats() {
        let mut b = [0u8; 16];
        b[0] = 0x3F;
        b[1] = 0xFF;
        b[2] = 0x80;
        assert_eq!(f128_to_f64(&b), 1.5);
    }
}
