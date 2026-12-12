//! Part 2 marker segments: DFS, ADS, ATK, CBD, MCT, MCC, MCO, NLT, VMS.

use crate::error::{Error, Result};
use crate::reader::Reader;

/// Part 2 marker segments of one header.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Part2 {
    /// Downsampling factor styles (DFS).
    pub dfs: Vec<Dfs>,
    /// Arbitrary decomposition styles (ADS).
    pub ads: Vec<Ads>,
    /// Arbitrary transformation kernels (ATK).
    pub atk: Vec<Atk>,
    /// Component bit depths (CBD).
    pub cbd: Option<Cbd>,
    /// Multiple component transform arrays (MCT).
    pub mct: Vec<MctSegment>,
    /// Multiple component collections (MCC).
    pub mcc: Vec<MccSegment>,
    /// Order of MCC stages (MCO).
    pub mco: Option<Vec<u8>>,
    /// Non-linearity point transforms (NLT).
    pub nlt: Vec<Nlt>,
    /// Per-component DC offsets (DCO).
    pub dco: Option<Vec<f64>>,
    /// Visual masking (VMS).
    pub vms: Vec<Vms>,
}

impl Part2 {
    /// No Part 2 segment is present.
    pub fn is_empty(&self) -> bool {
        *self == Part2::default()
    }
}

/// Downsampling factor style (DFS).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dfs {
    /// Index referenced from COD/COC.
    pub index: u16,
    /// Split per level: 1 both directions, 2 horizontal only, 3 vertical only.
    pub splits: Vec<u8>,
}

/// Arbitrary decomposition style (ADS).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ads {
    /// Index referenced from COD/COC.
    pub index: u8,
    /// Number of sub-levels per level (DOads).
    pub sublevels: Vec<u8>,
    /// Sub-level split codes (DSads).
    pub structure: Vec<u8>,
}

/// One lifting step of an ATK kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct LiftingStep {
    /// Step offset; `None` for whole-sample symmetric kernels.
    pub offset: Option<i8>,
    /// Rounding shift for reversible kernels.
    pub epsilon: u8,
    /// Rounding offset for reversible kernels.
    pub beta: f64,
    /// Lifting coefficients.
    pub coeffs: Vec<f64>,
}

/// Arbitrary transformation kernel (ATK).
#[derive(Debug, Clone, PartialEq)]
pub struct Atk {
    /// Kernel index, 2 or above.
    pub index: u8,
    /// Integer-to-integer kernel.
    pub reversible: bool,
    /// Whole-sample symmetric kernel.
    pub whole_sample: bool,
    /// Lifting starts from odd samples.
    pub odd_first: bool,
    /// Symmetric boundary extension instead of constant extension.
    pub symmetric_extension: bool,
    /// Scaling factor; 1 for reversible kernels.
    pub k: f64,
    /// Lifting steps in application order.
    pub steps: Vec<LiftingStep>,
}

/// Component bit depths after the multiple component transform (CBD).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cbd {
    /// Precision and signedness per output component; one entry when all are equal.
    pub depths: Vec<(u8, bool)>,
    /// Number of output components.
    pub count: usize,
}

impl Cbd {
    /// Precision and signedness of output component `i`.
    pub fn depth(&self, i: usize) -> (u8, bool) {
        self.depths
            .get(i)
            .or(self.depths.last())
            .copied()
            .unwrap_or((8, false))
    }
}

/// One MCT marker segment, possibly a fragment of an array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MctSegment {
    /// Segment number (Zmct).
    pub z: u16,
    /// Array index, type and element type (Imct).
    pub imct: u16,
    /// Array element bytes.
    pub data: Vec<u8>,
}

/// One MCC marker segment, possibly a fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MccSegment {
    /// Segment number (Zmcc).
    pub z: u16,
    /// Stage index (Imcc).
    pub index: u8,
    /// Collection bytes.
    pub data: Vec<u8>,
}

/// Non-linearity type (Tnlt).
#[derive(Debug, Clone, PartialEq)]
pub enum NltKind {
    /// No transform.
    None,
    /// Gamma-style transform.
    Gamma {
        /// Exponent.
        e: f64,
        /// Slope of the linear segment.
        s: f64,
        /// Threshold between the linear and power segments.
        t: f64,
        /// Power segment scale.
        a: f64,
        /// Power segment offset.
        b: f64,
    },
    /// Lookup table transform.
    Lut {
        /// Input domain minimum, normalized to 0..1.
        dmin: f64,
        /// Input domain maximum, normalized to 0..1.
        dmax: f64,
        /// Bits per table value.
        bits: u8,
        /// Table values.
        values: Vec<u32>,
    },
    /// Two's complement to sign-magnitude conversion.
    SignMagnitude,
}

/// Non-linearity point transform (NLT).
#[derive(Debug, Clone, PartialEq)]
pub struct Nlt {
    /// Component index; 65535 for all.
    pub component: u16,
    /// Output precision.
    pub precision: u8,
    /// Output is signed.
    pub signed: bool,
    /// Transform type and parameters.
    pub kind: NltKind,
    /// Tnlt 4, outside T.801, which OpenEXR's LJ2K writes: a lookup table whose output is
    /// then taken from binary complement to sign-magnitude, as [`NltKind::SignMagnitude`]
    /// does. Its input and output are scaled by powers of two, not by the full ranges a
    /// table of Tnlt 2 is.
    pub complement: bool,
}

/// Visual masking (VMS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vms {
    /// Component index.
    pub component: u16,
    /// Lowest resolution level masking applies to.
    pub min_level: u8,
    /// Neighbourhoods do not cross code-block boundaries.
    pub respect_blocks: bool,
    /// Neighbourhood window size.
    pub window: u8,
    /// Bits retained for the masking estimate.
    pub bits_retained: u8,
    /// Masking exponent alpha.
    pub alpha: u8,
    /// Masking exponent beta.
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

/// Array type within MCT segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MctArray {
    /// Dependency transform coefficients.
    Dependency,
    /// Decorrelation matrix.
    Decorrelation,
    /// Component offsets.
    Offset,
}

/// Joins the MCT fragments of array `index` of type `kind`; `None` for index 0.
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

/// One component collection of an MCC stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Collection {
    /// Transform type: 0 dependency, 1 decorrelation, 3 wavelet.
    pub kind: u8,
    /// Input components.
    pub inputs: Vec<u16>,
    /// Output components.
    pub outputs: Vec<u16>,
    /// Transform array indices (Tmcc).
    pub t: u32,
    /// Wavelet offset (Omcc); 0 for other types.
    pub offset: u32,
}

/// Joins MCC fragments in segment order and reads the collections.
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
