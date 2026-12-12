//! Conversion to sRGB through any ICC profile: LUT-based, CMYK, n-colour, any class or version.

use std::fmt;
use std::sync::Arc;

use moxcms::{
    ColorProfile, DataColorSpace, Layout, ToneReprCurve, TransformF32Executor, TransformOptions,
};
use rayon::prelude::*;

use crate::render::{Matrix, SRGB_D50, encode_srgb, icc_tag, inv3, matmul, mul};

/// The white of the profile connection space.
const D50: [f64; 3] = [0.9642, 1.0, 0.8249];
/// The black of the perceptual reference medium, to which version 4 profiles map the darkest device
/// colour.
const PERCEPTUAL_BLACK: [f64; 3] = [0.00336, 0.0034731, 0.00287];

/// A transform from a profile's device space to sRGB.
#[derive(Clone)]
pub(crate) struct Transform {
    exec: Arc<TransformF32Executor>,
    pub(crate) inputs: usize,
    /// For a version 4 LUT profile, the matrix and offset that take linear sRGB to where the
    /// perceptual black is zero.
    black: Option<(Matrix, [f64; 3])>,
}

impl fmt::Debug for Transform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Transform({} inputs)", self.inputs)
    }
}

/// Channels of a profile's device space.
fn inputs(space: DataColorSpace) -> Option<usize> {
    use DataColorSpace::*;
    Some(match space {
        Gray => 1,
        Color2 => 2,
        Xyz | Lab | Luv | YCbr | Yxy | Rgb | Hsv | Hls | Cmy | Color3 => 3,
        Cmyk | Color4 => 4,
        Color5 => 5,
        Color6 => 6,
        Color7 => 7,
        Color8 => 8,
        Color9 => 9,
        Color10 => 10,
        Color11 => 11,
        Color12 => 12,
        Color13 => 13,
        Color14 => 14,
        Color15 => 15,
    })
}

/// The transform's input layout for `n` channels.
fn layout(n: usize) -> Option<Layout> {
    [
        Layout::Gray,
        Layout::GrayAlpha,
        Layout::Rgb,
        Layout::Rgba,
        Layout::Inks5,
        Layout::Inks6,
        Layout::Inks7,
        Layout::Inks8,
        Layout::Inks9,
        Layout::Inks10,
        Layout::Inks11,
        Layout::Inks12,
        Layout::Inks13,
        Layout::Inks14,
        Layout::Inks15,
    ]
    .get(n.checked_sub(1)?)
    .copied()
}

impl Transform {
    /// Transform from `profile` to sRGB, or `None` when the profile is unusable.
    pub(crate) fn new(profile: &[u8]) -> Option<Transform> {
        let src = ColorProfile::new_from_slice(profile).ok()?;
        let n = inputs(src.color_space)?;
        let mut linear = ColorProfile::new_srgb();
        let unit = ToneReprCurve::Parametric(vec![1.0]);
        linear.red_trc = Some(unit.clone());
        linear.green_trc = Some(unit.clone());
        linear.blue_trc = Some(unit);
        linear.cicp = None;
        let exec = src
            .create_transform_f32(
                layout(n)?,
                &linear,
                Layout::Rgb,
                TransformOptions::default(),
            )
            .ok()?;
        let lut = icc_tag(profile, b"A2B0").is_some();
        let black = (lut && profile.get(8).is_some_and(|&v| v >= 4)).then(compensation);
        Some(Transform {
            exec,
            inputs: n,
            black,
        })
    }

    /// Three sRGB planes of `n` pixels whose device values, from 0 to 1, `at(channel, pixel)` gives.
    pub(crate) fn srgb(
        &self,
        n: usize,
        at: &(dyn Fn(usize, usize) -> f64 + Sync),
        q: &(dyn Fn(f64) -> i32 + Sync),
    ) -> Vec<Vec<i32>> {
        const CHUNK: usize = 4096;
        let k = self.inputs;
        let mut px = vec![[0i32; 3]; n];
        px.par_chunks_mut(CHUNK).enumerate().for_each(|(c, out)| {
            let base = c * CHUNK;
            let src: Vec<f32> = (base..base + out.len())
                .flat_map(|i| (0..k).map(move |ch| at(ch, i) as f32))
                .collect();
            let mut dst = vec![0f32; out.len() * 3];
            if self.exec.transform(&src, &mut dst).is_ok() {
                for (o, d) in out.iter_mut().zip(dst.as_chunks::<3>().0) {
                    let mut v = d.map(f64::from);
                    if let Some((m, c)) = &self.black {
                        let w = mul(m, v);
                        v = [0, 1, 2].map(|i| w[i] + c[i]);
                    }
                    *o = v.map(|x| q(encode_srgb(x)));
                }
            }
        });
        (0..3)
            .map(|ch| px.iter().map(|p| p[ch]).collect())
            .collect()
    }
}

/// Black point compensation as one step on linear sRGB: connection-space values are scaled about
/// the white so that the perceptual black lands on zero.
fn compensation() -> (Matrix, [f64; 3]) {
    let s = [0, 1, 2].map(|i| D50[i] / (D50[i] - PERCEPTUAL_BLACK[i]));
    let back = inv3(&SRGB_D50);
    let scaled = [0, 1, 2].map(|i| SRGB_D50[i].map(|v| v * s[i]));
    let shift = mul(&back, [0, 1, 2].map(|i| -s[i] * PERCEPTUAL_BLACK[i]));
    (matmul(&back, &scaled), shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_profiles_agree_with_the_builtin_path() {
        let srgb = ColorProfile::new_srgb().encode().unwrap();
        let t = Transform::new(&srgb).unwrap();
        assert_eq!(t.inputs, 3);
        let values = [0.0, 0.1, 0.5, 0.73, 1.0];
        let at = |ch: usize, i: usize| values[(i + ch) % values.len()];
        let q = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
        let planes = t.srgb(values.len(), &at, &q);
        for (ch, plane) in planes.iter().enumerate() {
            for (i, &v) in plane.iter().enumerate() {
                assert!((v - q(at(ch, i))).abs() <= 1, "{ch} {i}: {v}");
            }
        }
        let gray = ColorProfile::new_gray_with_gamma(2.2).encode().unwrap();
        assert_eq!(Transform::new(&gray).unwrap().inputs, 1);
        assert!(Transform::new(&srgb[..100]).is_none());
    }
}
