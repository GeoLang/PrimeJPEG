//! Pictures brought to any size: what each new sample covers is averaged where a line
//! shrinks, and a cubic is laid through its four neighbours where it grows.

use rayon::prelude::*;

use super::{Raster, Samples, f32_to_half, half_to_f32};
use crate::decode::{Component, Image, MAX_SAMPLES};
use crate::error::{Error, Result};

/// For each sample of a new line, the samples of the old line it is made of and their weights,
/// `per` of each.
struct Taps {
    per: usize,
    index: Vec<u32>,
    weight: Vec<f32>,
}

/// The taps that make a line of `to` samples from one of `from`.
fn taps(from: u32, to: u32) -> Taps {
    let step = from as f64 / to as f64;
    let last = from as i64 - 1;
    let (mut index, mut weight) = (Vec::new(), Vec::new());
    if step > 1.0 {
        // Shrinking: the share of each old sample that lies under the new one.
        let per = step.ceil() as usize + 1;
        for o in 0..to {
            let (a, b) = (o as f64 * step, (o + 1) as f64 * step);
            let first = a.floor() as i64;
            for k in 0..per as i64 {
                let s = first + k;
                let under = (b.min(s as f64 + 1.0) - a.max(s as f64)).max(0.0);
                index.push(s.min(last) as u32);
                weight.push((under / step) as f32);
            }
        }
        return Taps { per, index, weight };
    }
    // Growing or staying: Catmull-Rom through the two samples before and the two after.
    for o in 0..to {
        let centre = (o as f64 + 0.5) * step - 0.5;
        let first = centre.floor();
        let t = centre - first;
        let w = [
            ((-0.5 * t + 1.0) * t - 0.5) * t,
            (1.5 * t - 2.5) * t * t + 1.0,
            ((-1.5 * t + 2.0) * t + 0.5) * t,
            (0.5 * t - 0.5) * t * t,
        ];
        for (k, w) in w.into_iter().enumerate() {
            index.push((first as i64 - 1 + k as i64).clamp(0, last) as u32);
            weight.push(w as f32);
        }
    }
    Taps {
        per: 4,
        index,
        weight,
    }
}

/// A plane of `w` samples a row resampled to `width` by `height`.
fn plane(src: &[f32], w: usize, width: u32, height: u32) -> Vec<f32> {
    let h = src.len() / w.max(1);
    let (across, down) = (taps(w as u32, width), taps(h as u32, height));
    let wide = width as usize;
    let mut rows = vec![0f32; wide * h];
    rows.par_chunks_mut(wide.max(1))
        .zip(src.par_chunks(w.max(1)))
        .for_each(|(to, from)| {
            for (x, v) in to.iter_mut().enumerate() {
                let at = x * across.per..(x + 1) * across.per;
                let taps = across.index[at.clone()].iter().zip(&across.weight[at]);
                *v = taps.map(|(&i, &k)| from[i as usize] * k).sum();
            }
        });
    let mut out = vec![0f32; wide * height as usize];
    out.par_chunks_mut(wide.max(1))
        .enumerate()
        .for_each(|(y, to)| {
            let at = y * down.per..(y + 1) * down.per;
            for (&i, &k) in down.index[at.clone()].iter().zip(&down.weight[at]) {
                let from = &rows[i as usize * wide..][..wide];
                for (v, s) in to.iter_mut().zip(from) {
                    *v += s * k;
                }
            }
        });
    out
}

/// Resamples every channel of `r` to `width` by `height`. Integer samples are rounded and kept
/// within their range; float samples stay floats.
// ponytail: sums are in f32, exact for samples of up to 24 bits; f64 if deeper integers matter.
pub fn resize(r: &Raster, width: u32, height: u32) -> Result<Raster> {
    if width == 0 || height == 0 || width as u64 * height as u64 > MAX_SAMPLES {
        return Err(Error::invalid("size", format!("{width}x{height}")));
    }
    let components = r
        .image
        .components
        .iter()
        .map(|c| {
            if c.width == 0 || c.height == 0 {
                return Err(Error::invalid("size", "an empty channel"));
            }
            let floats: Vec<f32> = match r.samples {
                Samples::Int => c.data.iter().map(|&v| v as f32).collect(),
                Samples::Half => c.data.iter().map(|&v| half_to_f32(v as u16)).collect(),
                Samples::Float => c.data.iter().map(|&v| f32::from_bits(v as u32)).collect(),
            };
            let made = plane(&floats, c.width as usize, width, height);
            let (low, high) = match (c.signed, c.precision.min(31)) {
                (true, p) => (-(1i64 << (p - 1)), (1i64 << (p - 1)) - 1),
                (false, p) => (0, (1i64 << p) - 1),
            };
            let data = match r.samples {
                Samples::Int => made
                    .iter()
                    .map(|&v| (v.round() as i64).clamp(low, high) as i32)
                    .collect(),
                Samples::Half => made.iter().map(|&v| f32_to_half(v) as i32).collect(),
                Samples::Float => made.iter().map(|&v| v.to_bits() as i32).collect(),
            };
            Ok(Component {
                width,
                height,
                precision: c.precision,
                signed: c.signed,
                data,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Raster {
        image: Image { components },
        subsampling: Vec::new(),
        ..r.clone()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raster(w: u32, h: u32, f: impl Fn(u32, u32) -> i32) -> Raster {
        let data = (0..w * h).map(|i| f(i % w, i / w)).collect();
        let c = Component {
            width: w,
            height: h,
            precision: 8,
            signed: false,
            data,
        };
        Raster::new(
            Image {
                components: vec![c],
            },
            1,
            false,
            Samples::Int,
        )
    }

    #[test]
    fn sizes_and_values_are_kept() {
        let flat = raster(37, 23, |_, _| 200);
        for (w, h) in [(37, 23), (5, 3), (100, 80), (36, 24), (1, 1)] {
            let out = resize(&flat, w, h).unwrap();
            let c = &out.image.components[0];
            assert_eq!((c.width, c.height, c.data.len()), (w, h, (w * h) as usize));
            assert!(c.data.iter().all(|&v| v == 200), "{w}x{h}");
        }
        // Halving is the mean of each two by two; the same size is the same picture.
        let ramp = raster(8, 4, |x, y| (8 * x + 16 * y) as i32);
        assert_eq!(resize(&ramp, 8, 4).unwrap().image, ramp.image);
        let half = resize(&ramp, 4, 2).unwrap();
        assert_eq!(
            half.image.components[0].data,
            [12, 28, 44, 60, 44, 60, 76, 92]
        );
        // Growing overshoots an edge and is held to the samples' range.
        let edge = raster(4, 1, |x, _| if x < 2 { 0 } else { 255 });
        let grown = resize(&edge, 16, 1).unwrap();
        assert!(
            grown.image.components[0]
                .data
                .iter()
                .all(|v| (0..=255).contains(v))
        );
        assert!(resize(&edge, 0, 4).is_err());
    }
}
