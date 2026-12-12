//! Row-at-a-time reading of raster input.

use super::Samples;
use crate::decode::{Component, Image};
use crate::error::{Error, Result};

/// Raster input pulled a few rows of one component at a time.
pub trait RowSource {
    /// Components with their sizes and depths; `data` is empty.
    fn layout(&self) -> &[Component];
    /// How sample values are stored.
    fn samples(&self) -> Samples;
    /// Replaces `out` with the next `rows` rows of component `c`, fewer at its end; returns the
    /// rows read.
    fn read(&mut self, c: usize, rows: u32, out: &mut Vec<i32>) -> Result<u32>;
    /// Bytes per sample when [`RowSource::read_interleaved`] hands over the rows of every
    /// component interleaved as stored, unsigned and big-endian; `None` when it cannot.
    fn interleaved(&self) -> Option<usize> {
        None
    }
    /// Replaces `out` with the next `rows` rows of every component interleaved, fewer at the
    /// end; returns the rows read. Only for sources whose [`RowSource::interleaved`] is set.
    fn read_interleaved(&mut self, rows: u32, out: &mut Vec<u8>) -> Result<u32> {
        let _ = (rows, out);
        Err(Error::invalid(
            "row source",
            "rows are not stored interleaved",
        ))
    }
    /// Every row of every component as [`RowSource::read_interleaved`] hands them on, where
    /// the source holds them in one piece.
    fn interleaved_whole(&self) -> Option<&[u8]> {
        None
    }
    /// Starts the next read of every component at row 0 again; [`Error::Rewind`] when the
    /// source cannot.
    fn rewind(&mut self) -> Result<()> {
        Err(Error::Rewind)
    }
}

/// A [`RowSource`] of components read each from a source of its own, as a picture saved one
/// file a component is.
pub struct Planar {
    parts: Vec<Box<dyn RowSource + Send>>,
    layout: Vec<Component>,
    /// Each part's rows of the last interleaved read.
    held: Vec<Vec<u8>>,
}

impl std::fmt::Debug for Planar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Planar")
            .field("layout", &self.layout)
            .finish()
    }
}

impl Planar {
    /// The components of `parts` in order; each part must hold one component of integers.
    pub fn new(parts: Vec<Box<dyn RowSource + Send>>) -> Result<Planar> {
        if parts
            .iter()
            .any(|p| p.layout().len() != 1 || p.samples() != Samples::Int)
        {
            return Err(Error::invalid(
                "row source",
                "each part must be one component of integers",
            ));
        }
        let layout = parts.iter().map(|p| p.layout()[0].clone()).collect();
        let held = parts.iter().map(|_| Vec::new()).collect();
        Ok(Planar {
            parts,
            layout,
            held,
        })
    }
}

impl RowSource for Planar {
    fn layout(&self) -> &[Component] {
        &self.layout
    }

    fn samples(&self) -> Samples {
        Samples::Int
    }

    fn read(&mut self, c: usize, rows: u32, out: &mut Vec<i32>) -> Result<u32> {
        self.parts[c].read(0, rows, out)
    }

    /// Where every part hands over its rows as stored, with samples of one size and
    /// components of one size.
    fn interleaved(&self) -> Option<usize> {
        let b = self.parts.first()?.interleaved()?;
        let c0 = &self.layout[0];
        let alike = self.parts.iter().all(|p| p.interleaved() == Some(b))
            && self
                .layout
                .iter()
                .all(|c| (c.width, c.height) == (c0.width, c0.height));
        alike.then_some(b)
    }

    fn interleaved_whole(&self) -> Option<&[u8]> {
        match &self.parts[..] {
            [one] => one.interleaved_whole(),
            _ => None,
        }
    }

    fn read_interleaved(&mut self, rows: u32, out: &mut Vec<u8>) -> Result<u32> {
        if let [one] = &mut self.parts[..] {
            return one.read_interleaved(rows, out);
        }
        let b = self.interleaved().expect("parts stored alike");
        let mut n = u32::MAX;
        for (p, held) in self.parts.iter_mut().zip(&mut self.held) {
            n = n.min(p.read_interleaved(rows, held)?);
        }
        let k = self.parts.len();
        let len = self.held.iter().map(Vec::len).min().unwrap_or(0) / b * b;
        out.clear();
        if len == 0 {
            return Ok(0);
        }
        out.resize(len * k, 0);
        if let ([r, g, bl], 1) = (&self.held[..], b) {
            let (r, g, bl) = (&r[..len], &g[..len], &bl[..len]);
            for (i, o) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *o = [r[i], g[i], bl[i]];
            }
            return Ok(n);
        }
        for (j, held) in self.held.iter().enumerate() {
            match b {
                1 => {
                    for (o, &v) in out[j..].iter_mut().step_by(k).zip(&held[..len]) {
                        *o = v;
                    }
                }
                _ => {
                    for (i, s) in held[..len].chunks_exact(b).enumerate() {
                        out[(i * k + j) * b..][..b].copy_from_slice(s);
                    }
                }
            }
        }
        Ok(n)
    }

    fn rewind(&mut self) -> Result<()> {
        self.parts.iter_mut().try_for_each(|p| p.rewind())
    }
}

/// A [`RowSource`] over an image already in memory.
#[derive(Debug)]
pub struct Loaded {
    image: Image,
    layout: Vec<Component>,
    samples: Samples,
    next: Vec<u32>,
}

impl Loaded {
    /// Reads `image` whose values are stored as `samples`.
    pub fn new(image: Image, samples: Samples) -> Loaded {
        let layout = image
            .components
            .iter()
            .map(|c| Component {
                width: c.width,
                height: c.height,
                precision: c.precision,
                signed: c.signed,
                data: Vec::new(),
            })
            .collect();
        Loaded {
            next: vec![0; image.components.len()],
            image,
            layout,
            samples,
        }
    }
}

impl RowSource for Loaded {
    fn layout(&self) -> &[Component] {
        &self.layout
    }

    fn samples(&self) -> Samples {
        self.samples
    }

    fn read(&mut self, c: usize, rows: u32, out: &mut Vec<i32>) -> Result<u32> {
        let comp = &self.image.components[c];
        let y = self.next[c];
        let n = rows.min(comp.height - y);
        let w = comp.width as usize;
        out.clear();
        out.extend_from_slice(&comp.data[y as usize * w..(y + n) as usize * w]);
        self.next[c] = y + n;
        Ok(n)
    }

    fn rewind(&mut self) -> Result<()> {
        self.next.fill(0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{Raster, Samples as Kind, Source, pgx, pnm, tiff};

    fn drain(s: &mut dyn RowSource, rows: u32) -> Vec<Vec<i32>> {
        (0..s.layout().len())
            .map(|c| {
                let (mut all, mut part) = (Vec::new(), Vec::new());
                while s.read(c, rows, &mut part).unwrap() > 0 {
                    all.extend_from_slice(&part);
                }
                all
            })
            .collect()
    }

    #[test]
    fn tiff_rows_match_whole_reads() {
        let comps = (0..3)
            .map(|c| Component {
                width: 37,
                height: 300,
                precision: 16,
                signed: false,
                data: (0..37 * 300).map(|i| (i * 131 + c * 7) % 65536).collect(),
            })
            .collect();
        let raster = Raster::new(Image { components: comps }, 3, false, Kind::Int);
        for compress in [false, true] {
            let file = tiff::write(&raster, compress, false, false).unwrap();
            let want: Vec<Vec<i32>> = tiff::read(&file)
                .unwrap()
                .image
                .components
                .into_iter()
                .map(|c| c.data)
                .collect();
            let mut rows = tiff::Rows::new(Source::from(file)).unwrap().unwrap();
            assert_eq!(drain(&mut rows, 7), want);
            rows.rewind().unwrap();
            assert_eq!(drain(&mut rows, 64), want);
        }
    }

    #[test]
    fn file_rows_match_whole_reads() {
        let rgb: Vec<u8> = (0..5 * 3 * 3).map(|i| (i * 7) as u8).collect();
        let ppm = [b"P6\n5 3\n255\n".to_vec(), rgb].concat();
        let want: Vec<Vec<i32>> = pnm::read(&ppm)
            .unwrap()
            .components
            .into_iter()
            .map(|c| c.data)
            .collect();
        let mut rows = pnm::Rows::new(Source::from(ppm)).unwrap();
        assert_eq!(drain(&mut rows, 2), want);
        rows.rewind().unwrap();
        assert_eq!(drain(&mut rows, 3), want);
        let grey: Vec<u8> = (0..4 * 3 * 2).map(|i| (i * 11) as u8).collect();
        let pgx = [b"PG ML -12 4 3\n".to_vec(), grey].concat();
        let want = pgx::read(&pgx).unwrap().data;
        assert_eq!(
            drain(&mut pgx::Rows::new(Source::from(pgx)).unwrap(), 2),
            [want]
        );
    }

    #[test]
    fn planar_reads_each_component_from_its_own_source() {
        let one = |v: i32| Component {
            width: 2,
            height: 2,
            precision: 8,
            signed: false,
            data: vec![v; 4],
        };
        let part = |v| {
            Box::new(Loaded::new(
                Image {
                    components: vec![one(v)],
                },
                Samples::Int,
            )) as Box<dyn RowSource + Send>
        };
        let mut s = Planar::new(vec![part(1), part(2), part(3)]).unwrap();
        assert_eq!(s.layout().len(), 3);
        let mut out = Vec::new();
        for c in [2, 0, 1] {
            assert_eq!(s.read(c, 1, &mut out).unwrap(), 1);
            assert_eq!(out, [c as i32 + 1; 2]);
        }
        let two = Loaded::new(
            Image {
                components: vec![one(0), one(0)],
            },
            Samples::Int,
        );
        assert!(Planar::new(vec![Box::new(two)]).is_err());
    }

    #[test]
    fn planar_pgx_interleaves_its_parts_as_stored() {
        use crate::io::{Source, pgx};
        for (precision, little) in [(8, false), (12, false), (8, true), (12, true)] {
            let (w, h) = (5u32, 4u32);
            let comps: Vec<Component> = (0..3)
                .map(|k| Component {
                    width: w,
                    height: h,
                    precision,
                    signed: false,
                    data: (0..w * h)
                        .map(|i| ((i * 37 + k * 11) % (1 << precision)) as i32)
                        .collect(),
                })
                .collect();
            let file = |c: &Component| {
                let mut f = pgx::write(c);
                if little {
                    let at = f.iter().position(|&b| b == b'\n').unwrap() + 1;
                    f[3..5].copy_from_slice(b"LM");
                    let body = &mut f[at..];
                    if precision > 8 {
                        body.as_chunks_mut::<2>()
                            .0
                            .iter_mut()
                            .for_each(|p| p.swap(0, 1));
                    }
                }
                Box::new(pgx::Rows::new(Source::from(f)).unwrap()) as Box<dyn RowSource + Send>
            };
            let mut s = Planar::new(comps.iter().map(file).collect()).unwrap();
            let b = if precision > 8 { 2 } else { 1 };
            // Little-endian samples of two bytes are not handed over as stored.
            if little && b == 2 {
                assert_eq!(s.interleaved(), None);
                continue;
            }
            assert_eq!(s.interleaved(), Some(b));
            let mut out = Vec::new();
            let mut got = Vec::new();
            while s.read_interleaved(3, &mut out).unwrap() > 0 {
                got.extend_from_slice(&out);
            }
            let want: Vec<u8> = (0..(w * h) as usize)
                .flat_map(|i| {
                    comps
                        .iter()
                        .flat_map(move |c| c.data[i].to_be_bytes()[4 - b..].to_vec())
                })
                .collect();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn loaded_hands_out_rows_in_order() {
        let c = Component {
            width: 2,
            height: 3,
            precision: 8,
            signed: false,
            data: vec![1, 2, 3, 4, 5, 6],
        };
        let mut s = Loaded::new(
            Image {
                components: vec![c],
            },
            Samples::Int,
        );
        assert_eq!(s.layout()[0].height, 3);
        let mut out = Vec::new();
        assert_eq!(s.read(0, 2, &mut out).unwrap(), 2);
        assert_eq!(out, [1, 2, 3, 4]);
        assert_eq!(s.read(0, 2, &mut out).unwrap(), 1);
        assert_eq!(out, [5, 6]);
        assert_eq!(s.read(0, 2, &mut out).unwrap(), 0);
        s.rewind().unwrap();
        assert_eq!(s.read(0, 2, &mut out).unwrap(), 2);
        assert_eq!(out, [1, 2, 3, 4]);
    }
}
