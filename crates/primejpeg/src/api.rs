//! Flat decode and encode calls shared by the C, Node, Python and WebAssembly bindings.

use crate::codestream::{BlockStyle, Codestream, Progression, Siz};
use crate::decode::geom::{Rect, ceil_shift, image_rect, tile_owned, tiles_over};
use crate::decode::{Component, Image, image, t2};
use crate::encode::{self, Layer, Options};
use crate::error::{Error, Result};
use crate::jp2::Colour;
use crate::profile::{self, Profile};
use crate::{Document, Rendered};

/// Rectangle in full-resolution image coordinates, relative to the image origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

/// What to decode: resolution levels to discard, quality layers to keep, area.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct View {
    /// Highest resolutions discarded.
    pub reduce: u32,
    /// Quality layers kept; `None` keeps all.
    pub layers: Option<u16>,
    /// Area to decode; `None` is the whole image.
    pub region: Option<Region>,
}

/// Sample layout of `Document::pixels`; `colour` renders RGBA through the file's colour spec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    /// Components in output order; `None` is all of them.
    pub components: Option<Vec<usize>>,
    /// Bits per output sample, 8 or 16.
    pub bits: u8,
    /// Interleave channels per pixel instead of writing planes.
    pub interleaved: bool,
    /// Render RGBA instead of raw components.
    pub colour: bool,
}

/// Packed samples, native-endian when `bits` is 16.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pixels {
    /// Width of the first channel.
    pub width: u32,
    /// Height of the first channel.
    pub height: u32,
    /// Channel count.
    pub channels: u32,
    /// Bits per sample, 8 or 16.
    pub bits: u8,
    /// Packed samples.
    pub data: Vec<u8>,
}

/// Size and sample format of one component.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentInfo {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// Bits per sample.
    pub precision: u8,
    /// Samples are signed.
    pub signed: bool,
    /// Horizontal sub-sampling.
    pub dx: u8,
    /// Vertical sub-sampling.
    pub dy: u8,
}

/// Summary of a document's main header and file boxes.
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    /// File brand, or `j2k` for a raw codestream.
    pub format: String,
    /// Image width.
    pub width: u32,
    /// Image height.
    pub height: u32,
    /// Image origin on the reference grid.
    pub x0: u32,
    /// Image origin on the reference grid.
    pub y0: u32,
    /// Components.
    pub components: Vec<ComponentInfo>,
    /// Nominal tile width.
    pub tile_width: u32,
    /// Nominal tile height.
    pub tile_height: u32,
    /// Tile columns.
    pub tiles_across: u32,
    /// Tile rows.
    pub tiles_down: u32,
    /// Tile-parts in the codestream.
    pub tile_parts: usize,
    /// Decomposition levels in COD.
    pub levels: u8,
    /// Quality layers.
    pub layers: u16,
    /// Progression order in COD.
    pub progression: Progression,
    /// Reversible 5/3 wavelet.
    pub reversible: bool,
    /// HT code-blocks.
    pub ht: bool,
    /// Capabilities (`Rsiz`).
    pub rsiz: u16,
    /// Codestreams in the file.
    pub codestreams: usize,
    /// Colour specification, empty for a raw codestream.
    pub colour: String,
}

/// Encoder settings exposed to the bindings; `rates` are bits per pixel, one per layer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EncodeSettings {
    /// Reversible coding with a final lossless layer.
    pub lossless: bool,
    /// Layer rates in bits per pixel.
    pub rates: Vec<f64>,
    /// Irreversible quality from 0 to 100.
    pub quality: Option<f64>,
    /// Quality layers, at most 65535.
    pub layers: u32,
    /// Decomposition levels.
    pub levels: Option<u8>,
    /// Tile size.
    pub tiles: Option<(u32, u32)>,
    /// Progression order.
    pub order: Option<Progression>,
    /// HT code-blocks.
    pub ht: bool,
    /// Profile name, as for `primejpeg encode --profile`.
    pub profile: Option<String>,
    /// Wrap the codestream in a JP2 file.
    pub jp2: bool,
    /// Worker threads.
    pub threads: Option<usize>,
    /// COM marker text.
    pub comment: Option<String>,
}

/// Four-letter name of a progression order.
pub fn order_name(p: Progression) -> &'static str {
    match p {
        Progression::Lrcp => "LRCP",
        Progression::Rlcp => "RLCP",
        Progression::Rpcl => "RPCL",
        Progression::Pcrl => "PCRL",
        Progression::Cprl => "CPRL",
    }
}

/// Progression order from its four-letter name, in any case.
pub fn parse_order(v: &str) -> Result<Progression> {
    Ok(match v.to_ascii_uppercase().as_str() {
        "LRCP" => Progression::Lrcp,
        "RLCP" => Progression::Rlcp,
        "RPCL" => Progression::Rpcl,
        "PCRL" => Progression::Pcrl,
        "CPRL" => Progression::Cprl,
        _ => return Err(Error::invalid("progression order", v)),
    })
}

fn colour_name(c: &Colour) -> String {
    match c {
        Colour::Enumerated { space: 16, .. } => "sRGB".into(),
        Colour::Enumerated { space: 17, .. } => "greyscale".into(),
        Colour::Enumerated { space: 18, .. } => "sYCC".into(),
        Colour::Enumerated { space: 12, .. } => "CMYK".into(),
        Colour::Enumerated { space, .. } => format!("enumerated {space}"),
        Colour::Icc { profile, .. } => format!("ICC profile, {} bytes", profile.len()),
        Colour::Other { method, .. } => format!("method {method}"),
    }
}

fn min_sampling(siz: &Siz) -> (u32, u32) {
    let dx = siz.components.iter().map(|c| c.dx).min().unwrap_or(1);
    let dy = siz.components.iter().map(|c| c.dy).min().unwrap_or(1);
    (dx as u32, dy as u32)
}

fn keep_layers(cs: &mut Codestream, data: &[u8], layers: u16) -> Vec<u8> {
    let mut out = data.to_vec();
    let mut tiles: Vec<u16> = cs.tile_parts.iter().map(|p| p.tile).collect();
    tiles.sort_unstable();
    tiles.dedup();
    for t in tiles {
        let Ok(spans) = t2::packet_spans(cs, data, t as u32) else {
            continue;
        };
        let body: Vec<u8> = cs
            .parts(t as u32)
            .flat_map(|p| &data[p.data.clone()])
            .copied()
            .collect();
        let start = out.len();
        let mut prev = 0;
        for sp in &spans {
            let end = sp.end.min(body.len());
            if sp.layer < layers {
                out.extend_from_slice(&body[prev..end]);
            } else {
                out.push(0);
            }
            prev = end;
        }
        for (k, i) in cs.part_indices(t as u32).into_iter().enumerate() {
            cs.tile_parts[i].data = if k == 0 { start..out.len() } else { 0..0 };
        }
    }
    out
}

impl Document {
    /// Header summary.
    pub fn info(&self) -> Info {
        let cs = &self.codestream;
        let s = &cs.siz;
        let cod = cs.main.cod.as_ref();
        let colour = self
            .jp2
            .as_ref()
            .and_then(|j| {
                j.layers
                    .first()
                    .and_then(|l| l.colours.first())
                    .or(j.colours.first())
            })
            .map_or_else(String::new, colour_name);
        Info {
            format: self.jp2.as_ref().map_or_else(
                || "j2k".into(),
                |j| String::from_utf8_lossy(&j.brand).trim().into(),
            ),
            width: s.width - s.x0,
            height: s.height - s.y0,
            x0: s.x0,
            y0: s.y0,
            components: s
                .components
                .iter()
                .enumerate()
                .map(|(i, c)| ComponentInfo {
                    width: s.component_width(i),
                    height: s.component_height(i),
                    precision: c.precision,
                    signed: c.signed,
                    dx: c.dx,
                    dy: c.dy,
                })
                .collect(),
            tile_width: s.tile_width,
            tile_height: s.tile_height,
            tiles_across: s.tiles_across(),
            tiles_down: s.tiles_down(),
            tile_parts: cs.tile_parts.len(),
            levels: cod.map_or(0, |c| c.coding.levels),
            layers: cod.map_or(1, |c| c.layers),
            progression: cod.map_or(Progression::Lrcp, |c| c.progression),
            reversible: cod.is_some_and(|c| c.coding.transform == 1),
            ht: cod.is_some_and(|c| c.coding.block_style.ht()),
            rsiz: s.rsiz,
            codestreams: self.jp2.as_ref().map_or(1, |j| j.codestreams.len()),
            colour,
        }
    }

    fn window(&self, r: Option<Region>) -> Result<Rect> {
        let s = &self.codestream.siz;
        let Some(r) = r else {
            return Ok(image_rect(s));
        };
        let x0 = s.x0.saturating_add(r.x).min(s.width);
        let y0 = s.y0.saturating_add(r.y).min(s.height);
        let w = Rect {
            x0,
            y0,
            x1: x0.saturating_add(r.width).min(s.width),
            y1: y0.saturating_add(r.height).min(s.height),
        };
        if w.x1 <= w.x0 || w.y1 <= w.y0 {
            return Err(Error::invalid("region", "outside the image"));
        }
        Ok(w)
    }

    /// The document as `view` sees it: itself, unless the view keeps fewer quality layers
    /// than there are and the codestream is put together anew without the rest.
    fn narrow(&self, file: &[u8], view: &View) -> std::borrow::Cow<'_, Document> {
        let cs = &self.codestream;
        let total = cs.main.cod.as_ref().map_or(1, |c| c.layers);
        let packed = !cs.ppm.is_empty() || cs.tile_parts.iter().any(|p| !p.ppt.is_empty());
        let Some(layers) = view.layers.filter(|&l| l < total && !packed) else {
            return std::borrow::Cow::Borrowed(self);
        };
        let mut cs = cs.clone();
        let assembled = keep_layers(&mut cs, self.codestream_bytes(file), layers.max(1));
        std::borrow::Cow::Owned(Document {
            jp2: self.jp2.clone(),
            codestream: cs,
            codestream_offset: 0,
            assembled: Some(assembled),
        })
    }

    /// Size of a decoded component, or of the rendered image when `component` is `None`.
    pub fn view_size(&self, view: &View, component: Option<usize>) -> Result<(u32, u32)> {
        let s = &self.codestream.siz;
        let (dx, dy) = match component {
            Some(i) => s
                .components
                .get(i)
                .map(|c| (c.dx as u32, c.dy as u32))
                .ok_or_else(|| Error::invalid("component", format!("no component {i}")))?,
            None => min_sampling(s),
        };
        let w = self.window(view.region)?;
        let at = |v: u32, d: u32| ceil_shift(v.div_ceil(d), view.reduce.min(31));
        Ok((at(w.x1, dx) - at(w.x0, dx), at(w.y1, dy) - at(w.y0, dy)))
    }

    /// Finds the tile-parts `view` needs, after [`Document::parse_main_header`].
    pub fn walk_view(&mut self, file: &[u8], view: &View) -> Result<()> {
        let data = match &self.assembled {
            Some(v) => v.as_slice(),
            None => &file[self.codestream_offset..],
        };
        if view.region.is_none() {
            return self.codestream.walk_all(data);
        }
        let area = self.window(view.region)?;
        let tiles = tiles_over(&self.codestream.siz, area);
        self.codestream.walk_through(data, &tiles)
    }

    /// Decodes only the code-blocks and layers `view` needs.
    pub fn decode_view(&self, file: &[u8], view: &View) -> Result<Image> {
        let area = self.window(view.region)?;
        let doc = self.narrow(file, view);
        let (cs, bytes, reduce) = (&doc.codestream, doc.codestream_bytes(file), view.reduce);
        image::decode(cs, bytes, reduce, area).map(|(image, _)| image)
    }

    /// Decodes `view` straight into caller-owned component `planes` matching
    /// [`Document::view_size`], skipping intermediate row buffers and copies, and returns any
    /// skipped damage warnings.
    pub fn decode_view_planes(
        &self,
        file: &[u8],
        view: &View,
        planes: &mut [&mut [i32]],
    ) -> Result<Vec<Error>> {
        let area = self.window(view.region)?;
        let doc = self.narrow(file, view);
        let cs = &doc.codestream;
        let damage =
            image::decode_planes(cs, doc.codestream_bytes(file), view.reduce, area, planes)?;
        Ok(cs.warnings.iter().cloned().chain(damage).collect())
    }

    /// Like `decode_view`, with the file's colour handling applied.
    pub fn render_view(&self, file: &[u8], view: &View) -> Result<Rendered> {
        let area = self.window(view.region)?;
        self.narrow(file, view)
            .render_with(file, false, view.reduce, Some(area))
    }

    /// Like `render_view`, keeping sRGB and grey samples at their coded precision.
    pub fn render_view_native(&self, file: &[u8], view: &View) -> Result<Rendered> {
        let area = self.window(view.region)?;
        self.narrow(file, view)
            .render_with(file, true, view.reduce, Some(area))
    }

    /// Decodes `view` in bands of whole rows from top to bottom; returns the damage skipped.
    pub fn decode_view_stripes(
        &self,
        file: &[u8],
        view: &View,
        sink: &mut (dyn FnMut(&mut Image) -> Result<()> + Send),
    ) -> Result<Vec<Error>> {
        let area = self.window(view.region)?;
        let doc = self.narrow(file, view);
        let cs = &doc.codestream;
        let damage =
            image::decode_stripes(cs, doc.codestream_bytes(file), view.reduce, area, sink)?;
        Ok(cs.warnings.iter().cloned().chain(damage).collect())
    }

    /// Width, height, channels and precision of what [`Document::decode_view_bytes`] delivers
    /// for `view`; `None` when the view needs rendering (palettes, channel definitions, colour
    /// conversion, signed, sub-sampled or mixed components).
    pub fn bytes_layout(&self, file: &[u8], view: &View) -> Result<Option<(u32, u32, usize, u8)>> {
        let area = self.window(view.region)?;
        Ok(self.plain(file, view.reduce, area))
    }

    /// Decodes `view` straight to interleaved samples, rows from the top in bands: one byte per
    /// sample up to 8 bits of precision, else two, big-endian when `big`. Returns `None`, having
    /// decoded nothing, when [`Document::bytes_layout`] is `None`; else the damage skipped.
    pub fn decode_view_bytes(
        &self,
        file: &[u8],
        view: &View,
        big: bool,
        sink: &mut (dyn FnMut(&[u8]) -> Result<()> + Send),
    ) -> Result<Option<Vec<Error>>> {
        let area = self.window(view.region)?;
        let doc = self.narrow(file, view);
        if doc.plain(file, view.reduce, area).is_none() {
            return Ok(None);
        }
        let cs = &doc.codestream;
        let bytes = doc.codestream_bytes(file);
        let damage = image::decode_bytes_stripes(cs, bytes, view.reduce, area, big, sink)?;
        Ok(Some(cs.warnings.iter().cloned().chain(damage).collect()))
    }

    /// Renders `view` like [`Document::render_stripes`], at coded precision when `native`.
    pub fn render_view_stripes(
        &self,
        file: &[u8],
        view: &View,
        native: bool,
        sink: &mut (dyn FnMut(&mut Rendered, u32) -> Result<()> + Send),
    ) -> Result<Vec<Error>> {
        let area = self.window(view.region)?;
        self.narrow(file, view)
            .render_area(file, native, view.reduce, Some(area), sink)
    }

    /// Area of tile `t` relative to the image origin.
    pub fn tile_region(&self, t: u32) -> Result<Region> {
        let s = &self.codestream.siz;
        if t as u64 >= s.tile_count() {
            return Err(Error::invalid("tile", format!("no tile {t}")));
        }
        let r = tile_owned(s, t);
        Ok(Region {
            x: r.x0 - s.x0,
            y: r.y0 - s.y0,
            width: r.width(),
            height: r.height(),
        })
    }

    /// View at the smallest resolution at least `width` by `height`, keeping layers in
    /// proportion to the area kept.
    pub fn fit(&self, width: u32, height: u32) -> Result<View> {
        let cod = self.codestream.main.cod.as_ref();
        let levels = cod.map_or(0, |c| c.coding.levels) as u32;
        let total = cod.map_or(1, |c| c.layers);
        let mut view = View::default();
        for r in (0..=levels).rev() {
            let v = View {
                reduce: r,
                ..View::default()
            };
            let (w, h) = self.view_size(&v, None)?;
            if w >= width && h >= height {
                view = v;
                break;
            }
        }
        let (w, h) = self.view_size(&view, None)?;
        let share = (width as f64 * height as f64) / (w as f64 * h as f64).max(1.0);
        let layers = (total as f64 * share.sqrt()).ceil() as u16;
        view.layers = (layers < total).then_some(layers.max(1));
        Ok(view)
    }

    /// Decodes `view` and packs it as `out` asks.
    pub fn pixels(&self, file: &[u8], view: &View, out: &Output) -> Result<Pixels> {
        if out.bits != 8 && out.bits != 16 {
            return Err(Error::invalid("sample size", format!("{} bits", out.bits)));
        }
        if out.colour {
            let r = self.render_view(file, view)?;
            return Ok(Pixels {
                width: r.width,
                height: r.height,
                channels: 4,
                bits: out.bits,
                data: rgba(&r, out.bits, out.interleaved),
            });
        }
        // Every component, interleaved, in the bytes its precision takes, is what the decoder
        // writes itself.
        if out.components.is_none()
            && out.interleaved
            && let Some((width, height, channels, precision)) = self.bytes_layout(file, view)?
            && precision.div_ceil(8) == out.bits / 8
        {
            let mut data = Vec::new();
            let mut sink = |rows: &[u8]| -> Result<()> {
                data.extend_from_slice(rows);
                Ok(())
            };
            if self
                .decode_view_bytes(file, view, cfg!(target_endian = "big"), &mut sink)?
                .is_some()
            {
                return Ok(Pixels {
                    width,
                    height,
                    channels: channels as u32,
                    bits: out.bits,
                    data,
                });
            }
        }
        let image = self.decode_view(file, view)?;
        let picked: Vec<&Component> = match &out.components {
            None => image.components.iter().collect(),
            Some(list) => list
                .iter()
                .map(|&i| {
                    image
                        .components
                        .get(i)
                        .ok_or_else(|| Error::invalid("component", format!("no component {i}")))
                })
                .collect::<Result<_>>()?,
        };
        let mut data = vec![0; packed_len(&picked, out.bits)];
        pack(&picked, out.bits, out.interleaved, &mut data)?;
        let (width, height) = picked.first().map_or((0, 0), |c| (c.width, c.height));
        Ok(Pixels {
            width,
            height,
            channels: picked.len() as u32,
            bits: out.bits,
            data,
        })
    }
}

fn unsigned(c: &Component, v: i32) -> i64 {
    if c.signed {
        v as i64 + (1i64 << (c.precision - 1))
    } else {
        v as i64
    }
}

/// Bytes `pack` writes for these components.
pub fn packed_len(comps: &[&Component], bits: u8) -> usize {
    let size = bits.div_ceil(8) as usize;
    comps.iter().map(|c| c.data.len() * size).sum()
}

/// Packs samples into `out`, shifting precisions above `bits` down and offsetting signed ones.
pub fn pack(comps: &[&Component], bits: u8, interleaved: bool, out: &mut [u8]) -> Result<()> {
    if bits != 8 && bits != 16 {
        return Err(Error::invalid("sample size", format!("{bits} bits")));
    }
    if out.len() < packed_len(comps, bits) {
        return Err(Error::invalid("output buffer", "too small"));
    }
    let Some(first) = comps.first() else {
        return Ok(());
    };
    if interleaved && comps.iter().any(|c| c.data.len() != first.data.len()) {
        return Err(Error::invalid(
            "interleaved output",
            "components differ in size",
        ));
    }
    let max = (1i64 << bits) - 1;
    let n = comps.len();
    let size = bits as usize / 8;
    let mut base = 0;
    for (k, c) in comps.iter().enumerate() {
        let shift = c.precision.saturating_sub(bits);
        for (i, &v) in c.data.iter().enumerate() {
            let u = (unsigned(c, v) >> shift).clamp(0, max);
            let at = if interleaved {
                (i * n + k) * size
            } else {
                base + i * size
            };
            if size == 1 {
                out[at] = u as u8;
            } else {
                out[at..at + 2].copy_from_slice(&(u as u16).to_ne_bytes());
            }
        }
        base += c.data.len() * size;
    }
    Ok(())
}

/// Scales rendered colour (grey replicated) and alpha to full-range RGBA.
pub fn rgba(r: &Rendered, bits: u8, interleaved: bool) -> Vec<u8> {
    let comps = &r.image.components;
    let n = r.width as usize * r.height as usize;
    let size = if bits > 8 { 2 } else { 1 };
    let top = if size == 2 { 65535.0 } else { 255.0 };
    let mut out = vec![255u8; n * 4 * size];
    let colour = r.colour_channels.min(comps.len());
    let sources = if colour >= 3 { [0, 1, 2] } else { [0; 3] };
    let channels = sources
        .iter()
        .enumerate()
        .map(|(k, &j)| (k, j))
        .chain(r.alpha.then_some((3, colour)));
    for (k, j) in channels {
        let Some(c) = comps.get(j) else {
            continue;
        };
        let scale = top / ((1i64 << c.precision) - 1) as f64;
        for (i, &v) in c.data.iter().take(n).enumerate() {
            let u = (unsigned(c, v) as f64 * scale).round().clamp(0.0, top) as u16;
            let at = (if interleaved { i * 4 + k } else { k * n + i }) * size;
            if size == 1 {
                out[at] = u as u8;
            } else {
                out[at..at + 2].copy_from_slice(&u.to_ne_bytes());
            }
        }
    }
    out
}

/// Builds an image of equally sized components from interleaved or planar samples.
pub fn image_from_samples(
    width: u32,
    height: u32,
    components: usize,
    precision: u8,
    signed: bool,
    interleaved: bool,
    samples: &[i32],
) -> Result<Image> {
    let n = width as usize * height as usize;
    if components == 0 || n == 0 || !(1..=31).contains(&precision) {
        return Err(Error::invalid("image", "empty image or bad precision"));
    }
    if n.checked_mul(components)
        .is_none_or(|total| samples.len() < total)
    {
        return Err(Error::invalid("image", "fewer samples than the size needs"));
    }
    let plane = |k: usize| -> Vec<i32> {
        if interleaved {
            samples[k..]
                .iter()
                .step_by(components)
                .take(n)
                .copied()
                .collect()
        } else {
            samples[k * n..(k + 1) * n].to_vec()
        }
    };
    Ok(Image {
        components: (0..components)
            .map(|k| Component {
                width,
                height,
                precision,
                signed,
                data: plane(k),
            })
            .collect(),
    })
}

fn layers(s: &EncodeSettings, pixels: f64, reversible: bool) -> Vec<Layer> {
    let n = s.layers.max(1) as usize;
    let halving = |k: usize| 0.5f64.powi((n - 1 - k) as i32);
    let bytes = |rate: f64| Layer::Bytes((rate * pixels / 8.0) as u64);
    let mut rates = s.rates.clone();
    rates.sort_by(f64::total_cmp);
    let mut v: Vec<Layer> = match rates.as_slice() {
        [top] if n > 1 => (0..n).map(|k| bytes(top * halving(k))).collect(),
        [] if reversible => (0..n - 1).map(|k| Layer::Fraction(halving(k))).collect(),
        [] => vec![Layer::All],
        _ => rates.iter().map(|&r| bytes(r)).collect(),
    };
    if reversible && (s.lossless || rates.is_empty()) {
        v.push(Layer::All);
    }
    v
}

/// Encodes with the same rate and layer rules as `primejpeg encode`.
pub fn encode_image(image: &Image, s: &EncodeSettings) -> Result<Vec<u8>> {
    let first = image
        .components
        .first()
        .ok_or_else(|| Error::invalid("image", "no components"))?;
    if s.layers > u16::MAX as u32 {
        return Err(Error::invalid(
            "encoder options",
            format!("{} quality layers", s.layers),
        ));
    }
    let mut o = Options::default();
    let profile = s.profile.as_deref().map(Profile::parse).transpose()?;
    if let Some(p) = &profile {
        o.tile_size = s.tiles;
        p.apply(&mut o, image);
    }
    o.tile_size = s.tiles.or(o.tile_size);
    o.levels = s.levels.unwrap_or(o.levels);
    o.progression = s.order.unwrap_or(o.progression);
    o.threads = s.threads;
    o.comment.clone_from(&s.comment);
    o.quality = s.quality;
    if s.ht {
        o.modes = BlockStyle(o.modes.0 | 0x40);
    }
    if profile.is_none() || !s.rates.is_empty() || s.lossless || s.layers > 1 || s.quality.is_some()
    {
        o.reversible = s.lossless || (s.rates.is_empty() && s.quality.is_none());
        o.layers = layers(s, first.width as f64 * first.height as f64, o.reversible);
    }
    let codestream = match &profile {
        Some(p) => {
            p.finish(&mut o);
            profile::encode(image, &o, p)?
        }
        None => encode::encode(image, &o)?,
    };
    if s.jp2 {
        encode::wrap_jp2(image, &codestream, &o)
    } else {
        Ok(codestream)
    }
}
