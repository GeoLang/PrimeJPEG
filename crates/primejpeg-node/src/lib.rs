//! The Node.js binding: info, decode, region decode and encode, each run off the event loop on the
//! libuv thread pool.

use napi::bindgen_prelude::{AsyncTask, Buffer, Either, Uint8Array, Uint16Array};
use napi::{Env, Error, Result, Status, Task};
use napi_derive::napi;
use primejpeg::Document;
use primejpeg::api::{self, EncodeSettings, Output, Pixels, View};

fn err(e: primejpeg::Error) -> Error {
    Error::new(Status::GenericFailure, e.to_string())
}

#[napi(object)]
#[derive(Debug)]
/// A component of a codestream: its size, depth, sign and sub-sampling.
pub struct Component {
    pub width: u32,
    pub height: u32,
    pub precision: u32,
    pub signed: bool,
    pub dx: u32,
    pub dy: u32,
}

#[napi(object)]
#[derive(Debug)]
/// What `info` reads from a file's headers.
pub struct Info {
    pub format: String,
    pub width: u32,
    pub height: u32,
    pub x0: u32,
    pub y0: u32,
    pub components: Vec<Component>,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_across: u32,
    pub tiles_down: u32,
    pub levels: u32,
    pub layers: u32,
    pub progression: String,
    pub reversible: bool,
    pub ht: bool,
    pub rsiz: u32,
    pub colour: String,
}

#[napi(object)]
#[derive(Debug, Clone, Copy)]
/// An area of the full-size image, in pixels.
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
/// What to decode and how to hand it back; every field is optional. `reduce` discards that many of
/// the highest resolutions, `layers` keeps the first quality layers, `colour` asks for sRGB with
/// the file's colour handling, and `bits` is 8 or 16.
pub struct DecodeOptions {
    pub reduce: Option<u32>,
    pub layers: Option<u32>,
    pub region: Option<Region>,
    pub components: Option<Vec<u32>>,
    pub bits: Option<u32>,
    pub interleaved: Option<bool>,
    pub colour: Option<bool>,
    pub exact: Option<bool>,
    pub precise: Option<bool>,
}

#[napi(object)]
/// Decoded samples: bytes at 8 bits, 16-bit words above.
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub bits: u32,
    pub data: Either<Buffer, Uint16Array>,
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("channels", &self.channels)
            .field("bits", &self.bits)
            .finish_non_exhaustive()
    }
}

#[napi(object)]
#[derive(Debug, Clone)]
/// The shape of the samples handed to `encode`.
pub struct ImageLayout {
    pub width: u32,
    pub height: u32,
    pub components: u32,
    pub precision: Option<u32>,
    pub signed: Option<bool>,
    pub interleaved: Option<bool>,
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
/// Coding options; every field is optional.
pub struct EncodeOptions {
    pub lossless: Option<bool>,
    pub rates: Option<Vec<f64>>,
    pub quality: Option<f64>,
    pub layers: Option<u32>,
    pub levels: Option<u32>,
    pub tiles: Option<Vec<u32>>,
    pub order: Option<String>,
    pub ht: Option<bool>,
    pub profile: Option<String>,
    pub jp2: Option<bool>,
    pub threads: Option<u32>,
    pub comment: Option<String>,
}

#[napi]
/// Reads a file's headers without decoding it.
pub fn info(data: Uint8Array) -> Result<Info> {
    let doc = Document::parse(&data).map_err(err)?;
    let i = doc.info();
    Ok(Info {
        format: i.format,
        width: i.width,
        height: i.height,
        x0: i.x0,
        y0: i.y0,
        components: i
            .components
            .iter()
            .map(|c| Component {
                width: c.width,
                height: c.height,
                precision: c.precision as u32,
                signed: c.signed,
                dx: c.dx as u32,
                dy: c.dy as u32,
            })
            .collect(),
        tile_width: i.tile_width,
        tile_height: i.tile_height,
        tiles_across: i.tiles_across,
        tiles_down: i.tiles_down,
        levels: i.levels as u32,
        layers: i.layers as u32,
        progression: api::order_name(i.progression).into(),
        reversible: i.reversible,
        ht: i.ht,
        rsiz: i.rsiz as u32,
        colour: i.colour,
    })
}

#[derive(Debug)]
/// A decode on its way through the libuv thread pool.
pub struct Decode {
    data: Vec<u8>,
    options: DecodeOptions,
}

impl Task for Decode {
    type Output = Pixels;
    type JsValue = Image;

    fn compute(&mut self) -> Result<Pixels> {
        let o = &self.options;
        let mut doc = Document::parse_main_header(&self.data).map_err(err)?;
        doc.codestream.exact = o.exact.unwrap_or(false);
        doc.codestream.precise = o.precise.unwrap_or(false);
        let view = View {
            reduce: o.reduce.unwrap_or(0),
            layers: o.layers.filter(|&l| l > 0).map(|l| l.min(65535) as u16),
            region: o.region.map(|r| api::Region {
                x: r.x,
                y: r.y,
                width: r.width,
                height: r.height,
            }),
        };
        let output = Output {
            components: o
                .components
                .as_ref()
                .map(|c| c.iter().map(|&c| c as usize).collect()),
            bits: o.bits.unwrap_or(8).min(16) as u8,
            interleaved: o.interleaved.unwrap_or(true),
            colour: o.colour.unwrap_or(false),
        };
        doc.walk_view(&self.data, &view).map_err(err)?;
        doc.pixels(&self.data, &view, &output).map_err(err)
    }

    fn resolve(&mut self, _env: Env, p: Pixels) -> Result<Image> {
        let data = if p.bits == 16 {
            let wide: Vec<u16> = p
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                .collect();
            Either::B(Uint16Array::from(wide))
        } else {
            Either::A(Buffer::from(p.data))
        };
        Ok(Image {
            width: p.width,
            height: p.height,
            channels: p.channels,
            bits: p.bits as u32,
            data,
        })
    }
}

#[napi(ts_return_type = "Promise<Image>")]
/// Decodes a file off the event loop.
pub fn decode(data: Uint8Array, options: Option<DecodeOptions>) -> AsyncTask<Decode> {
    AsyncTask::new(Decode {
        data: data.to_vec(),
        options: options.unwrap_or_default(),
    })
}

#[napi(ts_return_type = "Promise<Image>")]
/// Decodes an area of a file off the event loop; only the tiles it meets are decoded.
pub fn decode_region(
    data: Uint8Array,
    region: Region,
    options: Option<DecodeOptions>,
) -> AsyncTask<Decode> {
    let mut options = options.unwrap_or_default();
    options.region = Some(region);
    AsyncTask::new(Decode {
        data: data.to_vec(),
        options,
    })
}

#[derive(Debug)]
/// An encode on its way through the libuv thread pool.
pub struct Encode {
    samples: Vec<i32>,
    layout: ImageLayout,
    options: EncodeOptions,
}

impl Task for Encode {
    type Output = Vec<u8>;
    type JsValue = Buffer;

    fn compute(&mut self) -> Result<Vec<u8>> {
        let l = &self.layout;
        let o = &self.options;
        let image = api::image_from_samples(
            l.width,
            l.height,
            l.components as usize,
            l.precision.unwrap_or(8).min(31) as u8,
            l.signed.unwrap_or(false),
            l.interleaved.unwrap_or(true),
            &self.samples,
        )
        .map_err(err)?;
        let settings = EncodeSettings {
            lossless: o.lossless.unwrap_or(false),
            rates: o.rates.clone().unwrap_or_default(),
            quality: o.quality,
            layers: o.layers.unwrap_or(1),
            levels: o.levels.map(|l| l.min(32) as u8),
            tiles: match o.tiles.as_deref() {
                Some([w, h]) => Some((*w, *h)),
                Some(_) => return Err(Error::from_reason("tiles must be [width, height]")),
                None => None,
            },
            order: o
                .order
                .as_deref()
                .map(api::parse_order)
                .transpose()
                .map_err(err)?,
            ht: o.ht.unwrap_or(false),
            profile: o.profile.clone(),
            jp2: o.jp2.unwrap_or(false),
            threads: o.threads.map(|t| t as usize),
            comment: o.comment.clone(),
        };
        api::encode_image(&image, &settings).map_err(err)
    }

    fn resolve(&mut self, _env: Env, out: Vec<u8>) -> Result<Buffer> {
        Ok(out.into())
    }
}

#[napi(ts_return_type = "Promise<Buffer>")]
/// Encodes 8 or 16-bit samples off the event loop.
pub fn encode(
    samples: Either<Uint8Array, Uint16Array>,
    layout: ImageLayout,
    options: Option<EncodeOptions>,
) -> AsyncTask<Encode> {
    let signed = layout.signed.unwrap_or(false);
    let (samples, default_precision): (Vec<i32>, u32) = match samples {
        Either::A(b) => (
            b.iter()
                .map(|&v| if signed { v as i8 as i32 } else { v as i32 })
                .collect(),
            8,
        ),
        Either::B(w) => (
            w.iter()
                .map(|&v| if signed { v as i16 as i32 } else { v as i32 })
                .collect(),
            16,
        ),
    };
    let mut layout = layout;
    layout.precision.get_or_insert(default_precision);
    AsyncTask::new(Encode {
        samples,
        layout,
        options: options.unwrap_or_default(),
    })
}
