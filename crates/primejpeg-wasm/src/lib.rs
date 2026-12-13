//! The WebAssembly binding: a `Decoder` over a file's bytes, and `encode`.
#![cfg(target_arch = "wasm32")]

use js_sys::{Array, Object, Reflect, Uint8Array, Uint16Array};
use primejpeg::Document;
use primejpeg::api::{self, EncodeSettings, Output, Region, View};
use wasm_bindgen::prelude::*;

/// Threads for a build with shared memory (`+atomics`): web workers that take the pool's work.
#[cfg(target_feature = "atomics")]
mod pool {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock, mpsc};

    use js_sys::Promise;
    use wasm_bindgen::prelude::*;

    type Job = Box<dyn FnOnce() + Send>;

    static QUEUE: OnceLock<Mutex<mpsc::Receiver<Job>>> = OnceLock::new();
    // Threads asked for (0 before the first call), and threads running.
    static ASKED: AtomicUsize = AtomicUsize::new(0);
    static COUNT: AtomicUsize = AtomicUsize::new(1);

    #[wasm_bindgen(module = "/src/threads.js")]
    extern "C" {
        #[wasm_bindgen(js_name = startWorkers)]
        fn start_workers(
            module: JsValue,
            memory: JsValue,
            count: Option<u32>,
            ready: JsValue,
        ) -> Promise;
    }

    pub(crate) fn start(count: Option<u32>) -> Promise {
        // The pool is made once; a later call learns what the first one got.
        if ASKED.swap(1, Ordering::SeqCst) != 0 {
            return Promise::resolve(&JsValue::from(COUNT.load(Ordering::SeqCst) as u32));
        }
        let ready = Closure::once_into_js(|n: u32| {
            let (jobs, queue) = mpsc::channel::<Job>();
            if QUEUE.set(Mutex::new(queue)).is_ok() {
                COUNT.store(n as usize, Ordering::SeqCst);
                primejpeg::set_threads(n as usize);
                primejpeg::set_spawner(move |job| drop(jobs.send(job)));
            }
        });
        start_workers(wasm_bindgen::module(), wasm_bindgen::memory(), count, ready)
    }

    /// The body of a pool thread: runs what the pool sends until the pool is gone.
    #[wasm_bindgen(js_name = runWorker)]
    pub fn run_worker() {
        let Some(queue) = QUEUE.get() else { return };
        loop {
            let job = queue.lock().unwrap_or_else(|e| e.into_inner()).recv();
            match job {
                Ok(job) => job(),
                Err(_) => return,
            }
        }
    }
}

/// Starts threads for decoding, `count` of them or one per core, and resolves to the number
/// in use. That is 1, with everything on the calling thread as before, unless this is a build
/// with shared memory, called from a worker of a cross-origin isolated page.
#[wasm_bindgen(js_name = initThreads)]
pub fn init_threads(count: Option<u32>) -> js_sys::Promise {
    #[cfg(target_feature = "atomics")]
    return pool::start(count);
    #[cfg(not(target_feature = "atomics"))]
    {
        let _ = count;
        js_sys::Promise::resolve(&JsValue::from(1))
    }
}

fn err(e: primejpeg::Error) -> JsError {
    JsError::new(&e.to_string())
}

fn field(o: &JsValue, name: &str) -> Option<JsValue> {
    if !o.is_object() {
        return None;
    }
    Reflect::get(o, &JsValue::from_str(name))
        .ok()
        .filter(|v| !v.is_undefined() && !v.is_null())
}

fn num(o: &JsValue, name: &str) -> Option<f64> {
    field(o, name).and_then(|v| v.as_f64())
}

fn flag(o: &JsValue, name: &str) -> Option<bool> {
    field(o, name).and_then(|v| v.as_bool())
}

fn text(o: &JsValue, name: &str) -> Option<String> {
    field(o, name).and_then(|v| v.as_string())
}

fn numbers(o: &JsValue, name: &str) -> Option<Vec<f64>> {
    field(o, name).map(|v| Array::from(&v).iter().filter_map(|x| x.as_f64()).collect())
}

// The view a JavaScript options object asks for: `reduce`, `layers`, `region`.
fn view_of(o: &JsValue) -> View {
    View {
        reduce: num(o, "reduce").unwrap_or(0.0) as u32,
        layers: num(o, "layers")
            .filter(|&l| l >= 1.0)
            .map(|l| l.min(65535.0) as u16),
        region: field(o, "region").map(|r| Region {
            x: num(&r, "x").unwrap_or(0.0) as u32,
            y: num(&r, "y").unwrap_or(0.0) as u32,
            width: num(&r, "width").unwrap_or(0.0) as u32,
            height: num(&r, "height").unwrap_or(0.0) as u32,
        }),
    }
}

#[wasm_bindgen]
#[derive(Debug)]
/// Decoded samples with their shape.
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub bits: u8,
    data: Vec<u8>,
}

#[wasm_bindgen]
impl Image {
    #[wasm_bindgen(getter)]
    /// The samples: a `Uint8Array` at 8 bits, a `Uint16Array` above.
    pub fn data(&self) -> JsValue {
        if self.bits == 8 {
            return Uint8Array::from(self.data.as_slice()).into();
        }
        let wide: Vec<u16> = self
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_ne_bytes(c))
            .collect();
        Uint16Array::from(wide.as_slice()).into()
    }
}

/// A metadata box as a plain object: `type` and its `text`, `values`, `regions` or `children`.
fn meta_value(m: &primejpeg::jp2::Meta) -> JsValue {
    use primejpeg::jp2::Meta;
    match m {
        Meta::Xml(t) => object(&[("type", "xml".into()), ("text", t.as_str().into())]),
        Meta::Label(t) => object(&[("type", "label".into()), ("text", t.as_str().into())]),
        Meta::Numbers(n) => object(&[
            ("type", "numbers".into()),
            (
                "values",
                n.iter()
                    .map(|&v| JsValue::from(v))
                    .collect::<Array>()
                    .into(),
            ),
        ]),
        Meta::Regions(r) => object(&[
            ("type", "regions".into()),
            (
                "regions",
                r.iter()
                    .map(|r| {
                        object(&[
                            ("x", r.x.into()),
                            ("y", r.y.into()),
                            ("width", r.width.into()),
                            ("height", r.height.into()),
                            ("ellipse", (r.kind == 1).into()),
                            ("coded", r.coded.into()),
                            ("priority", r.priority.into()),
                        ])
                    })
                    .collect::<Array>()
                    .into(),
            ),
        ]),
        Meta::Association(c) => object(&[
            ("type", "association".into()),
            (
                "children",
                c.iter().map(meta_value).collect::<Array>().into(),
            ),
        ]),
        Meta::Uuid { id, .. } => object(&[
            ("type", "uuid".into()),
            (
                "id",
                id.iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    .into(),
            ),
        ]),
        Meta::UuidInfo { url, .. } => {
            object(&[("type", "uuidInfo".into()), ("url", url.as_str().into())])
        }
    }
}

/// A metadata box from a plain object as [`meta_value`] gives them.
fn meta_of(v: &JsValue) -> Result<primejpeg::jp2::Meta, JsError> {
    use primejpeg::jp2::{Meta, RegionDesc};
    let list = |name: &str| field(v, name).map(|a| Array::from(&a).iter().collect::<Vec<_>>());
    Ok(match text(v, "type").as_deref() {
        Some("xml") => Meta::Xml(text(v, "text").unwrap_or_default()),
        Some("label") => Meta::Label(text(v, "text").unwrap_or_default()),
        Some("numbers") => Meta::Numbers(
            numbers(v, "values")
                .unwrap_or_default()
                .into_iter()
                .map(|n| n as u32)
                .collect(),
        ),
        Some("regions") => Meta::Regions(
            list("regions")
                .unwrap_or_default()
                .iter()
                .map(|r| RegionDesc {
                    coded: flag(r, "coded").unwrap_or(false),
                    kind: flag(r, "ellipse").unwrap_or(false) as u8,
                    priority: num(r, "priority").unwrap_or(0.0) as u8,
                    x: num(r, "x").unwrap_or(0.0) as u32,
                    y: num(r, "y").unwrap_or(0.0) as u32,
                    width: num(r, "width").unwrap_or(1.0) as u32,
                    height: num(r, "height").unwrap_or(1.0) as u32,
                })
                .collect(),
        ),
        Some("association") => Meta::Association(
            list("children")
                .unwrap_or_default()
                .iter()
                .map(meta_of)
                .collect::<Result<_, _>>()?,
        ),
        other => {
            return Err(JsError::new(&format!(
                "cannot write metadata of type {other:?}"
            )));
        }
    })
}

fn object(fields: &[(&str, JsValue)]) -> JsValue {
    let o = Object::new();
    for (k, v) in fields {
        Reflect::set(&o, &JsValue::from_str(k), v).expect("plain object");
    }
    o.into()
}

#[wasm_bindgen]
#[derive(Debug)]
/// A file's bytes, parsed once and decoded as often as views are asked for.
pub struct Decoder {
    data: Vec<u8>,
    doc: Document,
}

#[wasm_bindgen]
impl Decoder {
    #[wasm_bindgen(constructor)]
    pub fn new(data: Vec<u8>) -> Result<Decoder, JsError> {
        let doc = Document::parse(&data).map_err(err)?;
        Ok(Decoder { data, doc })
    }

    pub fn info(&self) -> JsValue {
        let i = self.doc.info();
        let components: Array = i
            .components
            .iter()
            .map(|c| {
                object(&[
                    ("width", c.width.into()),
                    ("height", c.height.into()),
                    ("precision", c.precision.into()),
                    ("signed", c.signed.into()),
                    ("dx", c.dx.into()),
                    ("dy", c.dy.into()),
                ])
            })
            .collect();
        object(&[
            ("format", i.format.into()),
            ("width", i.width.into()),
            ("height", i.height.into()),
            ("x0", i.x0.into()),
            ("y0", i.y0.into()),
            ("components", components.into()),
            ("tileWidth", i.tile_width.into()),
            ("tileHeight", i.tile_height.into()),
            ("tilesAcross", i.tiles_across.into()),
            ("tilesDown", i.tiles_down.into()),
            ("tileParts", (i.tile_parts as u32).into()),
            ("levels", i.levels.into()),
            ("layers", i.layers.into()),
            ("progression", api::order_name(i.progression).into()),
            ("reversible", i.reversible.into()),
            ("ht", i.ht.into()),
            ("rsiz", i.rsiz.into()),
            ("codestreams", (i.codestreams as u32).into()),
            ("colour", i.colour.into()),
        ])
    }

    /// The file's top-level metadata boxes, in order, as plain objects.
    pub fn metadata(&self) -> Array {
        match primejpeg::jp2::is_jp2(&self.data) {
            true => primejpeg::jp2::Jp2::parse(&self.data)
                .map(|f| f.metadata.iter().map(meta_value).collect())
                .unwrap_or_default(),
            false => Array::new(),
        }
    }

    /// The file with its metadata changed: each change is `{remove: n}`, `{replace: n, item}`
    /// or `{add: item}`, `n` counting the boxes [`Decoder::metadata`] lists and `item` one such
    /// box. Removed boxes become free space and new ones go at the end, so nothing else moves.
    pub fn edit(&self, changes: Array) -> Result<Vec<u8>, JsError> {
        use primejpeg::jp2::{MetaEdit, edit_metadata, meta_box};
        let bytes = |v: JsValue| -> Result<Vec<u8>, JsError> {
            meta_box(&meta_of(&v)?).ok_or_else(|| JsError::new("UUID boxes cannot be written here"))
        };
        let edits = changes
            .iter()
            .map(|c| {
                Ok(
                    match (num(&c, "remove"), num(&c, "replace"), field(&c, "add")) {
                        (Some(n), ..) => MetaEdit::Remove(n as usize),
                        (_, Some(n), _) => MetaEdit::Replace(
                            n as usize,
                            bytes(field(&c, "item").unwrap_or_default())?,
                        ),
                        (.., Some(item)) => MetaEdit::Add(bytes(item)?),
                        _ => return Err(JsError::new("a change is remove, replace or add")),
                    },
                )
            })
            .collect::<Result<Vec<_>, JsError>>()?;
        edit_metadata(&self.data, &edits).map_err(err)
    }

    pub fn decode(&mut self, options: JsValue) -> Result<Image, JsError> {
        self.doc.codestream.exact = flag(&options, "exact").unwrap_or(false);
        self.doc.codestream.precise = flag(&options, "precise").unwrap_or(false);
        let out = Output {
            components: numbers(&options, "components")
                .map(|v| v.into_iter().map(|c| c as usize).collect()),
            bits: num(&options, "bits").map_or(8, |b| b as u8),
            interleaved: flag(&options, "interleaved").unwrap_or(true),
            colour: flag(&options, "colour").unwrap_or(false),
        };
        let p = self
            .doc
            .pixels(&self.data, &view_of(&options), &out)
            .map_err(err)?;
        Ok(Image {
            width: p.width,
            height: p.height,
            channels: p.channels,
            bits: p.bits,
            data: p.data,
        })
    }
}

#[wasm_bindgen]
pub fn encode(samples: JsValue, layout: JsValue, options: JsValue) -> Result<Vec<u8>, JsError> {
    let signed = flag(&layout, "signed").unwrap_or(false);
    let (values, default_bits): (Vec<i32>, u8) = if samples.is_instance_of::<Uint16Array>() {
        let v = Uint16Array::from(samples).to_vec();
        (
            v.into_iter()
                .map(|x| if signed { x as i16 as i32 } else { x as i32 })
                .collect(),
            16,
        )
    } else {
        let v = Uint8Array::new(&samples).to_vec();
        (
            v.into_iter()
                .map(|x| if signed { x as i8 as i32 } else { x as i32 })
                .collect(),
            8,
        )
    };
    let image = api::image_from_samples(
        num(&layout, "width").unwrap_or(0.0) as u32,
        num(&layout, "height").unwrap_or(0.0) as u32,
        num(&layout, "components").unwrap_or(1.0) as usize,
        num(&layout, "precision").map_or(default_bits, |p| p as u8),
        signed,
        flag(&layout, "interleaved").unwrap_or(true),
        &values,
    )
    .map_err(err)?;
    let tiles = numbers(&options, "tiles");
    let settings = EncodeSettings {
        lossless: flag(&options, "lossless").unwrap_or(false),
        rates: numbers(&options, "rates").unwrap_or_default(),
        quality: num(&options, "quality"),
        layers: num(&options, "layers").unwrap_or(1.0) as u32,
        levels: num(&options, "levels").map(|l| l as u8),
        tiles: match tiles.as_deref() {
            Some([w, h]) => Some((*w as u32, *h as u32)),
            _ => None,
        },
        order: text(&options, "order")
            .as_deref()
            .map(api::parse_order)
            .transpose()
            .map_err(err)?,
        ht: flag(&options, "ht").unwrap_or(false),
        profile: text(&options, "profile"),
        jp2: flag(&options, "jp2").unwrap_or(false),
        threads: Some(1),
        comment: text(&options, "comment"),
    };
    api::encode_image(&image, &settings).map_err(err)
}
