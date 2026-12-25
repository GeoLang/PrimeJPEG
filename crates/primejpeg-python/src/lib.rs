//! The Python binding: `decode` returns an image that lends its samples through the buffer
//! protocol, and `encode` takes any object that does the same.

use std::ffi::{c_int, c_void};
use std::ptr;

use primejpeg::Document;
use primejpeg::api::{self, EncodeSettings, Output, Region, View};
use pyo3::buffer::PyBuffer;
use pyo3::create_exception;
use pyo3::exceptions::{PyBufferError, PyException, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

create_exception!(primejpeg, Error, PyException);

fn err(e: primejpeg::Error) -> PyErr {
    Error::new_err(e.to_string())
}

// The bytes of any object with the buffer protocol.
fn bytes_of(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    PyBuffer::<u8>::get(obj)?.to_vec(obj.py())
}

#[pyclass(frozen, module = "primejpeg")]
#[derive(Debug)]
/// A decoded image. It lends its samples through the buffer protocol, so `numpy.asarray(image)` is
/// an array of them without a copy.
pub struct Image {
    #[pyo3(get)]
    width: u32,
    #[pyo3(get)]
    height: u32,
    #[pyo3(get)]
    channels: u32,
    #[pyo3(get)]
    bits: u8,
    #[pyo3(get)]
    interleaved: bool,
    data: Vec<u8>,
    shape: [isize; 3],
    strides: [isize; 3],
}

#[pymethods]
impl Image {
    #[getter]
    fn shape(&self) -> (isize, isize, isize) {
        (self.shape[0], self.shape[1], self.shape[2])
    }

    fn tobytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.data)
    }

    fn __len__(&self) -> usize {
        self.data.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "<primejpeg.Image {}x{} channels={} bits={} {}>",
            self.width,
            self.height,
            self.channels,
            self.bits,
            if self.interleaved {
                "interleaved"
            } else {
                "planar"
            }
        )
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("view is null"));
        }
        if flags & ffi::PyBUF_WRITABLE == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("decoded images are read-only"));
        }
        let me = slf.get();
        let wide = me.bits > 8;
        let format: &'static [u8] = if wide { b"H\0" } else { b"B\0" };
        let nd = flags & ffi::PyBUF_ND == ffi::PyBUF_ND;
        // SAFETY: `view` is not null and Python's to fill. What it points into belongs to the
        // image, which the view holds a reference to until it is released and which never changes.
        unsafe {
            (*view).buf = me.data.as_ptr() as *mut c_void;
            (*view).len = me.data.len() as isize;
            (*view).readonly = 1;
            (*view).itemsize = if wide { 2 } else { 1 };
            (*view).format = if flags & ffi::PyBUF_FORMAT == ffi::PyBUF_FORMAT {
                format.as_ptr() as *mut _
            } else {
                ptr::null_mut()
            };
            (*view).ndim = if nd { 3 } else { 1 };
            (*view).shape = if nd {
                me.shape.as_ptr() as *mut isize
            } else {
                ptr::null_mut()
            };
            (*view).strides = if flags & ffi::PyBUF_STRIDES == ffi::PyBUF_STRIDES {
                me.strides.as_ptr() as *mut isize
            } else {
                ptr::null_mut()
            };
            (*view).suboffsets = ptr::null_mut();
            (*view).internal = ptr::null_mut();
            (*view).obj = slf.into_any().into_ptr();
        }
        Ok(())
    }
}

#[pyfunction]
fn info<'py>(py: Python<'py>, data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let bytes = bytes_of(data)?;
    let i = Document::parse(&bytes).map_err(err)?.info();
    let d = PyDict::new(py);
    d.set_item("format", i.format)?;
    d.set_item("width", i.width)?;
    d.set_item("height", i.height)?;
    d.set_item("x0", i.x0)?;
    d.set_item("y0", i.y0)?;
    let comps: Vec<Bound<'py, PyDict>> = i
        .components
        .iter()
        .map(|c| {
            let e = PyDict::new(py);
            e.set_item("width", c.width)?;
            e.set_item("height", c.height)?;
            e.set_item("precision", c.precision)?;
            e.set_item("signed", c.signed)?;
            e.set_item("dx", c.dx)?;
            e.set_item("dy", c.dy)?;
            Ok(e)
        })
        .collect::<PyResult<_>>()?;
    d.set_item("components", comps)?;
    d.set_item("tile_width", i.tile_width)?;
    d.set_item("tile_height", i.tile_height)?;
    d.set_item("tiles_across", i.tiles_across)?;
    d.set_item("tiles_down", i.tiles_down)?;
    d.set_item("levels", i.levels)?;
    d.set_item("layers", i.layers)?;
    d.set_item("progression", api::order_name(i.progression))?;
    d.set_item("reversible", i.reversible)?;
    d.set_item("ht", i.ht)?;
    d.set_item("rsiz", i.rsiz)?;
    d.set_item("colour", i.colour)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (data, *, reduce=0, layers=None, region=None, components=None, bits=8, interleaved=true, colour=false, exact=false, precise=false))]
#[allow(clippy::too_many_arguments)]
fn decode(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    reduce: u32,
    layers: Option<u16>,
    region: Option<(u32, u32, u32, u32)>,
    components: Option<Vec<usize>>,
    bits: u8,
    interleaved: bool,
    colour: bool,
    exact: bool,
    precise: bool,
) -> PyResult<Image> {
    let bytes = bytes_of(data)?;
    let view = View {
        reduce,
        layers: layers.filter(|&l| l > 0),
        region: region.map(|(x, y, width, height)| Region {
            x,
            y,
            width,
            height,
        }),
    };
    let out = Output {
        components,
        bits,
        interleaved,
        colour,
    };
    let px = py
        .detach(|| {
            Document::parse_main_header(&bytes).and_then(|mut doc| {
                doc.walk_view(&bytes, &view)?;
                doc.codestream.exact = exact;
                doc.codestream.precise = precise;
                doc.pixels(&bytes, &view, &out)
            })
        })
        .map_err(err)?;
    let size = if px.bits > 8 { 2 } else { 1 };
    let (w, h, c) = (px.width as isize, px.height as isize, px.channels as isize);
    let (shape, strides) = if interleaved {
        ([h, w, c], [w * c * size, c * size, size])
    } else {
        ([c, h, w], [h * w * size, w * size, size])
    };
    Ok(Image {
        width: px.width,
        height: px.height,
        channels: px.channels,
        bits: px.bits,
        interleaved,
        data: px.data,
        shape,
        strides,
    })
}

// The samples of a buffer as numbers: bytes at 8 bits, native 16-bit words above.
fn samples_of(obj: &Bound<'_, PyAny>, bits: u8, signed: bool) -> PyResult<Vec<i32>> {
    let py = obj.py();
    if bits <= 8 {
        let v = bytes_of(obj)?;
        return Ok(v
            .into_iter()
            .map(|b| if signed { b as i8 as i32 } else { b as i32 })
            .collect());
    }
    let wide: Vec<u16> = match PyBuffer::<u16>::get(obj) {
        Ok(b) => b.to_vec(py)?,
        Err(_) => bytes_of(obj)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes([c[0], c[1]]))
            .collect(),
    };
    Ok(wide
        .into_iter()
        .map(|v| if signed { v as i16 as i32 } else { v as i32 })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (samples, width, height, components, *, bits=8, precision=None, signed=false, interleaved=true, lossless=false, rates=None, quality=None, layers=1, levels=None, tiles=None, order=None, ht=false, profile=None, jp2=false, threads=None, comment=None))]
#[allow(clippy::too_many_arguments)]
fn encode<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    width: u32,
    height: u32,
    components: usize,
    bits: u8,
    precision: Option<u8>,
    signed: bool,
    interleaved: bool,
    lossless: bool,
    rates: Option<Vec<f64>>,
    quality: Option<f64>,
    layers: u32,
    levels: Option<u8>,
    tiles: Option<(u32, u32)>,
    order: Option<String>,
    ht: bool,
    profile: Option<String>,
    jp2: bool,
    threads: Option<usize>,
    comment: Option<String>,
) -> PyResult<Bound<'py, PyBytes>> {
    if bits != 8 && bits != 16 {
        return Err(PyValueError::new_err("bits must be 8 or 16"));
    }
    let values = samples_of(samples, bits, signed)?;
    let precision = precision.unwrap_or(bits);
    let settings = EncodeSettings {
        lossless,
        rates: rates.unwrap_or_default(),
        quality,
        layers,
        levels,
        tiles,
        order: order
            .as_deref()
            .map(api::parse_order)
            .transpose()
            .map_err(err)?,
        ht,
        profile,
        jp2,
        threads,
        comment,
    };
    let out = py
        .detach(|| {
            api::image_from_samples(
                width,
                height,
                components,
                precision,
                signed,
                interleaved,
                &values,
            )
            .and_then(|image| api::encode_image(&image, &settings))
        })
        .map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
#[pyo3(name = "primejpeg")]
fn primejpeg_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("Error", m.py().get_type::<Error>())?;
    m.add_class::<Image>()?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    Ok(())
}
