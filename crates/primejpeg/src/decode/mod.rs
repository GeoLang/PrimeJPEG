//! Codestream decoding: packets, code-blocks, inverse wavelet and component transforms.

pub(crate) mod bits;
pub mod block;
mod carve;
pub mod dwt;
pub(crate) mod fixed;
pub mod geom;
pub(crate) mod ht;
pub(crate) mod ht_tables;
pub mod image;
#[cfg(test)]
mod mixed_tests;
pub(crate) mod mq;
mod out;
pub mod region;
pub(crate) mod simd;
pub(crate) mod stream;
pub mod t1;
pub mod t2;
pub(crate) mod tagtree;
mod xfer;

pub use image::{Component, Image};

/// Items of `size` samples each that a parallel loop hands a thread at a time, at least:
/// less work than about 16 thousand samples costs more to share out than to do.
pub(crate) fn task(size: usize) -> usize {
    ((1 << 14) / size.max(1)).max(1)
}

/// Largest total sample count any decoder or reader allocates.
pub const MAX_SAMPLES: u64 = 1 << 31;

impl crate::Document {
    /// Decodes every component at full resolution, before colour rendering.
    pub fn decode(&self, file: &[u8]) -> crate::Result<Image> {
        self.decode_reduced(file, 0)
    }

    /// Decodes with the `reduce` highest resolution levels discarded.
    pub fn decode_reduced(&self, file: &[u8], reduce: u32) -> crate::Result<Image> {
        let (cs, bytes) = (&self.codestream, self.codestream_bytes(file));
        let area = geom::image_rect(&cs.siz);
        image::decode(cs, bytes, reduce, area).map(|(image, _)| image)
    }
}
