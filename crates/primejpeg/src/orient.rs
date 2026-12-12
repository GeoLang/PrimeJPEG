//! Turns, flips and transposes of a decoded picture.

/// Change of image orientation: an optional transposition, then flips.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Orientation {
    /// Swap rows and columns.
    pub transpose: bool,
    /// Mirror left to right.
    pub hflip: bool,
    /// Mirror top to bottom.
    pub vflip: bool,
}

impl Orientation {
    /// Clockwise rotation by a multiple of 90 degrees.
    pub fn rotate(degrees: u32) -> Option<Orientation> {
        let (transpose, hflip, vflip) = match degrees % 360 {
            0 => (false, false, false),
            90 => (true, true, false),
            180 => (false, true, true),
            270 => (true, false, true),
            _ => return None,
        };
        Some(Orientation {
            transpose,
            hflip,
            vflip,
        })
    }

    /// `self` followed by `next`.
    pub fn then(self, next: Orientation) -> Orientation {
        let (h, v) = if next.transpose {
            (self.vflip, self.hflip)
        } else {
            (self.hflip, self.vflip)
        };
        Orientation {
            transpose: self.transpose ^ next.transpose,
            hflip: h ^ next.hflip,
            vflip: v ^ next.vflip,
        }
    }
}

impl Orientation {
    /// `image` as this orientation leaves it, every component on its own.
    pub fn apply(self, image: &crate::decode::Image) -> crate::decode::Image {
        let components = image.components.iter().map(|c| {
            let (w, h) = (c.width as usize, c.height as usize);
            let (width, height) = if self.transpose {
                (c.height, c.width)
            } else {
                (c.width, c.height)
            };
            crate::decode::Component {
                width,
                height,
                data: reorient(&c.data, w, h, self),
                ..c.clone()
            }
        });
        crate::decode::Image {
            components: components.collect(),
        }
    }
}

/// The `w` by `h` raster `a` as `o` leaves it.
pub(crate) fn reorient<T: Copy>(a: &[T], w: usize, h: usize, o: Orientation) -> Vec<T> {
    let (nw, nh) = if o.transpose { (h, w) } else { (w, h) };
    let mut out = Vec::with_capacity(a.len());
    for y in 0..nh {
        let y1 = if o.vflip { nh - 1 - y } else { y };
        for x in 0..nw {
            let x1 = if o.hflip { nw - 1 - x } else { x };
            let (sx, sy) = if o.transpose { (y1, x1) } else { (x1, y1) };
            out.push(a[sy * w + sx]);
        }
    }
    out
}
