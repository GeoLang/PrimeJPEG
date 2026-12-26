#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Orientation {
    pub transpose: bool,
    pub hflip: bool,
    pub vflip: bool,
}

impl Orientation {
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
