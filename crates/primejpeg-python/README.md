# PrimeJPEG for Python

The fastest open-source JPEG 2000 codec, with HTJ2K decoding. Written in Rust, released under AGPL 3.0, with parts under Apache 2.0.

```sh
pip install primejpeg
```

```python
import numpy, primejpeg

data = open("picture.jp2", "rb").read()
image = primejpeg.decode(data)
pixels = numpy.asarray(image)   # (height, width, channels), no copy

half = primejpeg.decode(data, reduce=1)

encoded = primejpeg.encode(pixels, image.width, image.height, image.channels, lossless=True)
```

`decode` takes `reduce`, `layers`, `region`, `components`, `bits`, `interleaved`, `colour`, `exact` and `precise`. `encode` takes `lossless`, `rates`, `quality`, `layers`, `levels`, `tiles`, `order`, `profile`, `jp2`, `threads` and `comment`. `info(data)` describes a file without decoding it.

Python 3.11 or newer. Source, benchmarks and the other bindings: <https://github.com/alam00000/PrimeJPEG>
