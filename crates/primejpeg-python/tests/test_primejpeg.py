import array
import os
import sys

import primejpeg

W, H = 59, 37
PIXELS = bytes(
    v
    for i in range(W * H)
    for v in ((i % W) * 4 & 255, (i // W) * 6 & 255, ((i % W) ^ (i // W)) * 5 & 255)
)


def test_lossless_round_trip_and_buffer_protocol():
    data = primejpeg.encode(PIXELS, W, H, 3, lossless=True, tiles=(32, 32), order="RPCL", jp2=True)
    info = primejpeg.info(data)
    assert info["format"] == "jp2"
    assert (info["width"], info["height"], len(info["components"])) == (W, H, 3)
    assert info["progression"] == "RPCL" and info["reversible"]
    img = primejpeg.decode(data)
    assert (img.width, img.height, img.channels, img.bits) == (W, H, 3, 8)
    assert img.shape == (H, W, 3)
    view = memoryview(img)
    assert view.shape == (H, W, 3) and view.format == "B" and view.readonly
    assert bytes(view) == PIXELS == img.tobytes()


def test_planar_16_bit_and_region():
    data = primejpeg.encode(PIXELS, W, H, 3, lossless=True)
    img = primejpeg.decode(data, bits=16, interleaved=False)
    view = memoryview(img)
    assert view.format == "H" and view.shape == (3, H, W)
    assert view[2, 0, 5] == PIXELS[5 * 3 + 2]
    part = primejpeg.decode(data, region=(20, 10, 30, 20), components=[0])
    assert part.shape == (20, 30, 1)
    assert memoryview(part)[3, 4, 0] == PIXELS[((10 + 3) * W + 20 + 4) * 3]
    small = primejpeg.decode(data, reduce=1, colour=True)
    assert small.shape == (19, 30, 4)


def test_quality_layers_refine():
    data = primejpeg.encode(PIXELS, W, H, 3, rates=[0.5, 1.5, 4.0])
    assert primejpeg.info(data)["layers"] == 3

    def error(layers):
        out = primejpeg.decode(data, layers=layers).tobytes()
        return sum(abs(a - b) for a, b in zip(out, PIXELS))

    a, b, c = error(1), error(2), error(3)
    assert a > b > c






def test_errors():
    try:
        primejpeg.decode(b"not a jpeg 2000 file")
    except primejpeg.Error:
        pass
    else:
        raise AssertionError("expected primejpeg.Error")


def test_numpy_view_when_available():
    try:
        import numpy as np
    except ImportError:
        return
    data = primejpeg.encode(PIXELS, W, H, 3, lossless=True)
    arr = np.asarray(primejpeg.decode(data))
    assert arr.shape == (H, W, 3) and arr.dtype == np.uint8
    assert arr.tobytes() == PIXELS
    back = primejpeg.decode(primejpeg.encode(arr, W, H, 3, lossless=True))
    assert np.array_equal(np.asarray(back), arr)
    wide = np.asarray(primejpeg.decode(data, bits=16, interleaved=False))
    assert wide.dtype == np.uint16 and wide.shape == (3, H, W)


def test_conformance_file():
    path = os.path.join(os.path.dirname(__file__), "../../../tests/conformance/input/conformance/file1.jp2")
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        img = primejpeg.decode(f.read(), colour=True, reduce=1)
    assert img.shape == (256, 384, 4)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    sys.exit(0)
