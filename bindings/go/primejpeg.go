// Package primejpeg reads and writes JPEG 2000 and HTJ2K files with PrimeJPEG, the fastest
// open-source JPEG 2000 codec, through its C library.
//
// The compiler must find primejpeg.h and the linker libprimejpeg_capi: install both, or point
// CGO_CFLAGS=-I... and CGO_LDFLAGS=-L... at them.
package primejpeg

/*
#cgo LDFLAGS: -lprimejpeg_capi
#include <stdlib.h>
#include <primejpeg.h>
*/
import "C"

import (
	"errors"
	"runtime"
	"unsafe"
)

// Error is a failure the library reported, with its code and message.
type Error struct {
	Code    int
	Message string
}

func (e *Error) Error() string { return e.Message }

// Info is what a file holds.
type Info struct {
	Width, Height, X0, Y0, Components      uint32
	TileWidth, TileHeight                  uint32
	TilesAcross, TilesDown, Levels, Layers uint32
	Progression                            uint8
	Reversible, HT, JP2                    bool
	Rsiz                                   uint16
	TileParts, Codestreams                 uint32
}

// Image is decoded samples: channels of 8 or 16 bits (little-endian).
type Image struct {
	Width, Height, Channels, Bits int
	Samples                       []byte
}

// DecodeOptions says what part of a file to decode and how. Start from DefaultDecodeOptions.
type DecodeOptions struct {
	// Halvings of the resolution.
	Reduce uint32
	// Quality layers read; 0 for all.
	MaxLayers uint32
	// Region on the full-resolution grid; zero width for the whole picture.
	RegionX, RegionY, RegionWidth, RegionHeight uint32
	// Components decoded; nil for all.
	Components []uint32
	// Bits a sample, 8 or 16.
	Bits uint8
	// Channels interleaved a pixel at a time rather than plane after plane.
	Interleaved bool
	// Colour converted to sRGB as RGBA (or grey and alpha); false gives the components as coded.
	Colour bool
	// A single tile; -1 for none.
	Tile int32
}

// DefaultDecodeOptions decodes everything in colour at 8 bits.
func DefaultDecodeOptions() DecodeOptions {
	return DecodeOptions{Bits: 8, Interleaved: true, Colour: true, Tile: -1}
}

// EncodeOptions says how to encode. Start from DefaultEncodeOptions.
type EncodeOptions struct {
	// Reversible coding of every bit.
	Lossless bool
	// Bits per pixel of each layer; nil for none.
	Rates []float64
	// Quality from 0 to 100; negative for none.
	Quality float64
	// Quality layers.
	Layers uint32
	// Wavelet levels; -1 for the default.
	Levels int32
	// Tile size; 0 for one tile.
	TileWidth, TileHeight uint32
	// Progression order 0 to 4 (LRCP, RLCP, RPCL, PCRL, CPRL); 255 for the default.
	Order uint8
	// HTJ2K block coding.
	HT bool
	// A profile name such as "cinema2k"; empty for none.
	Profile string
	// A JP2 file rather than a bare codestream.
	JP2 bool
	// Worker threads; 0 lets the library choose.
	Threads uint32
}

// DefaultEncodeOptions makes a lossy codestream of one layer.
func DefaultEncodeOptions() EncodeOptions {
	return EncodeOptions{Quality: -1, Layers: 1, Levels: -1, Order: 255}
}

// The library keeps its last error for each thread, so the call and the read of its error stay on one.
func check(call func() C.int32_t) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if code := call(); code != 0 {
		return &Error{int(code), C.GoString(C.pj_last_error())}
	}
	return nil
}

// Version is the library's version.
func Version() string { return C.GoString(C.pj_version()) }

// SetThreads sets the worker threads for later calls; 0 lets the library choose.
func SetThreads(threads uint32) { C.pj_set_threads(C.uint32_t(threads)) }

// Document is an open JPEG 2000 file. Close it when done.
type Document struct {
	h *C.pj_document
}

// Open opens a file held in memory. The library keeps its own copy.
func Open(data []byte) (*Document, error) {
	d := &Document{}
	err := check(func() C.int32_t {
		return C.pj_open_memory((*C.uint8_t)(unsafe.SliceData(data)), C.size_t(len(data)), &d.h)
	})
	if err != nil {
		return nil, err
	}
	return d, nil
}

// OpenPath opens a file on disk.
func OpenPath(path string) (*Document, error) {
	name := C.CString(path)
	defer C.free(unsafe.Pointer(name))
	d := &Document{}
	if err := check(func() C.int32_t { return C.pj_open_path(name, &d.h) }); err != nil {
		return nil, err
	}
	return d, nil
}

// Close closes the file.
func (d *Document) Close() {
	if d.h != nil {
		C.pj_close(d.h)
		d.h = nil
	}
}

var errClosed = errors.New("primejpeg: document is closed")

// Info tells what the file holds.
func (d *Document) Info() (Info, error) {
	if d.h == nil {
		return Info{}, errClosed
	}
	var i C.pj_info
	if err := check(func() C.int32_t { return C.pj_get_info(d.h, &i) }); err != nil {
		return Info{}, err
	}
	return Info{
		Width: uint32(i.width), Height: uint32(i.height), X0: uint32(i.x0), Y0: uint32(i.y0),
		Components: uint32(i.num_components), TileWidth: uint32(i.tile_width), TileHeight: uint32(i.tile_height),
		TilesAcross: uint32(i.tiles_across), TilesDown: uint32(i.tiles_down), Levels: uint32(i.levels),
		Layers: uint32(i.layers), Progression: uint8(i.progression), Reversible: bool(i.reversible),
		HT: bool(i.ht), JP2: bool(i.is_jp2), Rsiz: uint16(i.rsiz), TileParts: uint32(i.tile_parts),
		Codestreams: uint32(i.codestreams),
	}, nil
}

// Decode decodes what the options ask for; nil decodes the whole picture in colour.
func (d *Document) Decode(options *DecodeOptions) (*Image, error) {
	if d.h == nil {
		return nil, errClosed
	}
	o := DefaultDecodeOptions()
	if options != nil {
		o = *options
	}
	var c C.pj_decode_options
	C.pj_decode_options_default(&c)
	c.reduce = C.uint32_t(o.Reduce)
	c.max_layers = C.uint32_t(o.MaxLayers)
	c.region_x = C.uint32_t(o.RegionX)
	c.region_y = C.uint32_t(o.RegionY)
	c.region_width = C.uint32_t(o.RegionWidth)
	c.region_height = C.uint32_t(o.RegionHeight)
	c.bits = C.uint8_t(o.Bits)
	c.interleaved = C.bool(o.Interleaved)
	c.colour = C.bool(o.Colour)
	c.tile = C.int32_t(o.Tile)
	var pin runtime.Pinner
	defer pin.Unpin()
	if len(o.Components) > 0 {
		pin.Pin(&o.Components[0])
		c.components = (*C.uint32_t)(&o.Components[0])
		c.num_components = C.uint32_t(len(o.Components))
	}
	var image C.pj_image
	var size C.size_t
	if err := check(func() C.int32_t { return C.pj_decode_size(d.h, &c, &image, &size) }); err != nil {
		return nil, err
	}
	samples := make([]byte, int(size))
	err := check(func() C.int32_t {
		return C.pj_decode(d.h, &c, (*C.uint8_t)(unsafe.SliceData(samples)), size, &image)
	})
	if err != nil {
		return nil, err
	}
	return &Image{int(image.width), int(image.height), int(image.channels), int(image.bits), samples}, nil
}

// Encode encodes channels of width by height samples of 8 or 16 bits (little-endian), of which
// precision are used (0 for all). Nil options make a lossy codestream of one layer.
func Encode(samples []byte, width, height, components uint32, bits, precision uint8, signed, interleaved bool,
	options *EncodeOptions) ([]byte, error) {
	o := DefaultEncodeOptions()
	if options != nil {
		o = *options
	}
	var c C.pj_encode_options
	C.pj_encode_options_default(&c)
	c.lossless = C.bool(o.Lossless)
	c.quality = C.double(o.Quality)
	c.layers = C.uint32_t(o.Layers)
	c.levels = C.int32_t(o.Levels)
	c.tile_width = C.uint32_t(o.TileWidth)
	c.tile_height = C.uint32_t(o.TileHeight)
	c.order = C.uint8_t(o.Order)
	c.ht = C.bool(o.HT)
	c.jp2 = C.bool(o.JP2)
	c.threads = C.uint32_t(o.Threads)
	var pin runtime.Pinner
	defer pin.Unpin()
	if len(o.Rates) > 0 {
		pin.Pin(&o.Rates[0])
		c.rates = (*C.double)(&o.Rates[0])
		c.num_rates = C.uint32_t(len(o.Rates))
	}
	if o.Profile != "" {
		c.profile = C.CString(o.Profile)
		defer C.free(unsafe.Pointer(c.profile))
	}
	var out *C.uint8_t
	var n C.size_t
	err := check(func() C.int32_t {
		return C.pj_encode((*C.uint8_t)(unsafe.SliceData(samples)), C.size_t(len(samples)), C.uint32_t(width),
			C.uint32_t(height), C.uint32_t(components), C.uint8_t(bits), C.uint8_t(precision), C.bool(signed),
			C.bool(interleaved), &c, &out, &n)
	})
	if err != nil {
		return nil, err
	}
	defer C.pj_buffer_free(out, n)
	return C.GoBytes(unsafe.Pointer(out), C.int(n)), nil
}
