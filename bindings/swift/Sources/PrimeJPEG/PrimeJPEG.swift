import CPrimeJPEG

/// A failure the library reported, with its code and message.
public struct PrimeJPEGError: Error, CustomStringConvertible {
    public let code: Int32
    public let message: String
    public var description: String { message }
}

private func check(_ code: Int32) throws {
    if code != 0 { throw PrimeJPEGError(code: code, message: String(cString: pj_last_error())) }
}

/// What a file holds.
public struct Info {
    public let width, height, x0, y0, components: UInt32
    public let tileWidth, tileHeight, tilesAcross, tilesDown, levels, layers: UInt32
    public let progression: UInt8
    public let reversible, ht, jp2: Bool
    public let rsiz: UInt16
    public let tileParts, codestreams: UInt32
}

/// Decoded samples: channels of 8 or 16 bits (little-endian).
public struct Image {
    public let width, height, channels, bits: Int
    public let samples: [UInt8]
}

/// What part of a file to decode and how; the defaults decode everything in colour at 8 bits.
public struct DecodeOptions {
    /// Halvings of the resolution.
    public var reduce: UInt32 = 0
    /// Quality layers read; 0 for all.
    public var maxLayers: UInt32 = 0
    /// Region on the full-resolution grid; zero width for the whole picture.
    public var regionX: UInt32 = 0, regionY: UInt32 = 0, regionWidth: UInt32 = 0, regionHeight: UInt32 = 0
    /// Components decoded; empty for all.
    public var components: [UInt32] = []
    /// Bits a sample, 8 or 16.
    public var bits: UInt8 = 8
    /// Channels interleaved a pixel at a time rather than plane after plane.
    public var interleaved = true
    /// Colour converted to sRGB as RGBA (or grey and alpha); false gives the components as coded.
    public var colour = true
    /// A single tile; -1 for none.
    public var tile: Int32 = -1

    public init() {}
}

/// How to encode; the defaults make a lossy codestream of one layer.
public struct EncodeOptions {
    /// Reversible coding of every bit.
    public var lossless = false
    /// Bits per pixel of each layer; empty for none.
    public var rates: [Double] = []
    /// Quality from 0 to 100; negative for none.
    public var quality: Double = -1
    /// Quality layers.
    public var layers: UInt32 = 1
    /// Wavelet levels; -1 for the default.
    public var levels: Int32 = -1
    /// Tile size; 0 for one tile.
    public var tileWidth: UInt32 = 0, tileHeight: UInt32 = 0
    /// Progression order 0 to 4 (LRCP, RLCP, RPCL, PCRL, CPRL); 255 for the default.
    public var order: UInt8 = 255
    /// HTJ2K block coding.
    public var ht = false
    /// A profile name such as "cinema2k"; nil for none.
    public var profile: String?
    /// A JP2 file rather than a bare codestream.
    public var jp2 = false
    /// Worker threads; 0 lets the library choose.
    public var threads: UInt32 = 0

    public init() {}
}

/// An open JPEG 2000 file, closed when the last reference goes.
public final class Document {
    private let handle: OpaquePointer

    /// The library's version.
    public static var version: String { String(cString: pj_version()) }

    /// Worker threads for later calls; 0 lets the library choose.
    public static func setThreads(_ threads: UInt32) { pj_set_threads(threads) }

    /// Opens a file held in memory. The library keeps its own copy.
    public init(data: [UInt8]) throws {
        var h: OpaquePointer?
        try check(pj_open_memory(data, data.count, &h))
        handle = h!
    }

    /// Opens a file on disk.
    public init(path: String) throws {
        var h: OpaquePointer?
        try check(pj_open_path(path, &h))
        handle = h!
    }

    deinit { pj_close(handle) }

    /// What the file holds.
    public func info() throws -> Info {
        var i = pj_info()
        try check(pj_get_info(handle, &i))
        return Info(
            width: i.width, height: i.height, x0: i.x0, y0: i.y0, components: i.num_components,
            tileWidth: i.tile_width, tileHeight: i.tile_height, tilesAcross: i.tiles_across,
            tilesDown: i.tiles_down, levels: i.levels, layers: i.layers, progression: i.progression,
            reversible: i.reversible, ht: i.ht, jp2: i.is_jp2, rsiz: i.rsiz, tileParts: i.tile_parts,
            codestreams: i.codestreams)
    }

    /// Decodes what the options ask for; the whole picture in colour without them.
    public func decode(_ o: DecodeOptions = DecodeOptions()) throws -> Image {
        var d = pj_decode_options()
        pj_decode_options_default(&d)
        d.reduce = o.reduce
        d.max_layers = o.maxLayers
        d.region_x = o.regionX
        d.region_y = o.regionY
        d.region_width = o.regionWidth
        d.region_height = o.regionHeight
        d.bits = o.bits
        d.interleaved = o.interleaved
        d.colour = o.colour
        d.tile = o.tile
        return try o.components.withUnsafeBufferPointer { c in
            d.components = c.isEmpty ? nil : c.baseAddress
            d.num_components = UInt32(c.count)
            var image = pj_image()
            var size = 0
            try check(pj_decode_size(handle, &d, &image, &size))
            var samples = [UInt8](repeating: 0, count: size)
            try check(pj_decode(handle, &d, &samples, size, &image))
            return Image(
                width: Int(image.width), height: Int(image.height), channels: Int(image.channels),
                bits: Int(image.bits), samples: samples)
        }
    }

    /// Encodes channels of `width` by `height` samples of 8 or 16 bits (little-endian), of which
    /// `precision` are used (0 for all).
    public static func encode(
        _ samples: [UInt8], width: UInt32, height: UInt32, components: UInt32, bits: UInt8 = 8,
        precision: UInt8 = 0, signed: Bool = false, interleaved: Bool = true,
        options o: EncodeOptions = EncodeOptions()
    ) throws -> [UInt8] {
        var e = pj_encode_options()
        pj_encode_options_default(&e)
        e.lossless = o.lossless
        e.quality = o.quality
        e.layers = o.layers
        e.levels = o.levels
        e.tile_width = o.tileWidth
        e.tile_height = o.tileHeight
        e.order = o.order
        e.ht = o.ht
        e.jp2 = o.jp2
        e.threads = o.threads
        return try o.rates.withUnsafeBufferPointer { r in
            e.rates = r.isEmpty ? nil : r.baseAddress
            e.num_rates = UInt32(r.count)
            func run(_ profile: UnsafePointer<CChar>?) throws -> [UInt8] {
                e.profile = profile
                var out: UnsafeMutablePointer<UInt8>?
                var len = 0
                try check(
                    pj_encode(
                        samples, samples.count, width, height, components, bits, precision, signed,
                        interleaved, &e, &out, &len))
                defer { pj_buffer_free(out, len) }
                return Array(UnsafeBufferPointer(start: out, count: len))
            }
            if let p = o.profile { return try p.withCString(run) }
            return try run(nil)
        }
    }
}
