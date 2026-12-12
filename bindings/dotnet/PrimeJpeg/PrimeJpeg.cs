using System;
using System.Runtime.InteropServices;

namespace PrimeJpeg;

/// <summary>A failure the library reported, with its code and message.</summary>
public sealed class PrimeJpegException : Exception
{
    /// <summary>The library's error code.</summary>
    public int Code { get; }

    internal PrimeJpegException(int code, string message) : base(message) => Code = code;
}

/// <summary>What a file holds.</summary>
public readonly record struct Info(uint Width, uint Height, uint X0, uint Y0, uint Components,
    uint TileWidth, uint TileHeight, uint TilesAcross, uint TilesDown, uint Levels, uint Layers,
    byte Progression, bool Reversible, bool Ht, bool Jp2, ushort Rsiz, uint TileParts, uint Codestreams);

/// <summary>Decoded samples: channels of 8 or 16 bits (little-endian).</summary>
public sealed record Image(int Width, int Height, int Channels, int Bits, byte[] Samples);

/// <summary>What part of a file to decode and how; the defaults decode everything in colour at 8 bits.</summary>
public sealed class DecodeOptions
{
    /// <summary>Halvings of the resolution.</summary>
    public uint Reduce;
    /// <summary>Quality layers read; 0 for all.</summary>
    public uint MaxLayers;
    /// <summary>Region on the full-resolution grid; zero width for the whole picture.</summary>
    public uint RegionX, RegionY, RegionWidth, RegionHeight;
    /// <summary>Components decoded; null for all.</summary>
    public uint[]? Components;
    /// <summary>Bits a sample, 8 or 16.</summary>
    public byte Bits = 8;
    /// <summary>Channels interleaved a pixel at a time rather than plane after plane.</summary>
    public bool Interleaved = true;
    /// <summary>Colour converted to sRGB as RGBA (or grey and alpha); false gives the components as coded.</summary>
    public bool Colour = true;
    /// <summary>A single tile; -1 for none.</summary>
    public int Tile = -1;
}

/// <summary>How to encode; the defaults make a lossy codestream of one layer.</summary>
public sealed class EncodeOptions
{
    /// <summary>Reversible coding of every bit.</summary>
    public bool Lossless;
    /// <summary>Bits per pixel of each layer; null for none.</summary>
    public double[]? Rates;
    /// <summary>Quality from 0 to 100; negative for none.</summary>
    public double Quality = -1;
    /// <summary>Quality layers.</summary>
    public uint Layers = 1;
    /// <summary>Wavelet levels; -1 for the default.</summary>
    public int Levels = -1;
    /// <summary>Tile size; 0 for one tile.</summary>
    public uint TileWidth, TileHeight;
    /// <summary>Progression order 0 to 4 (LRCP, RLCP, RPCL, PCRL, CPRL); 255 for the default.</summary>
    public byte Order = 255;
    /// <summary>HTJ2K block coding.</summary>
    public bool Ht;
    /// <summary>A profile name such as "cinema2k"; null for none.</summary>
    public string? Profile;
    /// <summary>A JP2 file rather than a bare codestream.</summary>
    public bool Jp2;
    /// <summary>Worker threads; 0 lets the library choose.</summary>
    public uint Threads;
}

internal static unsafe class Native
{
    private const string Lib = "primejpeg_capi";

    [StructLayout(LayoutKind.Sequential)]
    internal struct PjInfo
    {
        public uint width, height, x0, y0, num_components, tile_width, tile_height, tiles_across, tiles_down, levels, layers;
        public byte progression, reversible, ht, is_jp2;
        public ushort rsiz;
        public uint tile_parts, codestreams;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct PjDecodeOptions
    {
        public uint reduce, max_layers, region_x, region_y, region_width, region_height;
        public uint* components;
        public uint num_components;
        public byte bits, interleaved, colour;
        public int tile;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct PjEncodeOptions
    {
        public byte lossless;
        public double* rates;
        public uint num_rates;
        public double quality;
        public uint layers;
        public int levels;
        public uint tile_width, tile_height;
        public byte order, ht;
        public byte* profile;
        public byte jp2;
        public uint threads;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct PjImage
    {
        public uint width, height, channels;
        public byte bits;
    }

    [DllImport(Lib)] internal static extern byte* pj_last_error();
    [DllImport(Lib)] internal static extern byte* pj_version();
    [DllImport(Lib)] internal static extern void pj_set_threads(uint threads);
    [DllImport(Lib)] internal static extern int pj_open_memory(byte* data, nuint len, IntPtr* doc);
    [DllImport(Lib)] internal static extern int pj_open_path(byte* path, IntPtr* doc);
    [DllImport(Lib)] internal static extern void pj_close(IntPtr doc);
    [DllImport(Lib)] internal static extern int pj_get_info(IntPtr doc, PjInfo* info);
    [DllImport(Lib)] internal static extern void pj_decode_options_default(PjDecodeOptions* o);
    [DllImport(Lib)] internal static extern void pj_encode_options_default(PjEncodeOptions* o);
    [DllImport(Lib)] internal static extern int pj_decode_size(IntPtr doc, PjDecodeOptions* o, PjImage* image, nuint* bytes);
    [DllImport(Lib)] internal static extern int pj_decode(IntPtr doc, PjDecodeOptions* o, byte* out_, nuint len, PjImage* image);
    [DllImport(Lib)] internal static extern int pj_encode(byte* samples, nuint len, uint width, uint height, uint components,
        byte bits, byte precision, byte isSigned, byte interleaved, PjEncodeOptions* o, byte** out_, nuint* outLen);
    [DllImport(Lib)] internal static extern void pj_buffer_free(byte* data, nuint len);

    internal static string Text(byte* s) => s == null ? "" : Marshal.PtrToStringUTF8((IntPtr)s) ?? "";

    internal static void Check(int code)
    {
        if (code != 0) throw new PrimeJpegException(code, Text(pj_last_error()));
    }
}

/// <summary>An open JPEG 2000 file. Dispose of it when done.</summary>
public sealed unsafe class Document : IDisposable
{
    private IntPtr handle;

    private Document(IntPtr h) => handle = h;

    /// <summary>The library's version.</summary>
    public static string Version => Native.Text(Native.pj_version());

    /// <summary>Worker threads for later calls; 0 lets the library choose.</summary>
    public static void SetThreads(uint threads) => Native.pj_set_threads(threads);

    /// <summary>Opens a file held in memory.</summary>
    public static Document Open(byte[] data)
    {
        IntPtr h;
        fixed (byte* p = data) Native.Check(Native.pj_open_memory(p, (nuint)data.Length, &h));
        return new Document(h);
    }

    /// <summary>Opens a file on disk.</summary>
    public static Document OpenPath(string path)
    {
        IntPtr h;
        var name = System.Text.Encoding.UTF8.GetBytes(path + "\0");
        fixed (byte* p = name) Native.Check(Native.pj_open_path(p, &h));
        return new Document(h);
    }

    private IntPtr Live => handle != IntPtr.Zero ? handle : throw new ObjectDisposedException(nameof(Document));

    /// <summary>What the file holds.</summary>
    public Info Info
    {
        get
        {
            Native.PjInfo i;
            Native.Check(Native.pj_get_info(Live, &i));
            return new Info(i.width, i.height, i.x0, i.y0, i.num_components, i.tile_width, i.tile_height,
                i.tiles_across, i.tiles_down, i.levels, i.layers, i.progression, i.reversible != 0,
                i.ht != 0, i.is_jp2 != 0, i.rsiz, i.tile_parts, i.codestreams);
        }
    }

    /// <summary>Decodes what the options ask for; the whole picture in colour without them.</summary>
    public Image Decode(DecodeOptions? options = null)
    {
        var o = options ?? new DecodeOptions();
        Native.PjDecodeOptions d;
        Native.pj_decode_options_default(&d);
        d.reduce = o.Reduce;
        d.max_layers = o.MaxLayers;
        d.region_x = o.RegionX;
        d.region_y = o.RegionY;
        d.region_width = o.RegionWidth;
        d.region_height = o.RegionHeight;
        d.bits = o.Bits;
        d.interleaved = (byte)(o.Interleaved ? 1 : 0);
        d.colour = (byte)(o.Colour ? 1 : 0);
        d.tile = o.Tile;
        var comps = o.Components ?? Array.Empty<uint>();
        fixed (uint* c = comps)
        {
            d.components = comps.Length > 0 ? c : null;
            d.num_components = (uint)comps.Length;
            Native.PjImage image;
            nuint size;
            Native.Check(Native.pj_decode_size(Live, &d, &image, &size));
            var samples = new byte[(int)size];
            fixed (byte* s = samples) Native.Check(Native.pj_decode(Live, &d, s, size, &image));
            return new Image((int)image.width, (int)image.height, (int)image.channels, image.bits, samples);
        }
    }

    /// <summary>
    /// Encodes channels of width by height samples of 8 or 16 bits (little-endian), of which
    /// precision are used (0 for all).
    /// </summary>
    public static byte[] Encode(byte[] samples, uint width, uint height, uint components, byte bits,
        byte precision, bool isSigned, bool interleaved, EncodeOptions? options = null)
    {
        var o = options ?? new EncodeOptions();
        Native.PjEncodeOptions e;
        Native.pj_encode_options_default(&e);
        e.lossless = (byte)(o.Lossless ? 1 : 0);
        e.quality = o.Quality;
        e.layers = o.Layers;
        e.levels = o.Levels;
        e.tile_width = o.TileWidth;
        e.tile_height = o.TileHeight;
        e.order = o.Order;
        e.ht = (byte)(o.Ht ? 1 : 0);
        e.jp2 = (byte)(o.Jp2 ? 1 : 0);
        e.threads = o.Threads;
        var rates = o.Rates ?? Array.Empty<double>();
        var profile = o.Profile is null ? null : System.Text.Encoding.UTF8.GetBytes(o.Profile + "\0");
        fixed (double* r = rates)
        fixed (byte* p = profile)
        fixed (byte* s = samples)
        {
            e.rates = rates.Length > 0 ? r : null;
            e.num_rates = (uint)rates.Length;
            e.profile = p;
            byte* outp;
            nuint len;
            Native.Check(Native.pj_encode(s, (nuint)samples.Length, width, height, components, bits, precision,
                (byte)(isSigned ? 1 : 0), (byte)(interleaved ? 1 : 0), &e, &outp, &len));
            var bytes = new byte[(int)len];
            Marshal.Copy((IntPtr)outp, bytes, 0, (int)len);
            Native.pj_buffer_free(outp, len);
            return bytes;
        }
    }

    /// <summary>Closes the file.</summary>
    public void Dispose()
    {
        if (handle != IntPtr.Zero)
        {
            Native.pj_close(handle);
            handle = IntPtr.Zero;
        }
    }
}
