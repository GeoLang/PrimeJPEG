package com.primejpeg;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BOOLEAN;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_DOUBLE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static java.lang.foreign.ValueLayout.JAVA_SHORT;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

/**
 * PrimeJPEG for Java, through its C library and the foreign function interface of Java 22 and
 * later: open JPEG 2000 files, describe them, decode views of them and encode pictures.
 *
 * <p>The library is found by the {@code primejpeg.library} system property, a path, or else by
 * the system's search for {@code primejpeg_capi}.
 */
public final class PrimeJpeg {
    private PrimeJpeg() {}

    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LIB = lookup();

    private static SymbolLookup lookup() {
        String path = System.getProperty("primejpeg.library");
        if (path != null) {
            return SymbolLookup.libraryLookup(Path.of(path), Arena.global());
        }
        return SymbolLookup.libraryLookup(System.mapLibraryName("primejpeg_capi"), Arena.global());
    }

    private static MethodHandle fn(String name, FunctionDescriptor d) {
        return LINKER.downcallHandle(LIB.find(name).orElseThrow(() -> new UnsatisfiedLinkError(name)), d);
    }

    private static final MethodHandle LAST_ERROR = fn("pj_last_error", FunctionDescriptor.of(ADDRESS));
    private static final MethodHandle VERSION = fn("pj_version", FunctionDescriptor.of(ADDRESS));
    private static final MethodHandle SET_THREADS = fn("pj_set_threads", FunctionDescriptor.ofVoid(JAVA_INT));
    private static final MethodHandle OPEN_MEMORY =
            fn("pj_open_memory", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS));
    private static final MethodHandle OPEN_PATH = fn("pj_open_path", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle CLOSE = fn("pj_close", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle INFO = fn("pj_get_info", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle COMPONENT =
            fn("pj_get_component", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS));
    private static final MethodHandle DECODE_DEFAULTS = fn("pj_decode_options_default", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle ENCODE_DEFAULTS = fn("pj_encode_options_default", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle DECODE_SIZE =
            fn("pj_decode_size", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle DECODE =
            fn("pj_decode", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
    private static final MethodHandle ENCODE = fn("pj_encode", FunctionDescriptor.of(JAVA_INT,
            ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_BYTE, JAVA_BYTE, JAVA_BOOLEAN,
            JAVA_BOOLEAN, ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle FREE = fn("pj_buffer_free", FunctionDescriptor.ofVoid(ADDRESS, JAVA_LONG));

    /** A failure the library reported, with its code and message. */
    public static final class PrimeJpegException extends RuntimeException {
        /** The library's error code. */
        public final int code;

        PrimeJpegException(int code, String message) {
            super(message);
            this.code = code;
        }
    }

    private static void check(int code) {
        if (code != 0) {
            throw new PrimeJpegException(code, lastError());
        }
    }

    private static <T> T call(ThrowingSupplier<T> f) {
        try {
            return f.get();
        } catch (PrimeJpegException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }

    @FunctionalInterface
    private interface ThrowingSupplier<T> {
        T get() throws Throwable;
    }

    /** The message of the last failure on this thread. */
    public static String lastError() {
        return call(() -> ((MemorySegment) LAST_ERROR.invokeExact()).reinterpret(4096).getString(0));
    }

    /** The library's version. */
    public static String version() {
        return call(() -> ((MemorySegment) VERSION.invokeExact()).reinterpret(256).getString(0));
    }

    /** Worker threads for later calls; 0 lets the library choose. */
    public static void setThreads(int threads) {
        call(() -> {
            SET_THREADS.invokeExact(threads);
            return null;
        });
    }

    /** What a file holds. */
    public record Info(int width, int height, int x0, int y0, int components, int tileWidth,
            int tileHeight, int tilesAcross, int tilesDown, int levels, int layers, int progression,
            boolean reversible, boolean ht, boolean jp2, int rsiz, int tileParts, int codestreams) {}

    /** One component's size, depth and sub-sampling. */
    public record Component(int width, int height, int precision, boolean signed, int dx, int dy) {}

    /** Decoded samples: {@code channels} of {@code bits} bits (8 or 16, little-endian). */
    public record Image(int width, int height, int channels, int bits, byte[] samples) {}

    /** What part of a file to decode and how; the defaults decode everything at 8 bits. */
    public static final class DecodeOptions {
        /** Halvings of the resolution. */
        public int reduce;
        /** Quality layers read; 0 for all. */
        public int maxLayers;
        /** Region on the full-resolution grid; zero width for the whole picture. */
        public int regionX, regionY, regionWidth, regionHeight;
        /** Components decoded; null for all. */
        public int[] components;
        /** Bits a sample, 8 or 16. */
        public int bits = 8;
        /** Channels interleaved a pixel at a time rather than plane after plane. */
        public boolean interleaved = true;
        /** Colour converted to sRGB with palettes and channels applied, as RGBA or grey and alpha;
         *  false gives the components as coded. */
        public boolean colour = true;
        /** A single tile; -1 for none. */
        public int tile = -1;
    }

    /** How to encode; the defaults make a lossy codestream of one layer. */
    public static final class EncodeOptions {
        /** Reversible coding of every bit. */
        public boolean lossless;
        /** Bits per pixel of each layer; null for none. */
        public double[] rates;
        /** Quality from 0 to 100; negative for none. */
        public double quality = -1;
        /** Quality layers. */
        public int layers = 1;
        /** Wavelet levels; -1 for the default. */
        public int levels = -1;
        /** Tile size; 0 for one tile. */
        public int tileWidth, tileHeight;
        /** Progression order 0 to 4 (LRCP, RLCP, RPCL, PCRL, CPRL); 255 for the default. */
        public int order = 255;
        /** HTJ2K block coding. */
        public boolean ht;
        /** A profile name such as {@code cinema2k}; null for none. */
        public String profile;
        /** A JP2 file rather than a bare codestream. */
        public boolean jp2;
        /** Worker threads; 0 lets the library choose. */
        public int threads;
    }

    /** An open file; close it, or use it in try-with-resources. */
    public static final class Document implements AutoCloseable {
        private MemorySegment handle;
        private final Arena arena;

        private Document(MemorySegment handle, Arena arena) {
            this.handle = handle;
            this.arena = arena;
        }

        /** Opens a file held in memory. */
        public static Document open(byte[] data) {
            Arena arena = Arena.ofShared();
            MemorySegment bytes = arena.allocate(Math.max(1, data.length));
            MemorySegment.copy(data, 0, bytes, JAVA_BYTE, 0, data.length);
            return open(arena, out -> (int) OPEN_MEMORY.invokeExact(bytes, (long) data.length, out));
        }

        /** Opens a file on disk. */
        public static Document open(Path path) {
            Arena arena = Arena.ofShared();
            MemorySegment name = arena.allocateFrom(path.toString());
            return open(arena, out -> (int) OPEN_PATH.invokeExact(name, out));
        }

        @FunctionalInterface
        private interface Opener {
            int open(MemorySegment out) throws Throwable;
        }

        private static Document open(Arena arena, Opener opener) {
            try {
                MemorySegment out = arena.allocate(ADDRESS);
                check(call(() -> opener.open(out)));
                return new Document(out.get(ADDRESS, 0), arena);
            } catch (RuntimeException e) {
                arena.close();
                throw e;
            }
        }

        private MemorySegment live() {
            if (handle == null) {
                throw new IllegalStateException("document is closed");
            }
            return handle;
        }

        /** What the file holds. */
        public Info info() {
            try (Arena a = Arena.ofConfined()) {
                MemorySegment s = a.allocate(60);
                check(call(() -> (int) INFO.invokeExact(live(), s)));
                IntReader r = i -> s.get(JAVA_INT, i);
                return new Info(r.at(0), r.at(4), r.at(8), r.at(12), r.at(16), r.at(20), r.at(24),
                        r.at(28), r.at(32), r.at(36), r.at(40), s.get(JAVA_BYTE, 44) & 0xFF,
                        s.get(JAVA_BOOLEAN, 45), s.get(JAVA_BOOLEAN, 46), s.get(JAVA_BOOLEAN, 47),
                        s.get(JAVA_SHORT, 48) & 0xFFFF, r.at(52), r.at(56));
            }
        }

        @FunctionalInterface
        private interface IntReader {
            int at(long offset);
        }

        /** Component {@code index}. */
        public Component component(int index) {
            try (Arena a = Arena.ofConfined()) {
                MemorySegment s = a.allocate(12);
                check(call(() -> (int) COMPONENT.invokeExact(live(), index, s)));
                return new Component(s.get(JAVA_INT, 0), s.get(JAVA_INT, 4), s.get(JAVA_BYTE, 8) & 0xFF,
                        s.get(JAVA_BOOLEAN, 9), s.get(JAVA_BYTE, 10) & 0xFF, s.get(JAVA_BYTE, 11) & 0xFF);
            }
        }

        /** Decodes what {@code o} asks for. */
        public Image decode(DecodeOptions o) {
            try (Arena a = Arena.ofConfined()) {
                MemorySegment opts = a.allocate(48, 8);
                call(() -> {
                    DECODE_DEFAULTS.invokeExact(opts);
                    return null;
                });
                opts.set(JAVA_INT, 0, o.reduce);
                opts.set(JAVA_INT, 4, o.maxLayers);
                opts.set(JAVA_INT, 8, o.regionX);
                opts.set(JAVA_INT, 12, o.regionY);
                opts.set(JAVA_INT, 16, o.regionWidth);
                opts.set(JAVA_INT, 20, o.regionHeight);
                if (o.components != null) {
                    opts.set(ADDRESS, 24, a.allocateFrom(JAVA_INT, o.components));
                    opts.set(JAVA_INT, 32, o.components.length);
                }
                opts.set(JAVA_BYTE, 36, (byte) o.bits);
                opts.set(JAVA_BOOLEAN, 37, o.interleaved);
                opts.set(JAVA_BOOLEAN, 38, o.colour);
                opts.set(JAVA_INT, 40, o.tile);
                MemorySegment image = a.allocate(16);
                MemorySegment size = a.allocate(JAVA_LONG);
                check(call(() -> (int) DECODE_SIZE.invokeExact(live(), opts, image, size)));
                long n = size.get(JAVA_LONG, 0);
                MemorySegment out = a.allocate(Math.max(1, n));
                check(call(() -> (int) DECODE.invokeExact(live(), opts, out, n, image)));
                return new Image(image.get(JAVA_INT, 0), image.get(JAVA_INT, 4), image.get(JAVA_INT, 8),
                        image.get(JAVA_BYTE, 12) & 0xFF, out.asSlice(0, n).toArray(JAVA_BYTE));
            }
        }

        /** Decodes the whole picture in colour at 8 bits. */
        public Image decode() {
            return decode(new DecodeOptions());
        }

        @Override
        public void close() {
            if (handle != null) {
                MemorySegment h = handle;
                handle = null;
                call(() -> {
                    CLOSE.invokeExact(h);
                    return null;
                });
                arena.close();
            }
        }
    }

    /**
     * Encodes {@code components} channels of {@code width} by {@code height} samples of {@code bits}
     * bits (8 or 16, little-endian), of which {@code precision} are used (0 for all).
     */
    public static byte[] encode(byte[] samples, int width, int height, int components, int bits,
            int precision, boolean signed, boolean interleaved, EncodeOptions o) {
        try (Arena a = Arena.ofConfined()) {
            MemorySegment data = a.allocate(Math.max(1, samples.length));
            MemorySegment.copy(samples, 0, data, JAVA_BYTE, 0, samples.length);
            MemorySegment opts = a.allocate(72, 8);
            call(() -> {
                ENCODE_DEFAULTS.invokeExact(opts);
                return null;
            });
            opts.set(JAVA_BOOLEAN, 0, o.lossless);
            if (o.rates != null) {
                opts.set(ADDRESS, 8, a.allocateFrom(JAVA_DOUBLE, o.rates));
                opts.set(JAVA_INT, 16, o.rates.length);
            }
            opts.set(JAVA_DOUBLE, 24, o.quality);
            opts.set(JAVA_INT, 32, o.layers);
            opts.set(JAVA_INT, 36, o.levels);
            opts.set(JAVA_INT, 40, o.tileWidth);
            opts.set(JAVA_INT, 44, o.tileHeight);
            opts.set(JAVA_BYTE, 48, (byte) o.order);
            opts.set(JAVA_BOOLEAN, 49, o.ht);
            if (o.profile != null) {
                opts.set(ADDRESS, 56, a.allocateFrom(o.profile));
            }
            opts.set(JAVA_BOOLEAN, 64, o.jp2);
            opts.set(JAVA_INT, 68, o.threads);
            MemorySegment out = a.allocate(ADDRESS);
            MemorySegment len = a.allocate(JAVA_LONG);
            check(call(() -> (int) ENCODE.invokeExact(data, (long) samples.length, width, height,
                    components, (byte) bits, (byte) precision, signed, interleaved, opts, out, len)));
            long n = len.get(JAVA_LONG, 0);
            MemorySegment buf = out.get(ADDRESS, 0).reinterpret(n);
            byte[] bytes = buf.toArray(JAVA_BYTE);
            call(() -> {
                FREE.invokeExact(buf, n);
                return null;
            });
            return bytes;
        }
    }
}
