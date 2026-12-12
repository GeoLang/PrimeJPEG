package com.primejpeg;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/** Encodes a gradient losslessly, reads it back and checks every sample; then describes a file. */
public final class Example {
    public static void main(String[] args) throws Exception {
        int w = 64, h = 48;
        byte[] rgb = new byte[w * h * 3];
        for (int i = 0; i < rgb.length; i++) {
            rgb[i] = (byte) (i * 7);
        }
        PrimeJpeg.EncodeOptions eo = new PrimeJpeg.EncodeOptions();
        eo.lossless = true;
        eo.jp2 = true;
        byte[] file = PrimeJpeg.encode(rgb, w, h, 3, 8, 0, false, true, eo);
        try (PrimeJpeg.Document doc = PrimeJpeg.Document.open(file)) {
            PrimeJpeg.Info info = doc.info();
            PrimeJpeg.DecodeOptions raw = new PrimeJpeg.DecodeOptions();
            raw.colour = false;
            PrimeJpeg.Image back = doc.decode(raw);
            boolean same = Arrays.equals(back.samples(), rgb);
            System.out.printf("primejpeg %s: %dx%d, %d components, lossless round trip %s%n",
                    PrimeJpeg.version(), info.width(), info.height(), info.components(), same ? "exact" : "DIFFERS");
            if (!same) {
                System.exit(1);
            }
        }
        if (args.length > 0) {
            try (PrimeJpeg.Document doc = PrimeJpeg.Document.open(Path.of(args[0]))) {
                PrimeJpeg.DecodeOptions o = new PrimeJpeg.DecodeOptions();
                o.reduce = 1;
                PrimeJpeg.Image img = doc.decode(o);
                System.out.printf("%s at half size: %dx%d, %d channels%n", args[0], img.width(), img.height(), img.channels());
                if (args.length > 1) {
                    // Colour comes as RGBA; PPM keeps the RGB.
                    byte[] rgbOut = new byte[img.width() * img.height() * 3];
                    for (int i = 0, j = 0; j < rgbOut.length; i += img.channels(), j += 3) {
                        System.arraycopy(img.samples(), i, rgbOut, j, 3);
                    }
                    String head = "P6\n" + img.width() + " " + img.height() + "\n255\n";
                    Files.write(Path.of(args[1]), concat(head.getBytes(), rgbOut));
                }
            }
        }
        try {
            PrimeJpeg.Document.open(new byte[] {1, 2, 3});
            System.exit(1);
        } catch (PrimeJpeg.PrimeJpegException e) {
            System.out.println("junk refused: " + e.getMessage());
        }
    }

    private static byte[] concat(byte[] a, byte[] b) {
        byte[] out = Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }
}
