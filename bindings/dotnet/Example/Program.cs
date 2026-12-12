using System;
using System.Linq;
using PrimeJpeg;

// Encodes a gradient losslessly, reads it back and checks every sample; then decodes a file at half size.
const int w = 64, h = 48;
var rgb = Enumerable.Range(0, w * h * 3).Select(i => (byte)(i * 7)).ToArray();
var file = Document.Encode(rgb, w, h, 3, 8, 0, false, true, new EncodeOptions { Lossless = true, Jp2 = true });
using (var doc = Document.Open(file))
{
    var back = doc.Decode(new DecodeOptions { Colour = false });
    var same = back.Samples.SequenceEqual(rgb);
    Console.WriteLine($"primejpeg {Document.Version}: {doc.Info.Width}x{doc.Info.Height}, lossless round trip {(same ? "exact" : "DIFFERS")}");
    if (!same) return 1;
}
if (args.Length > 0)
{
    using var doc = Document.OpenPath(args[0]);
    var img = doc.Decode(new DecodeOptions { Reduce = 1 });
    Console.WriteLine($"{args[0]} at half size: {img.Width}x{img.Height}, {img.Channels} channels");
    if (args.Length > 1)
    {
        var rgbOut = new byte[img.Width * img.Height * 3];
        for (int i = 0, j = 0; j < rgbOut.Length; i += img.Channels, j += 3) Array.Copy(img.Samples, i, rgbOut, j, 3);
        var head = System.Text.Encoding.ASCII.GetBytes($"P6\n{img.Width} {img.Height}\n255\n");
        System.IO.File.WriteAllBytes(args[1], head.Concat(rgbOut).ToArray());
    }
}
try
{
    Document.Open(new byte[] { 1, 2, 3 });
    return 1;
}
catch (PrimeJpegException e)
{
    Console.WriteLine($"junk refused: {e.Message}");
}
return 0;
