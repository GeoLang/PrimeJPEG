// Decodes a JPEG 2000 file for the "try it" section, or first encodes the pixels of an ordinary
// picture; off the page's own thread, so the page stays live while the codec works.
import init, { Decoder, encode, initThreads } from 'primejpeg-wasm';

// Threads where the page is served so that it may have them; this thread alone where not.
const ready = init().then(() => initThreads());
// The longest side shown; a larger picture is decoded at a lower resolution.
const MAX = 4096;

onmessage = async ({ data: { bytes, rgb, width, height } }) => {
  try {
    const threads = await ready;
    let encodeMs;
    if (rgb) {
      const t = performance.now();
      bytes = encode(rgb, { width, height, components: 3 }, { lossless: true, jp2: true });
      encodeMs = performance.now() - t;
    }
    const decoder = new Decoder(bytes);
    const info = decoder.info();
    let reduce = 0;
    while (reduce < info.levels && Math.max(info.width, info.height) >> reduce > MAX) reduce++;
    const t = performance.now();
    const image = decoder.decode({ reduce, colour: true });
    const decodeMs = performance.now() - t;
    const pixels = image.data;
    const metadata = decoder.metadata().map((m) => m.type);
    postMessage(
      { info, metadata, threads, reduce, decodeMs, encodeMs, width: image.width, height: image.height, pixels, encoded: rgb && bytes },
      [pixels.buffer],
    );
  } catch (e) {
    postMessage({ error: e?.message ?? String(e) });
  }
};
