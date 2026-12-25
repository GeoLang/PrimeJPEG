# PrimeJPEG for WebAssembly

The fastest open-source JPEG 2000 codec, with HTJ2K decoding, built for the browser. Written in Rust, released under AGPL 3.0, with parts under Apache 2.0.

```sh
npm install primejpeg-wasm
```

```js
import init, { Decoder, encode } from 'primejpeg-wasm'

await init()
const decoder = new Decoder(new Uint8Array(await file.arrayBuffer()))
const info = decoder.info()
const image = decoder.decode({ reduce: 1 })   // image.data holds the samples
```

## Threads

```js
import init, { Decoder, initThreads } from 'primejpeg-wasm'

await init()
const threads = await initThreads()   // how many are in use; 1 where threads cannot run
```

`initThreads(count)` starts a pool of web workers for decoding, one per core unless `count` says otherwise, and resolves to the number in use. Threads need shared memory, which browsers give only to a [cross-origin isolated](https://developer.mozilla.org/en-US/docs/Web/API/Window/crossOriginIsolated) page (one served with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`), and a caller that is allowed to wait for them, which means a worker, not the page's own thread. Anywhere else it resolves to 1 and everything runs on the calling thread, as it does when `initThreads` is never called. The pixels are the same either way. Encoding runs on one thread.

The package holds two builds, one with threads and one without, and `init()` loads the one the page can run, so a page that is not isolated never loads shared memory at all.

`Decoder` also has `metadata()` and `edit(changes)`, which change a file's metadata boxes without moving anything else. `encode(samples, layout, options)` returns the encoded bytes.

Source, benchmarks and the other bindings: <https://github.com/alam00000/PrimeJPEG>
