# PrimeJPEG for WebAssembly

The fastest open-source JPEG 2000 codec, with HTJ2K decoding, built for the browser. Written in Rust, released under MIT or Apache 2.0.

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

`Decoder` also has `metadata()` and `edit(changes)`, which change a file's metadata boxes without moving anything else. `encode(samples, layout, options)` returns the encoded bytes.

Source, benchmarks and the other bindings: <https://github.com/alam00000/PrimeJPEG>
