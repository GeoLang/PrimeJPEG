# PrimeJPEG for Node.js

The fastest open-source JPEG 2000 codec, with HTJ2K decoding. Written in Rust, released under AGPL 3.0, with parts under Apache 2.0.

```sh
npm install primejpeg
```

```js
import fs from 'node:fs'
import primejpeg from 'primejpeg'

const file = fs.readFileSync('picture.jp2')
const image = await primejpeg.decode(file)
const half = await primejpeg.decode(file, { reduce: 1 })

const bytes = await primejpeg.encode(image.data, { width: image.width, height: image.height, components: image.channels }, { lossless: true })
```

`info(data)` describes a file, `decode` and `decodeRegion` return a promise of an image (`width`, `height`, `channels`, `bits`, `data`), and `encode` a promise of a `Buffer`. TypeScript types are included.

Prebuilt for Linux (x64 and arm64, glibc 2.28 or newer), macOS (Intel and Apple silicon) and Windows (x64). Node.js 18 or newer.

Source, benchmarks and the other bindings: <https://github.com/alam00000/PrimeJPEG>
