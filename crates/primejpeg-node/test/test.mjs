import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { test } from 'node:test'

const pj = createRequire(import.meta.url)('../index.js')

const W = 61
const H = 40
const pixels = new Uint8Array(W * H * 3)
for (let i = 0; i < W * H; i++) {
  const x = i % W
  const y = Math.floor(i / W)
  pixels.set([x * 4, y * 6, (x ^ y) * 5], i * 3)
}

test('lossless round trip, info, regions and 16-bit planar output', async () => {
  const file = await pj.encode(pixels, { width: W, height: H, components: 3 }, { lossless: true, tiles: [32, 32], order: 'RPCL', jp2: true })
  assert.ok(Buffer.isBuffer(file))
  const info = pj.info(file)
  assert.equal(info.format, 'jp2')
  assert.deepEqual([info.width, info.height, info.components.length, info.tilesAcross, info.progression], [W, H, 3, 2, 'RPCL'])
  assert.ok(info.reversible)

  const img = await pj.decode(file)
  assert.deepEqual([img.width, img.height, img.channels, img.bits], [W, H, 3, 8])
  assert.deepEqual(new Uint8Array(img.data), pixels)

  const wide = await pj.decode(file, { bits: 16, interleaved: false, components: [2] })
  assert.ok(wide.data instanceof Uint16Array)
  assert.equal(wide.data[5], pixels[5 * 3 + 2])

  const part = await pj.decodeRegion(file, { x: 20, y: 10, width: 30, height: 20 }, { components: [0] })
  assert.deepEqual([part.width, part.height], [30, 20])
  assert.equal(part.data[3 * 30 + 4], pixels[((10 + 3) * W + 20 + 4) * 3])

  const small = await pj.decode(file, { reduce: 1, colour: true })
  assert.deepEqual([small.width, small.height, small.channels], [31, 20, 4])
})

test('quality layers refine the image', async () => {
  const file = await pj.encode(pixels, { width: W, height: H, components: 3 }, { rates: [0.5, 1.5, 4], ht: false })
  assert.equal(pj.info(file).layers, 3)
  const error = async (layers) => {
    const { data } = await pj.decode(file, { layers })
    let e = 0
    for (let i = 0; i < data.length; i++) e += Math.abs(data[i] - pixels[i])
    return e
  }
  const [a, b, c] = [await error(1), await error(2), await error(3)]
  assert.ok(a > b && b > c, `${a} ${b} ${c}`)
})



test('errors reject', async () => {
  assert.throws(() => pj.info(Buffer.from('not a jpeg 2000 file')))
  await assert.rejects(pj.decode(Buffer.from('nope')))
})

const sample = new URL('../../../tests/conformance/input/conformance/file1.jp2', import.meta.url)
test('conformance file decodes in colour', { skip: !existsSync(sample) }, async () => {
  const data = readFileSync(sample)
  const img = await pj.decode(data, { colour: true, reduce: 1 })
  assert.deepEqual([img.width, img.height, img.channels], [384, 256, 4])
})
