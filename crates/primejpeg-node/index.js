'use strict'
const { existsSync } = require('node:fs')
const { join } = require('node:path')

// The published package carries a build for every platform in prebuilds; `npm run build` in a
// clone leaves primejpeg.node here instead.
const prebuilt = join(__dirname, 'prebuilds', `${process.platform}-${process.arch}.node`)
const native = { exports: {} }
process.dlopen(
  native,
  process.env.PRIMEJPEG_NODE_BINARY || (existsSync(prebuilt) ? prebuilt : join(__dirname, 'primejpeg.node')),
)
module.exports = native.exports
