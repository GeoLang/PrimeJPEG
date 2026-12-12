'use strict'
const { join } = require('node:path')

const native = { exports: {} }
process.dlopen(native, process.env.PRIMEJPEG_NODE_BINARY || join(__dirname, 'primejpeg.node'))
module.exports = native.exports
