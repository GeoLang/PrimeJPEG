import { execFileSync } from 'node:child_process'
import { copyFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
execFileSync('cargo', ['build', '--release', '-p', 'primejpeg-node'], { cwd: here, stdio: 'inherit' })
const name = { darwin: 'libprimejpeg_node.dylib', win32: 'primejpeg_node.dll' }[process.platform] ?? 'libprimejpeg_node.so'
copyFileSync(join(here, '../../target/release', name), join(here, 'primejpeg.node'))
