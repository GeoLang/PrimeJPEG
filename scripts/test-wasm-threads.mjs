// Runs the WebAssembly package built by build-wasm.sh in a real browser, in each of the places a
// page may call it from, and checks that every one decodes the same pixels: with threads in a
// worker of a cross-origin isolated page, and on the calling thread alone everywhere else.
//
//   node scripts/test-wasm-threads.mjs [browser]
//
// `browser` is a Chrome, Edge or Firefox binary (Chrome where it usually is, by default), or
// `none` to print the addresses and wait for any browser to be pointed at them.
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join } from 'node:path';

const root = join(import.meta.dirname, '..');
const dirs = [join(root, 'web/pkg'), join(root, 'tests/fixtures')];
const files = ['ojph-rgb-lossless.jph', 'opj-rgb-tiles.j2k', 'opj-rgb-lossy.jp2'];

const page = `<!doctype html><script type=module>
const q = new URLSearchParams(location.search);
const done = (r) => fetch('/report?' + q, { method: 'POST', body: JSON.stringify(r) });
if (q.get('where') === 'worker') {
  const w = new Worker('./run.js', { type: 'module' });
  w.onmessage = (e) => done(e.data);
  w.onerror = (e) => done({ error: e.message });
} else import('./run.js').then((m) => m.run()).then(done);
</script>`;

const run = `
const hash = (a) => { let h = 2166136261; for (const v of a) h = Math.imul(h ^ v, 16777619); return h >>> 0; };
export async function run() {
  try {
    const m = await import('./primejpeg_wasm.js');
    await m.default();
    // A picture large enough for the pool to share out, and exact through a lossless save.
    const side = 1024, rgb = new Uint8Array(side * side * 3);
    for (let i = 0, s = 1; i < rgb.length; i++) rgb[i] = (i % 97) + ((s = (s * 1103515245 + 12345) >>> 0) >>> 27);
    const saved = m.encode(rgb, { width: side, height: side, components: 3 }, { lossless: true, levels: 5 });
    // A file that will not decode has to say so, by throwing, on whichever thread it fails.
    const decode = (bytes) => { try { const d = new m.Decoder(bytes); const h = hash(d.decode({}).data); d.free(); return h; } catch (e) { return 'threw: ' + e.message; } };
    const inputs = [saved, saved.slice(0, saved.length >> 1), saved.slice(0, 40), new Uint8Array(64)];
    for (const f of ${JSON.stringify(files)}) inputs.push(new Uint8Array(await (await fetch('./' + f)).arrayBuffer()));
    const before = inputs.map(decode);
    const threads = await m.initThreads();
    const again = await m.initThreads(2);
    const after = [0, 1, 2].flatMap(() => inputs.map(decode));
    const threw = String(before[3]).startsWith('threw: ') && before[3].length > 7;
    return { threads, again, exact: before[0] === hash(rgb) && threw, before, after, cores: navigator.hardwareConcurrency };
  } catch (e) { return { error: String(e && e.stack || e) }; }
}
if (typeof WorkerGlobalScope !== 'undefined' && self.name !== 'primejpeg-pool') run().then((r) => postMessage(r));
`;

const types = { '.js': 'text/javascript', '.html': 'text/html', '.wasm': 'application/wasm' };
const reports = new Map();
let told = () => {};
const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  const [, mode, ...rest] = url.pathname.split('/');
  if (url.pathname === '/report') {
    let body = '';
    for await (const chunk of req) body += chunk;
    reports.set(url.search, JSON.parse(body));
    told();
    return res.end();
  }
  const name = rest.join('/');
  const head = { 'content-type': types[extname(name)] ?? 'application/octet-stream', 'cache-control': 'no-store' };
  if (mode === 'isolated') Object.assign(head, { 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp' });
  let body = { 't.html': page, 'run.js': run }[name];
  for (const dir of dirs) body ??= await readFile(join(dir, name)).catch(() => undefined);
  res.writeHead(body === undefined ? 404 : 200, head).end(body);
}).listen(0);
const port = await new Promise((r) => server.on('listening', () => r(server.address().port)));

const chrome = ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome'].find(existsSync);
const browser = process.argv[2] ?? chrome;
const launch = (url) => {
  if (browser === 'none') return console.log(url);
  const profile = mkdtempSync(join(tmpdir(), 'primejpeg-wasm-'));
  const args = /firefox/i.test(browser) ? ['--headless', '--no-remote', '--profile', profile, url] : ['--headless=new', '--no-sandbox', `--user-data-dir=${profile}`, url];
  return spawn(browser, args, { stdio: 'ignore' });
};

let failed = false, pixels;
for (const [mode, where] of [['isolated', 'worker'], ['isolated', 'page'], ['plain', 'worker'], ['plain', 'page']]) {
  const query = `?where=${where}&mode=${mode}`;
  const child = launch(`http://localhost:${port}/${mode}/t.html${query}`);
  const r = await new Promise((resolve) => {
    told = () => reports.has(query) && resolve(reports.get(query));
    setTimeout(() => resolve({ error: 'no answer in two minutes' }), browser === 'none' ? 1 << 30 : 120_000);
  });
  child?.kill();
  const threaded = mode === 'isolated' && where === 'worker' && r.cores > 1;
  pixels ??= r.before;
  const same = (a) => a?.length && a.every((h, i) => h === pixels[i % pixels.length]);
  const ok = !r.error && r.exact && (threaded ? r.threads > 1 : r.threads === 1) && r.again === r.threads && same(r.before) && same(r.after);
  failed ||= !ok;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${mode} ${where}: ${r.error ?? `${r.threads} thread${r.threads > 1 ? 's' : ''}, pixels ${same(r.after) ? 'match' : 'differ'}`}`);
}
server.close();
process.exit(failed ? 1 : 0);
