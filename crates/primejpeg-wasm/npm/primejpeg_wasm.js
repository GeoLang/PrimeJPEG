// The package's entry: two builds of one codec behind one interface. `init` loads the build
// with threads where a page can run them, in a worker of a cross-origin isolated page, and the
// plain build everywhere else, so a page that is not set up for threads gets what it always
// got. If the build with threads will not load, the plain one stands in.
import initPlain, * as plain from './plain/primejpeg_wasm.js';

export let Decoder, Image, encode, initThreads;

const use = (build) => ({ Decoder, Image, encode, initThreads } = build);

const threadable =
  globalThis.crossOriginIsolated === true &&
  typeof SharedArrayBuffer !== 'undefined' &&
  typeof WorkerGlobalScope !== 'undefined' &&
  globalThis instanceof WorkerGlobalScope;

async function load(input) {
  // An `input` names the plain build's own file, as it did before there were two.
  if (threadable && input === undefined) {
    try {
      const threads = await import('./threads/primejpeg_wasm.js');
      const out = await threads.default();
      use(threads);
      return out;
    } catch {}
  }
  const out = await initPlain(input);
  use(plain);
  return out;
}

let loading;
export default function init(input) {
  return (loading ??= load(input).catch((e) => {
    loading = undefined;
    throw e;
  }));
}

export function initSync(input) {
  const out = plain.initSync(input);
  use(plain);
  return out;
}
