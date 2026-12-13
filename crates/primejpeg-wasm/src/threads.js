// The pool's threads, for a build with shared memory: each is a web worker running this same
// file, which loads the module into the memory it is handed and then runs whatever the pool
// gives it.
const NAME = 'primejpeg-pool';
// More threads than this gain a decode little and cost a phone its memory.
const MOST = 16;
const WAIT = 10_000;

const worker = typeof WorkerGlobalScope !== 'undefined' && globalThis instanceof WorkerGlobalScope;

// Starts `count` threads (one per core by default) and resolves to how many run the codec's
// work: 1, the caller alone, where threads cannot be had. They need a memory that workers can
// share, which a page has only when it is cross-origin isolated, and a caller that may block
// while they work, which a page's own thread may not.
export async function startWorkers(module, memory, count, ready) {
  const shared = typeof SharedArrayBuffer !== 'undefined' && memory.buffer instanceof SharedArrayBuffer;
  count = Math.min(count ?? globalThis.navigator?.hardwareConcurrency ?? 1, MOST);
  if (!shared || !globalThis.crossOriginIsolated || !worker || count < 2) return 1;
  const workers = [];
  try {
    await Promise.all(
      Array.from({ length: count }, () =>
        new Promise((resolve, reject) => {
          const w = new Worker(new URL('./threads.js', import.meta.url), { type: 'module', name: NAME });
          workers.push(w);
          w.onmessage = resolve;
          w.onerror = w.onmessageerror = reject;
          setTimeout(reject, WAIT);
          w.postMessage({ module, memory });
        }),
      ),
    );
  } catch {
    // One that will not start leaves the caller on its own, as it was.
    for (const w of workers) w.terminate();
    return 1;
  }
  ready(count);
  for (const w of workers) w.postMessage(0);
  return count;
}

if (worker && globalThis.name === NAME) {
  onmessage = async ({ data }) => {
    const glue = await import('../../../primejpeg_wasm.js');
    await glue.default({ module_or_path: data.module, memory: data.memory });
    // The second message comes once the pool is there to take work from; this never returns.
    onmessage = () => glue.runWorker();
    postMessage(0);
  };
}
