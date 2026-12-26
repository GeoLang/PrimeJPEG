/** A file's bytes, parsed once and decoded as often as views are asked for. */
export class Decoder {
  constructor(data: Uint8Array | number[]);
  /** Size, tiles, components, layers, progression and colour of the file. */
  info(): any;
  /** Decodes what `options` asks for: `reduce`, `layers`, `region`, `components`, `bits`, `interleaved`, `colour`. */
  decode(options?: any): Image;
  /** The file's top-level metadata boxes, in order, as plain objects. */
  metadata(): any[];
  /** The file with its metadata changed: each change is `{remove: n}`, `{replace: n, item}` or `{add: item}`. */
  edit(changes: any[]): Uint8Array;
  free(): void;
  [Symbol.dispose](): void;
}

/** Decoded samples with their shape. */
export class Image {
  private constructor();
  width: number;
  height: number;
  channels: number;
  bits: number;
  /** The samples: a `Uint8Array` at 8 bits, a `Uint16Array` above. */
  readonly data: Uint8Array | Uint16Array;
  free(): void;
  [Symbol.dispose](): void;
}

/** Encodes samples laid out as `layout` says (`width`, `height`, `components`, ...) and returns the file's bytes. */
export function encode(samples: Uint8Array | Uint16Array, layout: any, options?: any): Uint8Array;

/**
 * Starts threads for decoding, `count` of them or one per core, and resolves to the number in
 * use. That is 1, with everything on the calling thread, unless this is called from a worker of
 * a cross-origin isolated page. Call it once, after `init`.
 */
export function initThreads(count?: number | null): Promise<number>;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;
export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Loads the codec. Given a module or its address, that is loaded as the build without threads;
 * given nothing, the package picks the build that suits the page.
 */
export default function init(input?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<unknown>;

/** Loads the build without threads from bytes or a compiled module already at hand. */
export function initSync(input: { module: SyncInitInput } | SyncInitInput): unknown;
