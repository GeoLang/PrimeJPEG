#ifndef PRIMEJPEG_H
#define PRIMEJPEG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * The call succeeded.
 */
#define PJ_OK 0

/**
 * A null pointer or a value out of range.
 */
#define PJ_ERR_ARGUMENT 1

/**
 * A file could not be read, or a stream callback failed.
 */
#define PJ_ERR_IO 2

/**
 * The data is damaged or is not JPEG 2000.
 */
#define PJ_ERR_FORMAT 3

/**
 * The file or the request needs something that is not supported.
 */
#define PJ_ERR_UNSUPPORTED 4

/**
 * The caller's buffer is too small.
 */
#define PJ_ERR_BUFFER 5

/**
 * A fault inside the library.
 */
#define PJ_ERR_INTERNAL 6

/**
 * The call needs more memory than the limit allows.
 */
#define PJ_ERR_MEMORY 7

/**
 * Message level: damage that was decoded around.
 */
#define PJ_MESSAGE_WARNING 1

/**
 * Message level: why a call failed.
 */
#define PJ_MESSAGE_ERROR 2

/**
 * The encoder's own choice of progression order.
 */
#define PJ_ORDER_DEFAULT 255

/**
 * Layer, resolution, component, position.
 */
#define PJ_ORDER_LRCP 0

/**
 * Resolution, layer, component, position.
 */
#define PJ_ORDER_RLCP 1

/**
 * Resolution, position, component, layer.
 */
#define PJ_ORDER_RPCL 2

/**
 * Position, component, resolution, layer.
 */
#define PJ_ORDER_PCRL 3

/**
 * Component, position, resolution, layer.
 */
#define PJ_ORDER_CPRL 4

/**
 * An open file, made by `pj_open_memory`, `pj_open_path` or `pj_open_stream` and freed by
 * `pj_close`.
 */
typedef struct pj_document pj_document;

/**
 * The job a `PjSpawnFn` is given to run.
 */
typedef void (*pj_run_fn)(void*);

/**
 * Starts a worker thread for `pj_set_spawner`: given the spawner's pointer, a function and its
 * argument, it calls the function with the argument on a thread of its own and keeps the thread
 * until the call returns.
 */
typedef void (*pj_spawn_fn)(void*, pj_run_fn, void*);

/**
 * Takes a warning or an error as it occurs: the handler's pointer, a `PJ_MESSAGE_*` level and the
 * text.
 */
typedef void (*pj_message_fn)(void*, int32_t, const char*);

/**
 * Reads for `pj_open_stream`: given the stream's pointer, a buffer and its length, fills the
 * buffer and returns the bytes read, 0 at the end, or a negative number on failure.
 */
typedef ptrdiff_t (*pj_read_fn)(void*, uint8_t*, size_t);

/**
 * Moves the stream of `pj_open_stream` to an offset from its start; returns 0 on success.
 */
typedef int32_t (*pj_seek_fn)(void*, uint64_t);

/**
 * What `pj_get_info` reports about a file.
 */
typedef struct pj_info {
  /**
   * Image width.
   */
  uint32_t width;
  /**
   * Image height.
   */
  uint32_t height;
  /**
   * Image origin on the reference grid.
   */
  uint32_t x0;
  /**
   * Image origin on the reference grid.
   */
  uint32_t y0;
  /**
   * Components.
   */
  uint32_t num_components;
  /**
   * Nominal tile width.
   */
  uint32_t tile_width;
  /**
   * Nominal tile height.
   */
  uint32_t tile_height;
  /**
   * Tile columns.
   */
  uint32_t tiles_across;
  /**
   * Tile rows.
   */
  uint32_t tiles_down;
  /**
   * Decomposition levels in COD.
   */
  uint32_t levels;
  /**
   * Quality layers.
   */
  uint32_t layers;
  /**
   * Progression order in COD, a `PJ_ORDER_*` value.
   */
  uint8_t progression;
  /**
   * Reversible 5/3 wavelet.
   */
  bool reversible;
  /**
   * HT code-blocks.
   */
  bool ht;
  /**
   * The codestream is inside a JP2 or JPX file.
   */
  bool is_jp2;
  /**
   * Capabilities (`Rsiz`).
   */
  uint16_t rsiz;
  /**
   * Tile-parts in the codestream.
   */
  uint32_t tile_parts;
  /**
   * Codestreams in the file.
   */
  uint32_t codestreams;
} pj_info;

/**
 * Size and sample format of one component, from `pj_get_component`.
 */
typedef struct pj_component_info {
  /**
   * Width in samples.
   */
  uint32_t width;
  /**
   * Height in samples.
   */
  uint32_t height;
  /**
   * Bits per sample.
   */
  uint8_t precision;
  /**
   * Samples are signed.
   */
  bool is_signed;
  /**
   * Horizontal sub-sampling.
   */
  uint8_t dx;
  /**
   * Vertical sub-sampling.
   */
  uint8_t dy;
} pj_component_info;

/**
 * What `pj_decode` returns and in what layout. Fill it with `pj_decode_options_default` first.
 */
typedef struct pj_decode_options {
  /**
   * Highest resolutions discarded; each halves the size.
   */
  uint32_t reduce;
  /**
   * Quality layers kept; 0 keeps all.
   */
  uint32_t max_layers;
  /**
   * Left edge of the area to decode, in full-resolution pixels.
   */
  uint32_t region_x;
  /**
   * Top edge of the area to decode.
   */
  uint32_t region_y;
  /**
   * Width of the area; 0 decodes the whole image.
   */
  uint32_t region_width;
  /**
   * Height of the area; 0 decodes the whole image.
   */
  uint32_t region_height;
  /**
   * Components to return, in output order; null returns all.
   */
  const uint32_t *components;
  /**
   * Entries in `components`.
   */
  uint32_t num_components;
  /**
   * Bits per output sample, 8 or 16.
   */
  uint8_t bits;
  /**
   * Interleave channels per pixel instead of writing planes.
   */
  bool interleaved;
  /**
   * Render RGBA through the file's colour specification instead of raw components.
   */
  bool colour;
  /**
   * Decode this tile alone, in place of the area; -1 for none.
   */
  int32_t tile;
} pj_decode_options;

/**
 * How `pj_encode` writes. Fill it with `pj_encode_options_default` first.
 */
typedef struct pj_encode_options {
  /**
   * Reversible coding with a final lossless layer.
   */
  bool lossless;
  /**
   * Layer rates in bits per pixel; null for none.
   */
  const double *rates;
  /**
   * Entries in `rates`.
   */
  uint32_t num_rates;
  /**
   * Irreversible quality from 0 to 100; negative for none.
   */
  double quality;
  /**
   * Quality layers, at most 65535.
   */
  uint32_t layers;
  /**
   * Decomposition levels; negative for the default.
   */
  int32_t levels;
  /**
   * Tile width; 0 for one tile.
   */
  uint32_t tile_width;
  /**
   * Tile height; 0 for one tile.
   */
  uint32_t tile_height;
  /**
   * Progression order, a `PJ_ORDER_*` value.
   */
  uint8_t order;
  /**
   * HT code-blocks.
   */
  bool ht;
  /**
   * Profile name, as for `primejpeg encode --profile`; null for none.
   */
  const char *profile;
  /**
   * Wrap the codestream in a JP2 file.
   */
  bool jp2;
  /**
   * Worker threads; 0 for the default.
   */
  uint32_t threads;
} pj_encode_options;

/**
 * Shape of decoded samples.
 */
typedef struct pj_image {
  /**
   * Width of the first channel.
   */
  uint32_t width;
  /**
   * Height of the first channel; in `pj_decode_rows`, the rows in the band.
   */
  uint32_t height;
  /**
   * Channel count.
   */
  uint32_t channels;
  /**
   * Bits per sample, 8 or 16.
   */
  uint8_t bits;
} pj_image;

/**
 * Takes a band of rows from `pj_decode_rows`: the caller's pointer, the samples and their length
 * in bytes, the number of the band's first row, and the band's shape. Returning non-zero stops the
 * decode.
 */
typedef int32_t (*pj_rows_fn)(void*, const uint8_t*, size_t, uint32_t, const struct pj_image*);

/**
 * One marker segment of the codestream, from `pj_get_markers`.
 */
typedef struct pj_marker {
  /**
   * Marker code, such as 0xFF52 for COD.
   */
  uint16_t code;
  /**
   * Tile the segment belongs to; -1 in the main header.
   */
  int32_t tile;
  /**
   * Bytes from the start of the codestream to the marker.
   */
  uint64_t offset;
  /**
   * The segment's length field; 0 for a marker that has none.
   */
  uint32_t length;
} pj_marker;

/**
 * The message of the calling thread's last failed call, or an empty string. It is valid until
 * that thread's next call.
 */
const char *pj_last_error(void);

/**
 * The library's version, such as `0.1.0`.
 */
const char *pj_version(void);

/**
 * Makes files opened from now on fail on damage instead of decoding around it.
 */
void pj_set_strict(bool strict);

/**
 * Makes files opened from now on run the irreversible (9/7) wavelet in 64-bit rather than 32-bit
 * floating point.
 */
void pj_set_exact(bool exact);

/**
 * Makes files opened from now on run the irreversible wavelet in floating point throughout, where
 * shallow samples would else use 16-bit fixed point.
 */
void pj_set_precise(bool precise);

/**
 * Sets the worker thread count: 1 runs every call on the calling thread, 0 leaves one per core.
 * A count above 1 takes effect only before the first parallel call.
 */
void pj_set_threads(uint32_t threads);

/**
 * Starts worker threads through `spawn`, for hosts that must create threads themselves. Only
 * effective before the first parallel call.
 */
void pj_set_spawner(pj_spawn_fn spawn, void *user);

/**
 * Sends warnings and errors to `handler` as they occur; null removes it. The handler may be
 * called from any thread.
 */
void pj_set_message_handler(pj_message_fn handler, void *user);

/**
 * Opens a codestream or a JP2/JPX file held in memory. The bytes are copied, so `data` may be
 * freed once the call returns.
 */
int32_t pj_open_memory(const uint8_t *data, size_t len, struct pj_document **out);

/**
 * Opens the file at `path`.
 */
int32_t pj_open_path(const char *path, struct pj_document **out);

/**
 * Opens a file read through callbacks. The whole stream is read before the call returns; `seek`
 * may be null for a stream already at its start.
 */
int32_t pj_open_stream(pj_read_fn read, pj_seek_fn seek, void *user, struct pj_document **out);

/**
 * Frees a document; null is ignored.
 */
void pj_close(struct pj_document *doc);

/**
 * Writes the file's size, tiling and coding parameters to `out`.
 */
int32_t pj_get_info(const struct pj_document *doc, struct pj_info *out);

/**
 * Writes the size and sample format of component `index` to `out`.
 */
int32_t pj_get_component(const struct pj_document *doc,
                         uint32_t index,
                         struct pj_component_info *out);

/**
 * Writes the defaults to `out`: the whole image at full resolution, every component, 8 bits,
 * interleaved.
 */
void pj_decode_options_default(struct pj_decode_options *out);

/**
 * Writes the defaults to `out`: lossless unless a rate or a quality is set, one layer, one tile,
 * a raw codestream.
 */
void pj_encode_options_default(struct pj_encode_options *out);

/**
 * Reports the shape and the byte count `pj_decode` produces for these options. Either of `image`
 * and `bytes` may be null.
 */
int32_t pj_decode_size(const struct pj_document *doc,
                       const struct pj_decode_options *options,
                       struct pj_image *image,
                       size_t *bytes);

/**
 * Decodes into `out`, which must hold the bytes `pj_decode_size` reports; 16-bit samples are
 * native-endian. `image`, unless null, receives the shape.
 */
int32_t pj_decode(const struct pj_document *doc,
                  const struct pj_decode_options *options,
                  uint8_t *out,
                  size_t out_len,
                  struct pj_image *image);

/**
 * Decodes in bands of rows from the top down, handing each to `rows`, so the whole picture is
 * never held at once.
 */
int32_t pj_decode_rows(const struct pj_document *doc,
                       const struct pj_decode_options *options,
                       pj_rows_fn rows,
                       void *user);

/**
 * Lists the marker segments of the codestream: up to `capacity` entries go to `out` and the full
 * count to `count`. A null `out` gives the count alone.
 */
int32_t pj_get_markers(const struct pj_document *doc,
                       struct pj_marker *out,
                       size_t capacity,
                       size_t *count);

/**
 * Encodes samples of `bits` (8 or 16, native-endian) each, of which `precision` are significant;
 * 0 means all of them. A null `options` takes the defaults. The file is written to `out` and
 * `out_len`, and is freed with `pj_buffer_free`.
 */
int32_t pj_encode(const uint8_t *samples,
                  size_t samples_len,
                  uint32_t width,
                  uint32_t height,
                  uint32_t components,
                  uint8_t bits,
                  uint8_t precision,
                  bool is_signed,
                  bool interleaved,
                  const struct pj_encode_options *options,
                  uint8_t **out,
                  size_t *out_len);

/**
 * Frees a buffer from `pj_encode`; `len` is the length it gave.
 */
void pj_buffer_free(uint8_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif
