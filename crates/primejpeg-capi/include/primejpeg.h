#ifndef PRIMEJPEG_H
#define PRIMEJPEG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PJ_OK 0

#define PJ_ERR_ARGUMENT 1

#define PJ_ERR_IO 2

#define PJ_ERR_FORMAT 3

#define PJ_ERR_UNSUPPORTED 4

#define PJ_ERR_BUFFER 5

#define PJ_ERR_INTERNAL 6

#define PJ_ERR_MEMORY 7

#define PJ_MESSAGE_WARNING 1

#define PJ_MESSAGE_ERROR 2

#define PJ_ORDER_DEFAULT 255

#define PJ_ORDER_LRCP 0

#define PJ_ORDER_RLCP 1

#define PJ_ORDER_RPCL 2

#define PJ_ORDER_PCRL 3

#define PJ_ORDER_CPRL 4

typedef struct pj_document pj_document;

typedef void (*pj_run_fn)(void*);

typedef void (*pj_spawn_fn)(void*, pj_run_fn, void*);

typedef void (*pj_message_fn)(void*, int32_t, const char*);

typedef ptrdiff_t (*pj_read_fn)(void*, uint8_t*, size_t);

typedef int32_t (*pj_seek_fn)(void*, uint64_t);

typedef struct pj_info {
  uint32_t width;
  uint32_t height;
  uint32_t x0;
  uint32_t y0;
  uint32_t num_components;
  uint32_t tile_width;
  uint32_t tile_height;
  uint32_t tiles_across;
  uint32_t tiles_down;
  uint32_t levels;
  uint32_t layers;
  uint8_t progression;
  bool reversible;
  bool ht;
  bool is_jp2;
  uint16_t rsiz;
  uint32_t tile_parts;
  uint32_t codestreams;
} pj_info;

typedef struct pj_component_info {
  uint32_t width;
  uint32_t height;
  uint8_t precision;
  bool is_signed;
  uint8_t dx;
  uint8_t dy;
} pj_component_info;

typedef struct pj_decode_options {
  uint32_t reduce;
  uint32_t max_layers;
  uint32_t region_x;
  uint32_t region_y;
  uint32_t region_width;
  uint32_t region_height;
  const uint32_t *components;
  uint32_t num_components;
  uint8_t bits;
  bool interleaved;
  bool colour;
  int32_t tile;
} pj_decode_options;

typedef struct pj_encode_options {
  bool lossless;
  const double *rates;
  uint32_t num_rates;
  double quality;
  uint32_t layers;
  int32_t levels;
  uint32_t tile_width;
  uint32_t tile_height;
  uint8_t order;
  bool ht;
  const char *profile;
  bool jp2;
  uint32_t threads;
} pj_encode_options;

typedef struct pj_image {
  uint32_t width;
  uint32_t height;
  uint32_t channels;
  uint8_t bits;
} pj_image;

typedef int32_t (*pj_rows_fn)(void*, const uint8_t*, size_t, uint32_t, const struct pj_image*);

typedef struct pj_marker {
  uint16_t code;
  int32_t tile;
  uint64_t offset;
  uint32_t length;
} pj_marker;

const char *pj_last_error(void);

const char *pj_version(void);

void pj_set_strict(bool strict);

void pj_set_exact(bool exact);

void pj_set_precise(bool precise);

void pj_set_threads(uint32_t threads);

void pj_set_spawner(pj_spawn_fn spawn, void *user);

void pj_set_message_handler(pj_message_fn handler, void *user);

int32_t pj_open_memory(const uint8_t *data, size_t len, struct pj_document **out);

int32_t pj_open_path(const char *path, struct pj_document **out);

int32_t pj_open_stream(pj_read_fn read, pj_seek_fn seek, void *user, struct pj_document **out);

void pj_close(struct pj_document *doc);

int32_t pj_get_info(const struct pj_document *doc, struct pj_info *out);

int32_t pj_get_component(const struct pj_document *doc,
                         uint32_t index,
                         struct pj_component_info *out);

void pj_decode_options_default(struct pj_decode_options *out);

void pj_encode_options_default(struct pj_encode_options *out);

int32_t pj_decode_size(const struct pj_document *doc,
                       const struct pj_decode_options *options,
                       struct pj_image *image,
                       size_t *bytes);

int32_t pj_decode(const struct pj_document *doc,
                  const struct pj_decode_options *options,
                  uint8_t *out,
                  size_t out_len,
                  struct pj_image *image);

int32_t pj_decode_rows(const struct pj_document *doc,
                       const struct pj_decode_options *options,
                       pj_rows_fn rows,
                       void *user);

int32_t pj_get_markers(const struct pj_document *doc,
                       struct pj_marker *out,
                       size_t capacity,
                       size_t *count);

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

void pj_buffer_free(uint8_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif
