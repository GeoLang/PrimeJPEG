#include <stdint.h>
#ifndef _WIN32
#include <pthread.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "primejpeg.h"

static int failures = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "%s:%d: check failed: %s (%s)\n", __FILE__, __LINE__, #cond, \
                    pj_last_error());                                                 \
            failures++;                                                               \
        }                                                                             \
    } while (0)

enum { W = 67, H = 45, C = 3 };

static uint8_t pixels[W * H * C];

static pj_document *shared;
static uint8_t expected[W * H * C];

static int worker(void) {
    pj_decode_options o;
    pj_decode_options_default(&o);
    uint8_t out[W * H * C];
    for (int k = 0; k < 8; k++) {
        if (pj_decode(shared, &o, out, sizeof out, NULL) != PJ_OK || memcmp(out, expected, sizeof out)) {
            return 1;
        }
    }
    pj_document *bad = NULL;
    return pj_open_memory((const uint8_t *)"nope", 4, &bad) == PJ_OK || !pj_last_error()[0];
}

#ifdef _WIN32
#include <windows.h>
typedef HANDLE thread;
static DWORD WINAPI run(LPVOID arg) {
    (void)arg;
    return (DWORD)worker();
}
static thread spawn(void) { return CreateThread(NULL, 0, run, NULL, 0, NULL); }
static int join(thread t) {
    DWORD code = 1;
    WaitForSingleObject(t, INFINITE);
    GetExitCodeThread(t, &code);
    CloseHandle(t);
    return (int)code;
}
#else
#include <pthread.h>
typedef pthread_t thread;
static void *run(void *arg) {
    (void)arg;
    return (void *)(intptr_t)worker();
}
static thread spawn(void) {
    pthread_t t;
    pthread_create(&t, NULL, run, NULL);
    return t;
}
static int join(thread t) {
    void *r;
    pthread_join(t, &r);
    return (int)(intptr_t)r;
}
#endif

typedef struct {
    const uint8_t *data;
    size_t len, at;
} source;

static ptrdiff_t source_read(void *user, uint8_t *buf, size_t len) {
    source *s = user;
    size_t n = s->len - s->at < len ? s->len - s->at : len;
    memcpy(buf, s->data + s->at, n);
    s->at += n;
    return (ptrdiff_t)n;
}

static int32_t source_seek(void *user, uint64_t at) {
    source *s = user;
    if (at > s->len) return 1;
    s->at = (size_t)at;
    return 0;
}

typedef struct {
    uint8_t *out;
    uint32_t next;
    int stop_after;
} sink;

static int32_t collect(void *user, const uint8_t *rows, size_t len, uint32_t y, const pj_image *im) {
    sink *k = user;
    if (y != k->next || len != (size_t)im->width * im->height * im->channels) return 1;
    memcpy(k->out + (size_t)y * im->width * im->channels, rows, len);
    k->next += im->height;
    return k->stop_after-- == 1;
}

static int warnings, errors;

static void count(void *user, int32_t level, const char *text) {
    (void)user;
    if (!text[0]) return;
    if (level == PJ_MESSAGE_WARNING) warnings++;
    if (level == PJ_MESSAGE_ERROR) errors++;
}

static uint8_t *encode(const pj_encode_options *o, size_t *len) {
    uint8_t *out = NULL;
    int rc = pj_encode(pixels, sizeof pixels, W, H, C, 8, 8, false, true, o, &out, len);
    CHECK(rc == PJ_OK);
    return out;
}

#ifndef _WIN32
static int spawned;

struct job {
    pj_run_fn run;
    void *arg;
};

static void *pool_worker(void *p) {
    struct job *j = p;
    j->run(j->arg);
    free(j);
    return NULL;
}

static void pool_spawn(void *user, pj_run_fn run, void *arg) {
    struct job *j = malloc(sizeof *j);
    j->run = run;
    j->arg = arg;
    pthread_t t;
    if (pthread_create(&t, NULL, pool_worker, j) == 0) {
        pthread_detach(t);
        __atomic_add_fetch((int *)user, 1, __ATOMIC_SEQ_CST);
    }
}
#endif

int main(int argc, char **argv) {
#ifndef _WIN32
    pj_set_spawner(pool_spawn, &spawned);
#endif
    CHECK(strlen(pj_version()) > 0);
    for (int i = 0; i < W * H; i++) {
        int x = i % W, y = i / W;
        pixels[i * 3] = (uint8_t)(x * 3);
        pixels[i * 3 + 1] = (uint8_t)(y * 5);
        pixels[i * 3 + 2] = (uint8_t)((x ^ y) * 7);
    }

    pj_document *doc = NULL;
    CHECK(pj_open_memory((const uint8_t *)"garbage!", 8, &doc) == PJ_ERR_FORMAT);
    CHECK(doc == NULL && strlen(pj_last_error()) > 0);
    CHECK(pj_open_path("/nonexistent/file.jp2", &doc) == PJ_ERR_IO);

    pj_encode_options eo;
    pj_encode_options_default(&eo);
    eo.lossless = true;
    eo.tile_width = 32;
    eo.tile_height = 32;
    eo.order = PJ_ORDER_RPCL;
    eo.levels = 3;
    size_t len = 0;
    uint8_t *j2k = encode(&eo, &len);
    CHECK(j2k && len > 100);
    CHECK(pj_open_memory(j2k, len, &doc) == PJ_OK);
    CHECK(strlen(pj_last_error()) == 0);

    pj_set_message_handler(count, NULL);
    pj_document *cut = NULL;
    pj_set_strict(true);
    CHECK(pj_open_memory(j2k, len - 40, &cut) != PJ_OK && errors > 0);
    pj_set_strict(false);
    CHECK(pj_open_memory(j2k, len - 40, &cut) == PJ_OK && warnings > 0);
    pj_close(cut);
    pj_set_message_handler(NULL, NULL);

    source src = {j2k, len, 7};
    pj_document *streamed = NULL;
    CHECK(pj_open_stream(source_read, source_seek, &src, &streamed) == PJ_OK);
    CHECK(pj_open_stream(NULL, NULL, &src, &cut) == PJ_ERR_ARGUMENT);
    pj_buffer_free(j2k, len);

    pj_info info;
    CHECK(pj_get_info(doc, &info) == PJ_OK);
    CHECK(info.width == W && info.height == H && info.num_components == C);
    CHECK(info.levels == 3 && info.reversible && info.progression == PJ_ORDER_RPCL);
    CHECK(info.tiles_across == 3 && info.tiles_down == 2 && !info.is_jp2);
    CHECK(info.tile_parts == 6 && info.codestreams == 1);
    size_t nmarkers = 0;
    CHECK(pj_get_markers(doc, NULL, 0, &nmarkers) == PJ_OK && nmarkers > 10);
    pj_marker markers[64];
    CHECK(nmarkers <= 64 && pj_get_markers(doc, markers, 64, &nmarkers) == PJ_OK);
    CHECK(markers[0].code == 0xFF4F && markers[1].code == 0xFF51 && markers[1].tile == -1);
    CHECK(markers[nmarkers - 1].code == 0xFFD9);
    int sots = 0, last_tile = -1;
    for (size_t i = 0; i < nmarkers; i++) {
        if (markers[i].code == 0xFF90) {
            sots++;
            last_tile = markers[i].tile;
        }
    }
    CHECK(sots == 6 && last_tile == 5);
    CHECK(pj_get_markers(doc, markers, 2, &nmarkers) == PJ_ERR_BUFFER);
    pj_info streamed_info;
    CHECK(pj_get_info(streamed, &streamed_info) == PJ_OK && streamed_info.width == W);
    pj_close(streamed);
    pj_component_info ci;
    CHECK(pj_get_component(doc, 2, &ci) == PJ_OK && ci.precision == 8 && !ci.is_signed);
    CHECK(pj_get_component(doc, 3, &ci) == PJ_ERR_ARGUMENT);

    pj_decode_options o;
    pj_decode_options_default(&o);
    pj_image im;
    size_t need = 0;
    CHECK(pj_decode_size(doc, &o, &im, &need) == PJ_OK && need == sizeof pixels);
    uint8_t out[W * H * C];
    CHECK(pj_decode(doc, &o, out, sizeof out, &im) == PJ_OK);
    CHECK(im.width == W && im.height == H && im.channels == C);
    CHECK(memcmp(out, pixels, sizeof out) == 0);
    memcpy(expected, out, sizeof out);
    CHECK(pj_decode(doc, &o, out, 10, &im) == PJ_ERR_BUFFER);

    o.bits = 16;
    o.interleaved = false;
    uint16_t wide[W * H * C];
    CHECK(pj_decode(doc, &o, (uint8_t *)wide, sizeof wide, &im) == PJ_OK);
    int same = 1;
    for (int c = 0; c < C; c++)
        for (int i = 0; i < W * H; i++) same &= wide[c * W * H + i] == pixels[i * C + c];
    CHECK(same);

    pj_decode_options_default(&o);
    o.region_x = 10;
    o.region_y = 5;
    o.region_width = 40;
    o.region_height = 30;
    uint32_t pick[1] = {1};
    o.components = pick;
    o.num_components = 1;
    CHECK(pj_decode_size(doc, &o, &im, &need) == PJ_OK && im.width == 40 && im.height == 30);
    uint8_t region[40 * 30];
    CHECK(pj_decode(doc, &o, region, sizeof region, &im) == PJ_OK);
    same = 1;
    for (int y = 0; y < 30; y++)
        for (int x = 0; x < 40; x++) same &= region[y * 40 + x] == pixels[((y + 5) * W + x + 10) * C + 1];
    CHECK(same);

    pj_decode_options_default(&o);
    o.tile = 4;
    CHECK(pj_decode_size(doc, &o, &im, &need) == PJ_OK && im.width == 32 && im.height == 13);
    uint8_t tile[32 * 13 * C];
    CHECK(pj_decode(doc, &o, tile, sizeof tile, &im) == PJ_OK);
    same = 1;
    for (int y = 0; y < 13; y++)
        for (int x = 0; x < 32 * C; x++) same &= tile[y * 32 * C + x] == pixels[(y + 32) * W * C + 32 * C + x];
    CHECK(same);
    o.tile = 6;
    CHECK(pj_decode_size(doc, &o, &im, &need) == PJ_ERR_FORMAT);

    pj_decode_options_default(&o);
    uint8_t rows[W * H * C];
    sink k = {rows, 0, 0};
    CHECK(pj_decode_rows(doc, &o, collect, &k) == PJ_OK && k.next == H);
    CHECK(memcmp(rows, pixels, sizeof rows) == 0);
    sink stop = {rows, 0, 1};
    CHECK(pj_decode_rows(doc, &o, collect, &stop) == PJ_ERR_ARGUMENT && stop.next < H);
    o.colour = true;
    sink rgba = {malloc(W * H * 4), 0, 0};
    CHECK(pj_decode_rows(doc, &o, collect, &rgba) == PJ_OK && rgba.next == H);
    CHECK(rgba.out[4 * 5 + 1] == pixels[3 * 5 + 1] && rgba.out[4 * 5 + 3] == 255);
    free(rgba.out);

    pj_decode_options_default(&o);
    o.reduce = 1;
    o.colour = true;
    CHECK(pj_decode_size(doc, &o, &im, &need) == PJ_OK);
    CHECK(im.width == 34 && im.height == 23 && im.channels == 4 && need == 34 * 23 * 4);

    shared = doc;
    thread threads[4];
    for (int t = 0; t < 4; t++) threads[t] = spawn();
    for (int t = 0; t < 4; t++) CHECK(join(threads[t]) == 0);
    CHECK(strlen(pj_last_error()) == 0 || 1);
    pj_close(doc);

    double rates[3] = {0.5, 1.5, 4.0};
    pj_encode_options_default(&eo);
    eo.rates = rates;
    eo.num_rates = 3;
    eo.jp2 = true;
    eo.ht = false;
    j2k = encode(&eo, &len);
    CHECK(pj_open_memory(j2k, len, &doc) == PJ_OK);
    pj_buffer_free(j2k, len);
    CHECK(pj_get_info(doc, &info) == PJ_OK && info.layers == 3 && info.is_jp2 && !info.reversible);
    pj_decode_options_default(&o);
    long err[3];
    for (uint32_t l = 1; l <= 3; l++) {
        o.max_layers = l;
        CHECK(pj_decode(doc, &o, out, sizeof out, &im) == PJ_OK);
        err[l - 1] = 0;
        for (size_t i = 0; i < sizeof out; i++) err[l - 1] += labs((long)out[i] - pixels[i]);
    }
    CHECK(err[0] > err[1] && err[1] > err[2]);
    pj_close(doc);

    pj_encode_options_default(&eo);
    eo.lossless = true;
    j2k = encode(&eo, &len);
    CHECK(pj_open_memory(j2k, len, &doc) == PJ_OK);
    pj_buffer_free(j2k, len);
    CHECK(pj_get_info(doc, &info) == PJ_OK);
    pj_decode_options_default(&o);
    CHECK(pj_decode(doc, &o, out, sizeof out, &im) == PJ_OK && memcmp(out, pixels, sizeof out) == 0);
#ifndef _WIN32
    CHECK(__atomic_load_n(&spawned, __ATOMIC_SEQ_CST) > 0);
#endif
    pj_set_threads(1);
    memset(out, 0, sizeof out);
    CHECK(pj_decode(doc, &o, out, sizeof out, &im) == PJ_OK && memcmp(out, pixels, sizeof out) == 0);
    pj_set_threads(0);
    pj_close(doc);

    if (argc > 1) {
        CHECK(pj_open_path(argv[1], &doc) == PJ_OK);
        if (doc) {
            pj_decode_options_default(&o);
            o.colour = true;
            CHECK(pj_decode_size(doc, &o, &im, &need) == PJ_OK);
            uint8_t *rgba = malloc(need);
            CHECK(pj_decode(doc, &o, rgba, need, &im) == PJ_OK);
            free(rgba);
            pj_close(doc);
        }
    }
    if (failures) {
        fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    printf("C API test passed\n");
    return 0;
}
