#include <grok.h>
#include <vector>
#include "pgx.h"

static void err_cb(const char* msg, void*) { fputs(msg, stderr); fputc('\n', stderr); }
static void quiet(const char*, void*) {}

int main(int argc, char** argv)
{
    const char *in, *stem;
    int reduce;
    if (!parse_args(argc, argv, &in, &stem, &reduce)) {
        fprintf(stderr, "usage: grk_h IN OUTSTEM|--engine [--reduce N]\n");
        return 64;
    }
    grk_msg_handlers h = {};
    h.info_callback = quiet;
    h.debug_callback = quiet;
    h.trace_callback = quiet;
    h.warn_callback = quiet;
    h.error_callback = err_cb;
    grk_set_msg_handlers(h);
    uint32_t n = (uint32_t)threads_env();
    grk_initialize(nullptr, n, nullptr);

    grk_stream_params sp = {};
    snprintf(sp.file, sizeof sp.file, "%s", in);
    grk_decompress_parameters p = {};
    p.core.reduce = (uint8_t)reduce;
    p.num_threads = n;
    grk_header_info hi = {};
    // Timed runs apply palettes, as the other decoders do; written pictures keep the coded components.
    hi.apply_palette = !stem;
    grk_object* codec = grk_decompress_init(&sp, &p);
    bool ok = codec && grk_decompress_read_header(codec, &hi);
    if (ok && region_w) {
        p.dw_x0 = hi.header_image.x0 + region_x;
        p.dw_y0 = hi.header_image.y0 + region_y;
        p.dw_x1 = p.dw_x0 + region_w;
        p.dw_y1 = p.dw_y0 + region_h;
        ok = grk_decompress_update(&p, codec);
    }
    ok = ok && grk_decompress(codec, nullptr);
    grk_image* img = ok ? grk_decompress_get_image(codec) : nullptr;
    ok = ok && img;
    if (ok && stem) {
        for (uint16_t c = 0; c < img->numcomps && ok; c++) {
            grk_image_comp* k = &img->comps[c];
            if (!k->data) { ok = false; break; }
            FILE* o = pgx_open(stem, c, (int)k->w, (int)k->h, k->prec, k->sgnd);
            if (!o) { ok = false; break; }
            std::vector<int64_t> row(k->w ? k->w : 1);
            for (uint32_t y = 0; y < k->h; y++) {
                size_t base = (size_t)y * k->stride;
                for (uint32_t x = 0; x < k->w; x++)
                    row[x] = k->data_type == GRK_INT_16 ? ((int16_t*)k->data)[base + x]
                                                        : ((int32_t*)k->data)[base + x];
                pgx_row(o, row.data(), (int)k->w, k->prec);
            }
            fclose(o);
        }
    }
    if (codec) grk_object_unref(codec);
    grk_deinitialize();
    return ok ? 0 : 1;
}
