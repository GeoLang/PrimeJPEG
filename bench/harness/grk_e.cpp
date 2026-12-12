#include <grok.h>
#include <vector>
#include "raw.h"

static void err_cb(const char* msg, void*) { fputs(msg, stderr); fputc('\n', stderr); }
static void quiet(const char*, void*) {}

int main(int argc, char** argv)
{
    raw_args a;
    if (!raw_parse(argc, argv, &a)) {
        fprintf(stderr, "usage: grk_e IN.raw W H C BITS SIGNED OUT RATIO [ht]\n");
        return 64;
    }
    grk_msg_handlers h = {};
    h.info_callback = quiet;
    h.debug_callback = quiet;
    h.trace_callback = quiet;
    h.warn_callback = quiet;
    h.error_callback = err_cb;
    grk_set_msg_handlers(h);
    grk_initialize(nullptr, (uint32_t)raw_threads(), nullptr);

    grk_cparameters p;
    grk_compress_set_default_params(&p);
    p.numlayers = 1;
    p.allocation_by_rate_distortion = a.ratio > 0;
    p.layer_rate[0] = a.ratio;
    p.irreversible = a.ratio > 0;
    p.mct = a.c == 3;
    p.cod_format = GRK_FMT_J2K;
    p.num_threads = (uint32_t)raw_threads();
    if (a.ht) p.cblk_sty = GRK_CBLKSTY_HT_ONLY;

    // Grok's README: ask for the sample type its direct 16-bit path takes, the same one for the
    // three components of a colour transform.
    bool mct = p.mct != 0;
    grk_data_type dt = grk_compress_get_recommended_data_type(&p, (uint8_t)a.bits, mct);
    std::vector<grk_image_comp> cp((size_t)a.c);
    for (auto& k : cp) {
        k = {};
        k.dx = k.dy = 1;
        k.w = k.stride = (uint32_t)a.w;
        k.h = (uint32_t)a.h;
        k.prec = (uint8_t)a.bits;
        k.sgnd = a.sgnd;
        k.data_type = dt;
    }
    grk_image* img = grk_image_new((uint16_t)a.c, cp.data(), a.c == 3 ? GRK_CLRSPC_SRGB : GRK_CLRSPC_GRAY, true);
    if (!img) return 1;
    img->x1 = (uint32_t)a.w;
    img->y1 = (uint32_t)a.h;
    size_t plane = (size_t)a.w * a.h;
    for (int i = 0; i < a.c; i++) {
        grk_image_comp* k = &img->comps[i];
        for (uint32_t y = 0; y < k->h; y++)
            for (uint32_t x = 0; x < k->w; x++) {
                int32_t v = raw_at(&a, i * plane + (size_t)y * a.w + x);
                if (k->data_type == GRK_INT_16)
                    ((int16_t*)k->data)[(size_t)y * k->stride + x] = (int16_t)v;
                else
                    ((int32_t*)k->data)[(size_t)y * k->stride + x] = v;
            }
    }
    grk_stream_params sp = {};
    snprintf(sp.file, sizeof sp.file, "%s", a.out);
    grk_object* codec = grk_compress_init(&sp, &p, img);
    bool ok = codec && grk_compress(codec, nullptr) > 0;
    if (codec) grk_object_unref(codec);
    grk_object_unref(&img->obj);
    grk_deinitialize();
    return ok ? 0 : 1;
}
