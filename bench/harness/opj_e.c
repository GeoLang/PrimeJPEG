#include <openjpeg.h>
#include "raw.h"

static void err_cb(const char* msg, void* d) { (void)d; fputs(msg, stderr); }

int main(int argc, char** argv)
{
    raw_args a;
    if (!raw_parse(argc, argv, &a) || a.ht) {
        fprintf(stderr, "usage: opj_e IN.raw W H C BITS SIGNED OUT RATIO\n");
        return 64;
    }
    opj_image_cmptparm_t* cp = calloc((size_t)a.c, sizeof *cp);
    for (int i = 0; i < a.c; i++) {
        cp[i].dx = cp[i].dy = 1;
        cp[i].w = (OPJ_UINT32)a.w;
        cp[i].h = (OPJ_UINT32)a.h;
        cp[i].prec = (OPJ_UINT32)a.bits;
        cp[i].sgnd = (OPJ_UINT32)a.sgnd;
    }
    opj_image_t* img = opj_image_create((OPJ_UINT32)a.c, cp, a.c == 3 ? OPJ_CLRSPC_SRGB : OPJ_CLRSPC_GRAY);
    if (!img) return 1;
    img->x1 = (OPJ_UINT32)a.w;
    img->y1 = (OPJ_UINT32)a.h;
    size_t plane = (size_t)a.w * a.h;
    for (int i = 0; i < a.c; i++)
        for (size_t k = 0; k < plane; k++)
            img->comps[i].data[k] = raw_at(&a, i * plane + k);

    opj_cparameters_t p;
    opj_set_default_encoder_parameters(&p);
    p.tcp_numlayers = 1;
    p.cp_disto_alloc = 1;
    p.tcp_rates[0] = (float)a.ratio;
    p.irreversible = a.ratio > 0;
    p.tcp_mct = a.c == 3;
    /* OpenJPEG refuses more levels than the smaller side allows: 5 levels, or fewer on tiny pictures. */
    while (p.numresolution > 1 && ((a.w < a.h ? a.w : a.h) >> (p.numresolution - 1)) == 0) p.numresolution--;
    opj_codec_t* codec = opj_create_compress(OPJ_CODEC_J2K);
    opj_set_error_handler(codec, err_cb, NULL);
    opj_stream_t* s = opj_stream_create_default_file_stream(a.out, OPJ_FALSE);
    int ok = s && opj_setup_encoder(codec, &p, img) && opj_codec_set_threads(codec, raw_threads())
             && opj_start_compress(codec, img, s) && opj_encode(codec, s) && opj_end_compress(codec, s);
    if (s) opj_stream_destroy(s);
    opj_destroy_codec(codec);
    opj_image_destroy(img);
    return ok ? 0 : 1;
}
