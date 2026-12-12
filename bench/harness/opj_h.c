#include <openjpeg.h>
#include "pgx.h"

static void err_cb(const char* msg, void* d) { (void)d; fputs(msg, stderr); }

int main(int argc, char** argv)
{
    const char *in, *stem;
    int reduce;
    if (!parse_args(argc, argv, &in, &stem, &reduce)) {
        fprintf(stderr, "usage: opj_h IN OUTSTEM|--engine [--reduce N]\n");
        return 64;
    }
    unsigned char head[12] = {0};
    FILE* f = fopen(in, "rb");
    if (!f) { perror(in); return 1; }
    size_t got = fread(head, 1, 12, f);
    fclose(f);
    int jp2 = got == 12 && !memcmp(head + 4, "jP  ", 4);

    opj_codec_t* codec = opj_create_decompress(jp2 ? OPJ_CODEC_JP2 : OPJ_CODEC_J2K);
    opj_set_error_handler(codec, err_cb, NULL);
    opj_dparameters_t p;
    opj_set_default_decoder_parameters(&p);
    p.cp_reduce = (OPJ_UINT32)reduce;
    /* Timed runs do what opj_decompress does, palettes applied; written pictures keep the coded
       components, to compare with the other decoders. */
    if (stem)
        p.flags |= OPJ_DPARAMETERS_IGNORE_PCLR_CMAP_CDEF_FLAG;
    opj_stream_t* s = opj_stream_create_default_file_stream(in, OPJ_TRUE);
    opj_image_t* img = NULL;
    int ok = s && opj_setup_decoder(codec, &p) && opj_codec_set_threads(codec, threads_env())
             && opj_read_header(s, codec, &img)
             && (!region_w || opj_set_decode_area(codec, img, (OPJ_INT32)(img->x0 + region_x), (OPJ_INT32)(img->y0 + region_y),
                                                 (OPJ_INT32)(img->x0 + region_x + region_w),
                                                 (OPJ_INT32)(img->y0 + region_y + region_h)))
             && opj_decode(codec, s, img) && opj_end_decompress(codec, s);
    if (ok && stem) {
        for (OPJ_UINT32 c = 0; c < img->numcomps; c++) {
            opj_image_comp_t* k = &img->comps[c];
            FILE* o = pgx_open(stem, (int)c, (int)k->w, (int)k->h, (int)k->prec, (int)k->sgnd);
            if (!o) { ok = 0; break; }
            int64_t* row = malloc(sizeof(int64_t) * (k->w ? k->w : 1));
            for (OPJ_UINT32 y = 0; y < k->h; y++) {
                for (OPJ_UINT32 x = 0; x < k->w; x++)
                    row[x] = k->data[(size_t)y * k->w + x];
                pgx_row(o, row, (int)k->w, (int)k->prec);
            }
            free(row);
            fclose(o);
        }
    }
    if (img) opj_image_destroy(img);
    if (s) opj_stream_destroy(s);
    opj_destroy_codec(codec);
    return ok ? 0 : 1;
}
