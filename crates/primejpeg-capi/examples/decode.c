#include <stdio.h>
#include <stdlib.h>

#include "primejpeg.h"

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s input.jp2 output.ppm [reduce]\n", argv[0]);
        return 64;
    }
    pj_document *doc = NULL;
    if (pj_open_path(argv[1], &doc) != PJ_OK) {
        fprintf(stderr, "%s\n", pj_last_error());
        return 1;
    }
    pj_info info;
    pj_get_info(doc, &info);
    printf("%ux%u, %u components, %u levels, %u layers, %ux%u tiles\n", info.width, info.height,
           info.num_components, info.levels, info.layers, info.tiles_across, info.tiles_down);

    pj_decode_options opts;
    pj_decode_options_default(&opts);
    opts.colour = true;
    opts.reduce = argc > 3 ? (uint32_t)atoi(argv[3]) : 0;

    pj_image image;
    size_t size = 0;
    if (pj_decode_size(doc, &opts, &image, &size) != PJ_OK) {
        fprintf(stderr, "%s\n", pj_last_error());
        pj_close(doc);
        return 1;
    }
    uint8_t *rgba = malloc(size);
    if (!rgba || pj_decode(doc, &opts, rgba, size, &image) != PJ_OK) {
        fprintf(stderr, "%s\n", rgba ? pj_last_error() : "out of memory");
        free(rgba);
        pj_close(doc);
        return 1;
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f) {
        perror(argv[2]);
        free(rgba);
        pj_close(doc);
        return 1;
    }
    fprintf(f, "P6\n%u %u\n255\n", image.width, image.height);
    for (size_t i = 0; i < (size_t)image.width * image.height; i++) {
        fwrite(rgba + i * 4, 1, 3, f);
    }
    fclose(f);
    free(rgba);
    pj_close(doc);
    return 0;
}
