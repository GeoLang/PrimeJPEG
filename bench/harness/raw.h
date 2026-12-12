#pragma once
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* saver IN.raw W H C BITS SIGNED OUT RATIO [ht]
   IN.raw: the C planes one after another, little-endian, a byte a sample up to 8 bits, else two
   (signed samples sign-extended). RATIO 0 is lossless (5/3), else lossy (9/7) at that compression
   ratio of the raw samples. */
typedef struct {
    const char *in, *out;
    int w, h, c, bits, sgnd, ht;
    double ratio;
    unsigned char* data;
} raw_args;

static int raw_parse(int argc, char** argv, raw_args* a)
{
    if (argc != 9 && argc != 10)
        return 0;
    a->in = argv[1];
    a->w = atoi(argv[2]);
    a->h = atoi(argv[3]);
    a->c = atoi(argv[4]);
    a->bits = atoi(argv[5]);
    a->sgnd = atoi(argv[6]);
    a->out = argv[7];
    a->ratio = atof(argv[8]);
    a->ht = argc == 10 && !strcmp(argv[9], "ht");
    size_t n = (size_t)a->w * a->h * a->c * (a->bits <= 8 ? 1 : 2);
    FILE* f = fopen(a->in, "rb");
    if (!f)
        return 0;
    a->data = (unsigned char*)malloc(n ? n : 1);
    size_t got = fread(a->data, 1, n, f);
    fclose(f);
    return got == n;
}

static int32_t raw_at(const raw_args* a, size_t i)
{
    if (a->bits <= 8)
        return a->sgnd ? (int32_t)(int8_t)a->data[i] : (int32_t)a->data[i];
    uint16_t u = (uint16_t)(a->data[2 * i] | a->data[2 * i + 1] << 8);
    return a->sgnd ? (int32_t)(int16_t)u : (int32_t)u;
}

static int raw_threads(void)
{
    const char* t = getenv("THREADS");
    int n = t ? atoi(t) : 1;
    return n > 0 ? n : 1;
}
