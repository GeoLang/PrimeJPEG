#pragma once
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int threads_env(void)
{
    const char* t = getenv("THREADS");
    int n = t ? atoi(t) : 1;
    return n > 0 ? n : 1;
}

/* harness IN OUTSTEM|--engine [--reduce N] [--region X,Y,W,H] ; returns 0 on bad usage */
static int region_w = 0, region_x, region_y, region_h;

static int parse_args(int argc, char** argv, const char** in, const char** stem, int* reduce)
{
    *reduce = 0;
    if (argc < 3 || argc % 2 == 0)
        return 0;
    for (int i = 3; i < argc; i += 2) {
        if (!strcmp(argv[i], "--reduce"))
            *reduce = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--region")
                 && sscanf(argv[i + 1], "%d,%d,%d,%d", &region_x, &region_y, &region_w, &region_h) == 4)
            ;
        else
            return 0;
    }
    *in = argv[1];
    *stem = strcmp(argv[2], "--engine") ? argv[2] : NULL;
    return 1;
}

static FILE* pgx_open(const char* stem, int i, int w, int h, int prec, int sgnd)
{
    char name[4096];
    snprintf(name, sizeof name, "%s_%d.pgx", stem, i);
    FILE* f = fopen(name, "wb");
    if (f)
        fprintf(f, "PG ML %c %d %d %d\n", sgnd ? '-' : '+', prec, w, h);
    return f;
}

static void pgx_row(FILE* f, const int64_t* v, int w, int prec)
{
    int n = prec <= 8 ? 1 : prec <= 16 ? 2 : 4;
    unsigned char buf[65536 * 4], *p = buf;
    for (int x = 0; x < w; x++) {
        uint32_t u = (uint32_t)v[x];
        for (int b = n - 1; b >= 0; b--)
            *p++ = (unsigned char)(u >> (8 * b));
        if (p - buf >= (long)sizeof buf - 4) {
            fwrite(buf, 1, p - buf, f);
            p = buf;
        }
    }
    fwrite(buf, 1, p - buf, f);
}
