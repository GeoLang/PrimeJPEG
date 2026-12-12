#include <decoder.hpp>
#include <exception>
#include <vector>
#include "pgx.h"

/* OpenHTJ2K through its C++ interface. Timed runs (--engine) use its direct path, which writes
   8- or 16-bit samples straight into planes, for components of up to 16 bits; a region is decoded
   through its row and column ranges. Written pictures go through the row stream. */
int main(int argc, char** argv)
{
    const char *in, *stem;
    int reduce;
    if (!parse_args(argc, argv, &in, &stem, &reduce)) {
        fprintf(stderr, "usage: ohtj_h IN OUTSTEM|--engine [--reduce N] [--region X,Y,W,H]\n");
        return 64;
    }
    std::vector<FILE*> outs;
    int rc = 0;
    try {
        open_htj2k::openhtj2k_decoder dec(in, (uint8_t)reduce, (uint32_t)threads_env());
        dec.parse();
        std::vector<uint32_t> w, h, last;
        std::vector<uint8_t> d;
        std::vector<bool> s;
        uint16_t nc = dec.get_num_component();
        bool deep = false;
        for (uint16_t c = 0; c < nc; c++) deep |= dec.get_component_depth(c) > 16;
        if (!stem && !region_w && !deep) {
            std::vector<open_htj2k::PlanarOutputDesc> descs(nc);
            std::vector<std::vector<uint16_t>> planes(nc);
            for (uint16_t c = 0; c < nc; c++) {
                uint32_t pw = dec.get_component_width(c), ph = dec.get_component_height(c);
                uint8_t bd = dec.get_component_depth(c);
                bool sg = dec.get_component_signedness(c);
                bool wide = bd > 8;
                planes[c].resize(((size_t)pw * ph * (wide ? 2 : 1) + 1) / 2 + 1);
                open_htj2k::PlanarOutputDesc& o = descs[c];
                o.base = planes[c].data();
                o.stride = pw;
                o.width = pw;
                o.height = ph;
                o.yr = 1;
                o.dc = sg ? 0 : (1 << (bd - 1));
                o.maxval = sg ? (1 << (bd - 1)) - 1 : (1 << bd) - 1;
                o.minval = sg ? -(1 << (bd - 1)) : 0;
                o.depth_shift = 0;
                o.is_16bit = wide;
            }
            dec.invoke_line_based_direct(descs.data(), nc, w, h, d, s);
            return 0;
        }
        if (region_w) {
            dec.set_col_range((uint32_t)region_x, (uint32_t)(region_x + region_w));
            dec.set_row_range((uint32_t)region_y, (uint32_t)(region_y + region_h));
        }
        std::vector<int64_t> row;
        dec.invoke_line_based_stream(
            [&](uint32_t y, int32_t* const* rows, uint16_t n) {
                if (!stem) return;
                if (outs.empty())
                    for (uint16_t c = 0; c < n; c++) {
                        outs.push_back(pgx_open(stem, c, (int)w[c], (int)h[c], d[c], s[c]));
                        last.push_back(UINT32_MAX);
                    }
                for (uint16_t c = 0; c < n; c++) {
                    uint32_t r = dec.get_stream_component_row(c, y);
                    if (r == UINT32_MAX || r == last[c] || !outs[c]) continue;
                    last[c] = r;
                    row.resize(w[c]);
                    for (uint32_t x = 0; x < w[c]; x++) row[x] = rows[c][x];
                    pgx_row(outs[c], row.data(), (int)w[c], d[c]);
                }
            },
            w, h, d, s);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        rc = 1;
    }
    for (FILE* o : outs)
        if (o) fclose(o);
    return rc;
}
