#include <openjph/ojph_arch.h>
#include <openjph/ojph_file.h>
#include <openjph/ojph_mem.h>
#include <openjph/ojph_params.h>
#include <openjph/ojph_codestream.h>
#include <openjph/ojph_message.h>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <vector>
#include "pgx.h"

static uint32_t be32(const unsigned char* p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

// OpenJPH reads raw codestreams only; for a JP2/JPH file, hand it the jp2c box payload.
static bool codestream(std::vector<unsigned char>& d, size_t& off, size_t& len)
{
    off = 0, len = d.size();
    if (d.size() < 12 || memcmp(&d[4], "jP  ", 4)) return true;
    size_t p = 0;
    while (p + 8 <= d.size()) {
        uint64_t l = be32(&d[p]);
        size_t hdr = 8;
        if (l == 1) {
            if (p + 16 > d.size()) return false;
            l = (uint64_t)be32(&d[p + 8]) << 32 | be32(&d[p + 12]);
            hdr = 16;
        } else if (l == 0) {
            l = d.size() - p;
        }
        if (l < hdr || l > d.size() - p) return false;
        if (!memcmp(&d[p + 4], "jp2c", 4)) {
            off = p + hdr, len = l - hdr;
            return true;
        }
        p += l;
    }
    return false;
}

int main(int argc, char** argv)
{
    const char *in, *stem;
    int reduce;
    if (!parse_args(argc, argv, &in, &stem, &reduce)) {
        fprintf(stderr, "usage: ojph_h IN OUTSTEM|--engine [--reduce N]\n");
        return 64;
    }
    ojph::set_message_level(ojph::OJPH_MSG_ERROR);
    FILE* f = fopen(in, "rb");
    if (!f) { perror(in); return 1; }
    std::vector<unsigned char> d;
    unsigned char b[1 << 16];
    for (size_t r; (r = fread(b, 1, sizeof b, f)) > 0;) d.insert(d.end(), b, b + r);
    fclose(f);
    size_t off, len;
    if (!codestream(d, off, len)) { fprintf(stderr, "no codestream box\n"); return 1; }
    std::vector<FILE*> outs;
    int rc = 0;
    try {
        ojph::mem_infile mf;
        mf.open(d.data() + off, len);
        ojph::codestream cs;
        cs.read_headers(&mf);
        cs.restrict_input_resolution((ojph::ui32)reduce, (ojph::ui32)reduce);
        ojph::param_siz siz = cs.access_siz();
        ojph::ui32 nc = siz.get_num_components();
        bool same = true;
        for (ojph::ui32 c = 1; c < nc; c++)
            same &= siz.get_recon_height(c) == siz.get_recon_height(0) && siz.get_recon_width(c) == siz.get_recon_width(0);
        // OpenJPH's guide recommends planar (a component at a time) wherever no colour transform
        // needs the components together; it is required when they differ in size.
        bool planar = !same || !cs.access_cod().is_using_color_transform();
        cs.set_planar(planar);
        cs.create();
        std::vector<int64_t> row;
        if (stem)
            for (ojph::ui32 c = 0; c < nc; c++) {
                outs.push_back(pgx_open(stem, (int)c, (int)siz.get_recon_width(c), (int)siz.get_recon_height(c),
                                        (int)siz.get_bit_depth(c), siz.is_signed(c)));
                if (!outs.back()) throw std::runtime_error("cannot write output");
            }
        auto take = [&](ojph::ui32 want) {
            ojph::ui32 c;
            ojph::line_buf* l = cs.pull(c);
            if (!l || c != want) throw std::runtime_error("unexpected component order");
            if (!stem) return;
            ojph::ui32 w = siz.get_recon_width(c), bd = siz.get_bit_depth(c);
            bool sg = siz.is_signed(c);
            int64_t lo = sg ? -(int64_t(1) << (bd - 1)) : 0, hi = sg ? (int64_t(1) << (bd - 1)) - 1 : (int64_t(1) << bd) - 1;
            row.resize(w);
            for (ojph::ui32 x = 0; x < w; x++) {
                int64_t v = (l->flags & ojph::line_buf::LFT_INTEGER)
                                ? ((l->flags & ojph::line_buf::LFT_64BIT) ? l->i64[x] : l->i32[x])
                                : (int64_t)std::lround(l->f32[x]);
                row[x] = v < lo ? lo : v > hi ? hi : v;
            }
            pgx_row(outs[c], row.data(), (int)w, (int)bd);
        };
        if (!planar)
            for (ojph::ui32 y = 0; y < siz.get_recon_height(0); y++)
                for (ojph::ui32 c = 0; c < nc; c++) take(c);
        else
            for (ojph::ui32 c = 0; c < nc; c++)
                for (ojph::ui32 y = 0; y < siz.get_recon_height(c); y++) take(c);
        cs.close();
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        rc = 1;
    }
    for (FILE* o : outs)
        if (o) fclose(o);
    return rc;
}
