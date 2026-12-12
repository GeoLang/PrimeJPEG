#include <encoder.hpp>
#include <exception>
#include <vector>
#include "raw.h"

/* OpenHTJ2K saving through its C++ interface: lossless (5/3) or lossy (9/7) to a byte target with
   its rate control (set_target_size), HT or Part 1 block coding, the defaults of its encoder
   otherwise (64x64 blocks, 5 levels, no precincts, one layer, RCT/ICT for three components). */
int main(int argc, char** argv)
{
    raw_args a;
    if (!raw_parse(argc, argv, &a)) {
        fprintf(stderr, "usage: ohtj_e IN.raw W H C BITS SIGNED OUT RATIO [ht]\n");
        return 64;
    }
    size_t plane = (size_t)a.w * a.h;
    std::vector<std::vector<int32_t>> comps((size_t)a.c, std::vector<int32_t>(plane));
    for (int i = 0; i < a.c; i++)
        for (size_t k = 0; k < plane; k++) comps[(size_t)i][k] = raw_at(&a, (size_t)i * plane + k);
    std::vector<int32_t*> bufs;
    for (auto& c : comps) bufs.push_back(c.data());

    open_htj2k::siz_params siz{};
    siz.Xsiz = siz.XTsiz = (uint32_t)a.w;
    siz.Ysiz = siz.YTsiz = (uint32_t)a.h;
    siz.Csiz = (uint16_t)a.c;
    for (int i = 0; i < a.c; i++) {
        siz.Ssiz.push_back((uint8_t)((a.bits - 1) | (a.sgnd ? 0x80 : 0)));
        siz.XRsiz.push_back(1);
        siz.YRsiz.push_back(1);
    }
    open_htj2k::cod_params cod{};
    cod.blkwidth = cod.blkheight = 4;
    cod.is_max_precincts = true;
    cod.number_of_layers = 1;
    cod.use_color_trafo = a.c == 3 ? 1 : 0;
    cod.dwt_levels = 5;
    cod.codeblock_style = a.ht ? 0x40 : 0;
    cod.transformation = a.ratio > 0 ? 0 : 1;
    open_htj2k::qcd_params qcd{};
    qcd.number_of_guardbits = 1;
    qcd.base_step = 1.0 / (double)(1u << (a.bits + 3));
    try {
        open_htj2k::openhtj2k_encoder enc(a.out, bufs, siz, cod, qcd, 0xFF, false, 0, (uint32_t)raw_threads());
        if (a.ratio > 0)
            enc.set_target_size((uint64_t)((double)plane * a.c * a.bits / 8.0 / a.ratio));
        enc.invoke_line_based();
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
