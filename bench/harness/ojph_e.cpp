#include <openjph/ojph_arch.h>
#include <openjph/ojph_file.h>
#include <openjph/ojph_mem.h>
#include <openjph/ojph_params.h>
#include <openjph/ojph_codestream.h>
#include <openjph/ojph_message.h>
#include <exception>
#include "raw.h"

// HTJ2K lossless only: OpenJPH sets lossy quality by a quantisation step, not by a size.
int main(int argc, char** argv)
{
    raw_args a;
    if (!raw_parse(argc, argv, &a) || a.ratio != 0) {
        fprintf(stderr, "usage: ojph_e IN.raw W H C BITS SIGNED OUT 0 [ht]\n");
        return 64;
    }
    ojph::set_message_level(ojph::OJPH_MSG_ERROR);
    try {
        ojph::codestream cs;
        ojph::param_siz siz = cs.access_siz();
        siz.set_image_extent(ojph::point((ojph::ui32)a.w, (ojph::ui32)a.h));
        siz.set_num_components((ojph::ui32)a.c);
        for (int i = 0; i < a.c; i++)
            siz.set_component((ojph::ui32)i, ojph::point(1, 1), (ojph::ui32)a.bits, a.sgnd != 0);
        siz.set_image_offset(ojph::point(0, 0));
        siz.set_tile_size(ojph::size(0, 0));
        siz.set_tile_offset(ojph::point(0, 0));
        ojph::param_cod cod = cs.access_cod();
        cod.set_num_decomposition(5);
        cod.set_block_dims(64, 64);
        cod.set_progression_order("LRCP");
        cod.set_color_transform(a.c == 3);
        cod.set_reversible(true);
        cs.set_planar(a.c != 3);
        ojph::j2c_outfile f;
        f.open(a.out);
        cs.write_headers(&f);
        size_t plane = (size_t)a.w * a.h;
        ojph::ui32 next = 0;
        ojph::line_buf* l = cs.exchange(NULL, next);
        auto fill = [&](int c, int y) {
            for (int x = 0; x < a.w; x++)
                l->i32[x] = raw_at(&a, c * plane + (size_t)y * a.w + x);
            l = cs.exchange(l, next);
        };
        if (a.c == 3)
            for (int y = 0; y < a.h; y++)
                for (int c = 0; c < 3; c++) fill(c, y);
        else
            for (int c = 0; c < a.c; c++)
                for (int y = 0; y < a.h; y++) fill(c, y);
        cs.flush();
        cs.close();
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
