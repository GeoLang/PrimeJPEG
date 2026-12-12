//! The constants and C structures of the OpenJPEG API, laid out as its header has them.

use std::ffi::{c_char, c_void};

pub const PATH_LEN: usize = 4096;
pub const MAXRLVLS: usize = 33;
pub const MAXBANDS: usize = 3 * MAXRLVLS - 2;

pub const CLRSPC_UNKNOWN: i32 = -1;
pub const CLRSPC_UNSPECIFIED: i32 = 0;
pub const CLRSPC_SRGB: i32 = 1;
pub const CLRSPC_GRAY: i32 = 2;
pub const CLRSPC_SYCC: i32 = 3;
pub const CLRSPC_EYCC: i32 = 4;
pub const CLRSPC_CMYK: i32 = 5;

pub const CODEC_J2K: i32 = 0;
pub const CODEC_JPT: i32 = 1;
pub const CODEC_JP2: i32 = 2;

pub const IMG_INFO: i32 = 1;
pub const J2K_MH_INFO: i32 = 2;
pub const J2K_TCH_INFO: i32 = 8;
pub const J2K_MH_IND: i32 = 16;
pub const JP2_INFO: i32 = 128;
pub const JP2_IND: i32 = 256;

pub const IGNORE_PCLR_CMAP_CDEF: u32 = 1;
pub const DUMP: u32 = 2;

pub type MsgFn = Option<unsafe extern "C" fn(*const c_char, *mut c_void)>;
pub type ReadFn = Option<unsafe extern "C" fn(*mut c_void, usize, *mut c_void) -> usize>;
pub type WriteFn = ReadFn;
pub type SkipFn = Option<unsafe extern "C" fn(i64, *mut c_void) -> i64>;
pub type SeekFn = Option<unsafe extern "C" fn(i64, *mut c_void) -> i32>;
pub type FreeFn = Option<unsafe extern "C" fn(*mut c_void)>;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ImageComp {
    pub dx: u32,
    pub dy: u32,
    pub w: u32,
    pub h: u32,
    pub x0: u32,
    pub y0: u32,
    pub prec: u32,
    pub bpp: u32,
    pub sgnd: u32,
    pub resno_decoded: u32,
    pub factor: u32,
    pub data: *mut i32,
    pub alpha: u16,
}

#[repr(C)]
#[derive(Debug)]
pub struct Image {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub numcomps: u32,
    pub color_space: i32,
    pub comps: *mut ImageComp,
    pub icc_profile_buf: *mut u8,
    pub icc_profile_len: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ComptParm {
    pub dx: u32,
    pub dy: u32,
    pub w: u32,
    pub h: u32,
    pub x0: u32,
    pub y0: u32,
    pub prec: u32,
    pub bpp: u32,
    pub sgnd: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Poc {
    pub resno0: u32,
    pub compno0: u32,
    pub layno1: u32,
    pub resno1: u32,
    pub compno1: u32,
    pub layno0: u32,
    pub precno0: u32,
    pub precno1: u32,
    pub prg1: i32,
    pub prg: i32,
    pub progorder: [c_char; 5],
    pub tile: u32,
    pub tx0: i32,
    pub tx1: i32,
    pub ty0: i32,
    pub ty1: i32,
    pub lay_s: u32,
    pub res_s: u32,
    pub comp_s: u32,
    pub prc_s: u32,
    pub lay_e: u32,
    pub res_e: u32,
    pub comp_e: u32,
    pub prc_e: u32,
    pub tx_s: u32,
    pub tx_e: u32,
    pub ty_s: u32,
    pub ty_e: u32,
    pub dx: u32,
    pub dy: u32,
    pub lay_t: u32,
    pub res_t: u32,
    pub comp_t: u32,
    pub prc_t: u32,
    pub tx0_t: u32,
    pub ty0_t: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CParameters {
    pub tile_size_on: i32,
    pub cp_tx0: i32,
    pub cp_ty0: i32,
    pub cp_tdx: i32,
    pub cp_tdy: i32,
    pub cp_disto_alloc: i32,
    pub cp_fixed_alloc: i32,
    pub cp_fixed_quality: i32,
    pub cp_matrice: *mut i32,
    pub cp_comment: *mut c_char,
    pub csty: i32,
    pub prog_order: i32,
    pub poc: [Poc; 32],
    pub numpocs: u32,
    pub tcp_numlayers: i32,
    pub tcp_rates: [f32; 100],
    pub tcp_distoratio: [f32; 100],
    pub numresolution: i32,
    pub cblockw_init: i32,
    pub cblockh_init: i32,
    pub mode: i32,
    pub irreversible: i32,
    pub roi_compno: i32,
    pub roi_shift: i32,
    pub res_spec: i32,
    pub prcw_init: [i32; MAXRLVLS],
    pub prch_init: [i32; MAXRLVLS],
    pub infile: [c_char; PATH_LEN],
    pub outfile: [c_char; PATH_LEN],
    pub index_on: i32,
    pub index: [c_char; PATH_LEN],
    pub image_offset_x0: i32,
    pub image_offset_y0: i32,
    pub subsampling_dx: i32,
    pub subsampling_dy: i32,
    pub decod_format: i32,
    pub cod_format: i32,
    pub jpwl_epc_on: i32,
    pub jpwl_hprot_mh: i32,
    pub jpwl_hprot_tph_tileno: [i32; 16],
    pub jpwl_hprot_tph: [i32; 16],
    pub jpwl_pprot_tileno: [i32; 16],
    pub jpwl_pprot_packno: [i32; 16],
    pub jpwl_pprot: [i32; 16],
    pub jpwl_sens_size: i32,
    pub jpwl_sens_addr: i32,
    pub jpwl_sens_range: i32,
    pub jpwl_sens_mh: i32,
    pub jpwl_sens_tph_tileno: [i32; 16],
    pub jpwl_sens_tph: [i32; 16],
    pub cp_cinema: i32,
    pub max_comp_size: i32,
    pub cp_rsiz: i32,
    pub tp_on: c_char,
    pub tp_flag: c_char,
    pub tcp_mct: c_char,
    pub jpip_on: i32,
    pub mct_data: *mut c_void,
    pub max_cs_size: i32,
    pub rsiz: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DParameters {
    pub cp_reduce: u32,
    pub cp_layer: u32,
    pub infile: [c_char; PATH_LEN],
    pub outfile: [c_char; PATH_LEN],
    pub decod_format: i32,
    pub cod_format: i32,
    pub da_x0: u32,
    pub da_x1: u32,
    pub da_y0: u32,
    pub da_y1: u32,
    pub m_verbose: i32,
    pub tile_index: u32,
    pub nb_tile_to_decode: u32,
    pub jpwl_correct: i32,
    pub jpwl_exp_comps: i32,
    pub jpwl_max_tiles: i32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TccpInfo {
    pub compno: u32,
    pub csty: u32,
    pub numresolutions: u32,
    pub cblkw: u32,
    pub cblkh: u32,
    pub cblksty: u32,
    pub qmfbid: u32,
    pub qntsty: u32,
    pub stepsizes_mant: [u32; MAXBANDS],
    pub stepsizes_expn: [u32; MAXBANDS],
    pub numgbits: u32,
    pub roishift: i32,
    pub prcw: [u32; MAXRLVLS],
    pub prch: [u32; MAXRLVLS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TileInfoV2 {
    pub tileno: i32,
    pub csty: u32,
    pub prg: i32,
    pub numlayers: u32,
    pub mct: u32,
    pub tccp_info: *mut TccpInfo,
}

#[repr(C)]
#[derive(Debug)]
pub struct CodestreamInfoV2 {
    pub tx0: u32,
    pub ty0: u32,
    pub tdx: u32,
    pub tdy: u32,
    pub tw: u32,
    pub th: u32,
    pub nbcomps: u32,
    pub m_default_tile_info: TileInfoV2,
    pub tile_info: *mut TileInfoV2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MarkerInfo {
    pub kind: u16,
    pub pos: i64,
    pub len: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PacketInfo {
    pub start_pos: i64,
    pub end_ph_pos: i64,
    pub end_pos: i64,
    pub disto: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TpIndex {
    pub start_pos: i64,
    pub end_header: i64,
    pub end_pos: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TileIndex {
    pub tileno: u32,
    pub nb_tps: u32,
    pub current_nb_tps: u32,
    pub current_tpsno: u32,
    pub tp_index: *mut TpIndex,
    pub marknum: u32,
    pub marker: *mut MarkerInfo,
    pub maxmarknum: u32,
    pub nb_packet: u32,
    pub packet_index: *mut PacketInfo,
}

#[repr(C)]
#[derive(Debug)]
pub struct CodestreamIndex {
    pub main_head_start: i64,
    pub main_head_end: i64,
    pub codestream_size: u64,
    pub marknum: u32,
    pub marker: *mut MarkerInfo,
    pub maxmarknum: u32,
    pub nb_of_tiles: u32,
    pub tile_index: *mut TileIndex,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layouts_match_openjpeg_2_5_on_lp64() {
        if size_of::<usize>() != 8 || cfg!(windows) {
            return;
        }
        assert_eq!(size_of::<ImageComp>(), 64);
        assert_eq!(offset_of!(ImageComp, data), 48);
        assert_eq!(offset_of!(ImageComp, alpha), 56);
        assert_eq!(size_of::<Image>(), 48);
        assert_eq!(offset_of!(Image, comps), 24);
        assert_eq!(offset_of!(Image, icc_profile_len), 40);
        assert_eq!(size_of::<ComptParm>(), 36);
        assert_eq!(size_of::<Poc>(), 148);
        assert_eq!(size_of::<CParameters>(), CPARAMS_SIZE);
        assert_eq!(offset_of!(CParameters, tcp_numlayers), CPARAMS_NUMLAYERS);
        assert_eq!(offset_of!(CParameters, infile), CPARAMS_INFILE);
        assert_eq!(offset_of!(CParameters, cp_cinema), CPARAMS_CINEMA);
        assert_eq!(offset_of!(CParameters, mct_data), CPARAMS_MCT_DATA);
        assert_eq!(offset_of!(CParameters, rsiz), CPARAMS_RSIZ);
        assert_eq!(size_of::<DParameters>(), 8252);
        assert_eq!(offset_of!(DParameters, flags), 8248);
        assert_eq!(size_of::<TccpInfo>(), TCCP_SIZE);
        assert_eq!(size_of::<TileInfoV2>(), 32);
        assert_eq!(size_of::<CodestreamInfoV2>(), 72);
        assert_eq!(size_of::<CodestreamIndex>(), 56);
        assert_eq!(size_of::<TileIndex>(), 56);
    }

    const CPARAMS_SIZE: usize = 18720;
    const CPARAMS_NUMLAYERS: usize = 4796;
    const CPARAMS_INFILE: usize = 5896;
    const CPARAMS_CINEMA: usize = 18684;
    const CPARAMS_MCT_DATA: usize = 18704;
    const CPARAMS_RSIZ: usize = 18716;
    const TCCP_SIZE: usize = 1080;
}
