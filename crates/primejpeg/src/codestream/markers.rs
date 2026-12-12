//! Marker codes and segment naming.

/// Start of codestream.
pub const SOC: u16 = 0xFF4F;
/// Extended capabilities.
pub const CAP: u16 = 0xFF50;
/// Image and tile size.
pub const SIZ: u16 = 0xFF51;
/// Coding style default.
pub const COD: u16 = 0xFF52;
/// Coding style component.
pub const COC: u16 = 0xFF53;
/// Tile-part lengths.
pub const TLM: u16 = 0xFF55;
/// Profile.
pub const PRF: u16 = 0xFF56;
/// Packet length, main header.
pub const PLM: u16 = 0xFF57;
/// Packet length, tile-part header.
pub const PLT: u16 = 0xFF58;
/// Corresponding profile.
pub const CPF: u16 = 0xFF59;
/// Quantization default.
pub const QCD: u16 = 0xFF5C;
/// Quantization component.
pub const QCC: u16 = 0xFF5D;
/// Region of interest.
pub const RGN: u16 = 0xFF5E;
/// Progression order change.
pub const POC: u16 = 0xFF5F;
/// Packed packet headers, main header.
pub const PPM: u16 = 0xFF60;
/// Packed packet headers, tile-part header.
pub const PPT: u16 = 0xFF61;
/// Component registration.
pub const CRG: u16 = 0xFF63;
/// Comment.
pub const COM: u16 = 0xFF64;
/// Start of tile-part.
pub const SOT: u16 = 0xFF90;
/// Start of packet.
pub const SOP: u16 = 0xFF91;
/// End of packet header.
pub const EPH: u16 = 0xFF92;
/// Start of data.
pub const SOD: u16 = 0xFF93;
/// End of codestream.
pub const EOC: u16 = 0xFFD9;
/// DC offset (Part 2).
pub const DCO: u16 = 0xFF70;
/// Visual masking (Part 2).
pub const VMS: u16 = 0xFF71;
/// Downsampling factor style (Part 2).
pub const DFS: u16 = 0xFF72;
/// Arbitrary decomposition style (Part 2).
pub const ADS: u16 = 0xFF73;
/// Multiple component transformation definition (Part 2).
pub const MCT: u16 = 0xFF74;
/// Multiple component collection (Part 2).
pub const MCC: u16 = 0xFF75;
/// Non-linearity point transformation (Part 2).
pub const NLT: u16 = 0xFF76;
/// Multiple component transformation ordering (Part 2).
pub const MCO: u16 = 0xFF77;
/// Component bit depth (Part 2).
pub const CBD: u16 = 0xFF78;
/// Arbitrary transformation kernels (Part 2).
pub const ATK: u16 = 0xFF79;
/// Quantization default, precinct (Part 2).
pub const QPD: u16 = 0xFF5A;
/// Quantization component, precinct (Part 2).
pub const QPC: u16 = 0xFF5B;
/// RLT marker.
pub const RLT: u16 = 0xFF94;

/// Name of a marker code, such as `SIZ`.
pub fn name(code: u16) -> &'static str {
    match code {
        SOC => "SOC",
        CAP => "CAP",
        SIZ => "SIZ",
        COD => "COD",
        COC => "COC",
        TLM => "TLM",
        PRF => "PRF",
        PLM => "PLM",
        PLT => "PLT",
        CPF => "CPF",
        QCD => "QCD",
        QCC => "QCC",
        RGN => "RGN",
        POC => "POC",
        PPM => "PPM",
        PPT => "PPT",
        CRG => "CRG",
        COM => "COM",
        SOT => "SOT",
        SOP => "SOP",
        EPH => "EPH",
        SOD => "SOD",
        EOC => "EOC",
        DCO => "DCO",
        VMS => "VMS",
        DFS => "DFS",
        ADS => "ADS",
        MCT => "MCT",
        MCC => "MCC",
        NLT => "NLT",
        MCO => "MCO",
        CBD => "CBD",
        ATK => "ATK",
        QPD => "QPD",
        QPC => "QPC",
        RLT => "RLT",
        0xFF7A..=0xFF7F => "Part-2 marker",
        _ => "unknown marker",
    }
}

/// Delimiting marker without a length field and body.
pub fn has_no_segment(code: u16) -> bool {
    matches!(code, SOC | SOD | EOC | EPH) || (0xFF30..=0xFF3F).contains(&code)
}
