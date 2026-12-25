pub const SOC: u16 = 0xFF4F;
pub const CAP: u16 = 0xFF50;
pub const SIZ: u16 = 0xFF51;
pub const COD: u16 = 0xFF52;
pub const COC: u16 = 0xFF53;
pub const TLM: u16 = 0xFF55;
pub const PRF: u16 = 0xFF56;
pub const PLM: u16 = 0xFF57;
pub const PLT: u16 = 0xFF58;
pub const CPF: u16 = 0xFF59;
pub const QCD: u16 = 0xFF5C;
pub const QCC: u16 = 0xFF5D;
pub const RGN: u16 = 0xFF5E;
pub const POC: u16 = 0xFF5F;
pub const PPM: u16 = 0xFF60;
pub const PPT: u16 = 0xFF61;
pub const CRG: u16 = 0xFF63;
pub const COM: u16 = 0xFF64;
pub const SOT: u16 = 0xFF90;
pub const SOP: u16 = 0xFF91;
pub const EPH: u16 = 0xFF92;
pub const SOD: u16 = 0xFF93;
pub const EOC: u16 = 0xFFD9;
pub const DCO: u16 = 0xFF70;
pub const VMS: u16 = 0xFF71;
pub const DFS: u16 = 0xFF72;
pub const ADS: u16 = 0xFF73;
pub const MCT: u16 = 0xFF74;
pub const MCC: u16 = 0xFF75;
pub const NLT: u16 = 0xFF76;
pub const MCO: u16 = 0xFF77;
pub const CBD: u16 = 0xFF78;
pub const ATK: u16 = 0xFF79;
pub const QPD: u16 = 0xFF5A;
pub const QPC: u16 = 0xFF5B;
pub const RLT: u16 = 0xFF94;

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

pub fn has_no_segment(code: u16) -> bool {
    matches!(code, SOC | SOD | EOC | EPH) || (0xFF30..=0xFF3F).contains(&code)
}
