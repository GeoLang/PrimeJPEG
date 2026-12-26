use std::path::Path;

pub fn read_pgx(path: &Path) -> Option<(u32, u32, Vec<i64>)> {
    let data = std::fs::read(path).ok()?;
    let nl = data.iter().position(|&b| b == b'\n')?;
    let header = String::from_utf8_lossy(&data[..nl]).to_string();
    let parts: Vec<&str> = header.split_whitespace().collect();
    let little = parts.get(1) == Some(&"LM");
    let field = parts.get(2)?;
    let (sign, rest) = if field.starts_with('-') || field.starts_with('+') {
        (field.starts_with('-'), &field[1..])
    } else {
        (false, *field)
    };
    let (prec_str, w_idx) = if rest.is_empty() {
        (*parts.get(3)?, 4)
    } else {
        (rest, 3)
    };
    let prec: u32 = prec_str.parse().ok()?;
    let w: u32 = parts.get(w_idx)?.parse().ok()?;
    let h: u32 = parts.get(w_idx + 1)?.parse().ok()?;
    let bytes = if prec <= 8 {
        1
    } else if prec <= 16 {
        2
    } else {
        4
    };
    let body = &data[nl + 1..];
    let mut out = Vec::with_capacity((w * h) as usize);
    for i in 0..(w * h) as usize {
        let chunk = body.get(i * bytes..(i + 1) * bytes)?;
        let mut v: i64 = 0;
        if little {
            for (k, b) in chunk.iter().enumerate() {
                v |= (*b as i64) << (8 * k);
            }
        } else {
            for b in chunk {
                v = (v << 8) | *b as i64;
            }
        }
        if sign && v >= 1 << (bytes * 8 - 1) {
            v -= 1 << (bytes * 8);
        }
        out.push(v);
    }
    Some((w, h, out))
}
