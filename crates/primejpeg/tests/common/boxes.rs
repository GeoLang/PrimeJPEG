use primejpeg::jp2::SIGNATURE;

pub fn boxed(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
    out.extend(kind);
    out.extend(body);
    out
}

/// A JPX file of a header box holding `header`, then the boxes of `rest`.
pub fn jpx(header: &[u8], rest: &[u8]) -> Vec<u8> {
    let mut file = SIGNATURE.to_vec();
    file.extend(boxed(b"ftyp", b"jpx \0\0\0\0jpx jp2 "));
    file.extend(boxed(b"jp2h", header));
    file.extend(rest);
    file
}

/// A Compositing Layer Extensions box repeating the headers of `children`.
pub fn repeated(repeats: u32, children: &[u8]) -> Vec<u8> {
    let mut info = [0; 20];
    info[..4].copy_from_slice(&repeats.to_be_bytes());
    let mut body = boxed(b"jlxi", &info);
    body.extend(children);
    boxed(b"jclx", &body)
}
