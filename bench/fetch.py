"""Downloads the benchmark's files into DIR, each checked against its SHA-256 name.

    python3 bench/fetch.py DIR [--set save] [--broken] [--jobs N]

files.tsv lists the 10,000 pictures. Most come from where they were published (`fetch` = source):
whole files, files inside zip archives, frames of DICOM files, tiles of TIFF files and images inside
PDF files, read with range requests where only a part is needed. The HTJ2K files we made from
published pictures (`fetch` = hosted) are read the same way out of the zips of this repository's
`bench10k-files-1` release. `--set save` takes only the 1,000 pictures of the saving tests.

`--broken` also makes the 1,983 damaged files of broken.tsv: those published as test files are
downloaded, and the others are made from their source picture with damage.py, exactly as listed.
A file already in DIR with the right hash is kept.
"""

import concurrent.futures
import csv
import hashlib
import os
import re
import struct
import sys
import time
import urllib.parse
import urllib.request
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))


def get(url, first=None, last=None):
    """The bytes of `url`, or of bytes `first` to `last` of it."""
    req = urllib.request.Request(url, headers={'User-Agent': 'primejpeg-bench'})
    if first is not None:
        req.add_header('Range', f'bytes={first}-{"" if last is None else last}')
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
                if first is not None and r.status != 206:
                    data = data[first:None if last is None else last + 1]
                return data
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def https(url):
    if url.startswith('gs://'):
        return 'https://storage.googleapis.com/' + url[5:]
    m = re.match(r'https://github\.com/([^/]+/[^/]+)/blob/(.+)', url)
    if m:
        return f'https://raw.githubusercontent.com/{m[1]}/{m[2]}'
    if re.match(r'https://(export\.)?arxiv\.org/abs/', url):
        return url.replace('/abs/', '/pdf/')
    return url


class Remote:
    """A file read in pieces over HTTP."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'primejpeg-bench'})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers['Content-Length'])

    def read(self, at, n):
        return get(self.url, at, at + n - 1)


def zip_member(url, member):
    """One member of the zip archive at `url`, read through its central directory."""
    z = Remote(url)
    tail = z.read(max(0, z.size - 65558), min(z.size, 65558))
    e = tail.rfind(b'PK\x05\x06')
    count, size, at = struct.unpack('<HII', tail[e + 10:e + 20])
    if at == 0xFFFFFFFF:
        l = tail.rfind(b'PK\x06\x07')
        (end64,) = struct.unpack('<Q', tail[l + 8:l + 16])
        rec = z.read(end64, 56)
        size, at = struct.unpack('<QQ', rec[40:56])
    cd = z.read(at, size)
    i = 0
    while i < len(cd):
        method, = struct.unpack('<H', cd[i + 10:i + 12])
        csize, usize, nlen, xlen, clen = struct.unpack('<IIHHH', cd[i + 20:i + 34])
        (off,) = struct.unpack('<I', cd[i + 42:i + 46])
        name = cd[i + 46:i + 46 + nlen].decode('utf-8', 'replace')
        extra = cd[i + 46 + nlen:i + 46 + nlen + xlen]
        if name == member:
            wide = [v for v in (usize, csize, off) if v == 0xFFFFFFFF]
            j = 0
            while j < len(extra) and wide:
                tag, n = struct.unpack('<HH', extra[j:j + 4])
                if tag == 1:
                    vals = struct.unpack(f'<{n // 8}Q', extra[j + 4:j + 4 + n])
                    k = 0
                    if usize == 0xFFFFFFFF:
                        usize, k = vals[k], k + 1
                    if csize == 0xFFFFFFFF:
                        csize, k = vals[k], k + 1
                    if off == 0xFFFFFFFF:
                        off = vals[k]
                    break
                j += 4 + n
            head = z.read(off, 30)
            n1, n2 = struct.unpack('<HH', head[26:30])
            data = z.read(off + 30 + n1 + n2, csize)
            return data if method == 0 else zlib.decompress(data, -15)
        i += 46 + nlen + xlen + clen
    raise ValueError(f'{member} not in {url}')


def pdf_object(pdf, num, gen):
    """The raw stream of object `num gen` of a PDF file."""
    m = re.search(rb'(?<![0-9])%d\s+%d\s+obj\b' % (num, gen), pdf)
    if not m:
        raise ValueError(f'object {num} {gen} not found')
    s = re.compile(rb'stream\r?\n').search(pdf, m.end())
    head = pdf[m.end():s.start()]
    n = re.search(rb'/Length\s+(\d+)(\s+(\d+)\s+R)?', head)
    if n and n[2]:
        ref = re.search(rb'(?<![0-9])%s\s+%s\s+obj\s*(\d+)' % (n[1], n[3]), pdf)
        length = int(ref[1])
    elif n:
        length = int(n[1])
    else:
        length = pdf.index(b'endstream', s.end()) - s.end()
    data = pdf[s.end():s.end() + length]
    key = pdf_key(pdf)
    return pdf_decrypt(data, *key, num, gen) if key else data


# Encrypted PDFs: the standard security handler with no user password (a PDF that opens
# without one), RC4 and AES-128 (revisions 2 to 4) and AES-256 (revision 6).
PAD = bytes.fromhex('28bf4e5e4e758a4164004e56fffa01082e2e00b6d0683e802f0ca9fe6453697a')


def pdf_string(d, at):
    """The bytes of the PDF string, (literal) or <hex>, that starts at d[at]."""
    if d[at:at + 1] == b'<':
        h = re.sub(rb'\s', b'', d[at + 1:d.index(b'>', at)]).decode()
        return bytes.fromhex(h + '0' * (len(h) % 2))
    out, i, depth = bytearray(), at + 1, 1
    escapes = {ord('n'): 10, ord('r'): 13, ord('t'): 9, ord('b'): 8, ord('f'): 12}
    while True:
        c = d[i]
        i += 1
        if c == 0x5C:
            c = d[i]
            i += 1
            if c in escapes:
                out.append(escapes[c])
            elif 0x30 <= c <= 0x37:
                j = i
                while j < i + 2 and 0x30 <= d[j] <= 0x37:
                    j += 1
                out.append(int(d[i - 1:j], 8) & 255)
                i = j
            elif c == 13:
                i += d[i] == 10
            elif c != 10:
                out.append(c)
        elif c == 13:
            out.append(10)
            i += d[i] == 10
        else:
            depth += (c == 0x28) - (c == 0x29)
            if depth == 0:
                return bytes(out)
            out.append(c)


def pdf_key(pdf):
    """(file key, stream method) of an encrypted PDF, or None."""
    m = re.search(rb'/Encrypt\s+(\d+)\s+(\d+)\s+R', pdf)
    if not m:
        return None
    o = re.search(rb'(?<![0-9])%s\s+%s\s+obj' % (m[1], m[2]), pdf)
    body = pdf[o.end():pdf.index(b'endobj', o.end())]
    top = re.sub(rb'/CF\s*<<.*?>>\s*>>', b'', body, flags=re.S)

    def num(k, default=None):
        v = re.search(rb'/%s\s+(-?\d+)' % k, top)
        return int(v[1]) if v else default

    def string(k):
        return pdf_string(body, re.search(rb'/%s\s*[(<]' % k, body).end() - 1)

    r = num(b'R')
    cfm = re.search(rb'/CFM\s*/(\w+)', body)
    method = cfm[1] if cfm else b'V2'
    if r >= 5:
        salt = string(b'U')[40:48]
        k = r6_hash(salt) if r == 6 else hashlib.sha256(salt).digest()
        return aes_cbc(k, bytes(16), string(b'UE')[:32], decrypt=True), b'AESV3'
    n = 5 if r == 2 else 16 if method == b'AESV2' else num(b'Length', 40) // 8
    ident = pdf_string(pdf, re.search(rb'/ID\s*\[\s*[(<]', pdf).end() - 1)
    meta = b'\xff' * 4 if r >= 4 and re.search(rb'/EncryptMetadata\s+false', top) else b''
    h = hashlib.md5(PAD + string(b'O')[:32] + struct.pack('<i', num(b'P')) + ident + meta).digest()
    for _ in range(50 if r >= 3 else 0):
        h = hashlib.md5(h[:n]).digest()
    return h[:n], method


def r6_hash(salt):
    """Hash of revision 6 (ISO 32000-2 algorithm 2.B) for the empty password."""
    k = hashlib.sha256(salt).digest()
    i = 0
    while True:
        e = aes_cbc(k[:16], k[16:32], k * 64)
        k = (hashlib.sha256, hashlib.sha384, hashlib.sha512)[sum(e[:16]) % 3](e).digest()
        i += 1
        if i >= 64 and e[-1] <= i - 32:
            return k[:32]


def pdf_decrypt(data, key, method, num, gen):
    if method != b'AESV3':
        salt = b'sAlT' if method == b'AESV2' else b''
        n = min(len(key) + 5, 16)
        key = hashlib.md5(key + num.to_bytes(3, 'little') + gen.to_bytes(2, 'little') + salt).digest()[:n]
    if method == b'V2':
        return rc4(key, data)
    out = aes_cbc(key, data[:16], data[16:], decrypt=True)
    return out[:-out[-1]] if out and 1 <= out[-1] <= 16 else out


def rc4(key, data):
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) & 255
        s[i], s[j] = s[j], s[i]
    out = bytearray(data)
    i = j = 0
    for n in range(len(out)):
        i = (i + 1) & 255
        j = (j + s[i]) & 255
        s[i], s[j] = s[j], s[i]
        out[n] ^= s[(s[i] + s[j]) & 255]
    return bytes(out)


def aes_tables():
    """S-boxes and round tables of AES (FIPS 197), built once."""
    exp, log, x = [0] * 510, [0] * 256, 1
    for i in range(255):
        exp[i] = exp[i + 255] = x
        log[x] = i
        x ^= (x << 1) ^ (0x11B if x & 0x80 else 0)
    mul = lambda a, b: exp[log[a] + log[b]] if a and b else 0
    sbox, inv = [0] * 256, [0] * 256
    for a in range(256):
        b = exp[255 - log[a]] if a else 0
        s = b
        for _ in range(4):
            b = ((b << 1) | (b >> 7)) & 255
            s ^= b
        sbox[a], inv[s ^ 0x63] = s ^ 0x63, a
    ror = lambda w, n: ((w >> n) | (w << (32 - n))) & 0xFFFFFFFF
    te = [mul(s, 2) << 24 | s << 16 | s << 8 | mul(s, 3) for s in sbox]
    td = [mul(s, 14) << 24 | mul(s, 9) << 16 | mul(s, 13) << 8 | mul(s, 11) for s in inv]
    return (sbox, inv, [te] + [[ror(w, 8 * k) for w in te] for k in (1, 2, 3)],
            [td] + [[ror(w, 8 * k) for w in td] for k in (1, 2, 3)])


AES = []


def aes_cbc(key, iv, data, decrypt=False):
    """AES-128 or AES-256 in CBC mode, without padding."""
    if not AES:
        AES.extend(aes_tables())
    sbox, inv, te, td = AES
    nk = len(key) // 4
    nr = nk + 6
    w = list(struct.unpack(f'>{nk}I', key))
    rcon = 1
    for i in range(nk, 4 * (nr + 1)):
        t = w[i - 1]
        if i % nk == 0:
            t = (sbox[t >> 16 & 255] << 24 | sbox[t >> 8 & 255] << 16 | sbox[t & 255] << 8 | sbox[t >> 24]) ^ rcon << 24
            rcon = (rcon << 1) ^ (0x11B if rcon & 0x80 else 0)
        elif nk > 6 and i % nk == 4:
            t = sbox[t >> 24] << 24 | sbox[t >> 16 & 255] << 16 | sbox[t >> 8 & 255] << 8 | sbox[t & 255]
        w.append(w[i - nk] ^ t)
    if decrypt:
        # The equivalent inverse cipher: round keys reversed, the inner ones through InvMixColumns.
        rk = []
        for r in range(nr, -1, -1):
            for v in w[4 * r:4 * r + 4]:
                if 0 < r < nr:
                    v = td[0][sbox[v >> 24]] ^ td[1][sbox[v >> 16 & 255]] ^ td[2][sbox[v >> 8 & 255]] ^ td[3][sbox[v & 255]]
                rk.append(v)
        t0, t1, t2, t3, box, last, step = td[0], td[1], td[2], td[3], inv, rk, (0, 3, 2, 1)
    else:
        t0, t1, t2, t3, box, last, step = te[0], te[1], te[2], te[3], sbox, w, (0, 1, 2, 3)
    a, b, c = step[1], step[2], step[3]
    out = bytearray()
    prev = struct.unpack('>4I', iv)
    for at in range(0, len(data) - len(data) % 16, 16):
        block = struct.unpack('>4I', data[at:at + 16])
        s = [v ^ k for v, k in zip(block if decrypt else (x ^ p for x, p in zip(block, prev)), last[:4])]
        for r in range(1, nr):
            k = last[4 * r:4 * r + 4]
            s = [t0[s[i] >> 24] ^ t1[s[(i + a) % 4] >> 16 & 255] ^ t2[s[(i + b) % 4] >> 8 & 255]
                 ^ t3[s[(i + c) % 4] & 255] ^ k[i] for i in range(4)]
        k = last[4 * nr:4 * nr + 4]
        s = [(box[s[i] >> 24] << 24 | box[s[(i + a) % 4] >> 16 & 255] << 16
              | box[s[(i + b) % 4] >> 8 & 255] << 8 | box[s[(i + c) % 4] & 255]) ^ k[i] for i in range(4)]
        if decrypt:
            s = [x ^ p for x, p in zip(s, prev)]
            prev = block
        else:
            prev = s
        out += struct.pack('>4I', *s)
    return bytes(out)


def dicom_frame(data, frame):
    """Frame `frame` of the encapsulated pixel data of a DICOM file."""
    # Pixel data of undefined length, written as OB, OW or UN, or with no VR (implicit VR).
    pixel = rb'\xe0\x7f\x10\x00(?:(?:OB|OW|UN)\x00\x00)?\xff\xff\xff\xff'
    i = [m.end() for m in re.finditer(pixel, data)][-1]
    items = []
    while True:
        group, elem, n = struct.unpack('<HHI', data[i:i + 8])
        if (group, elem) == (0xFFFE, 0xE0DD):
            break
        items.append(data[i + 8:i + 8 + n])
        i += 8 + n
    table, fragments = items[0], items[1:]
    if table:
        starts = list(struct.unpack(f'<{len(table) // 4}I', table))
        offs, pos = [], 0
        for f in fragments:
            offs.append(pos)
            pos += 8 + len(f)
        first = offs.index(starts[frame])
        last = offs.index(starts[frame + 1]) if frame + 1 < len(starts) else len(fragments)
        return b''.join(fragments[first:last])
    frames, cur = [], []
    for f in fragments:
        if f[:4] in (b'\xff\x4f\xff\x51', b'\x00\x00\x00\x0c') and cur:
            frames.append(b''.join(cur))
            cur = []
        cur.append(f)
    frames.append(b''.join(cur))
    return frames[frame]


def tiff_tile(r, ifd, tile):
    """Tile `tile` of directory `ifd` of a TIFF file, read through `r`."""
    head = r.read(0, 16)
    e = '<' if head[:2] == b'II' else '>'
    big = struct.unpack(e + 'H', head[2:4])[0] == 43
    at = struct.unpack(e + ('Q' if big else 'I'), head[8:16] if big else head[4:8])[0]
    for _ in range(ifd + 1):
        cnt_size, ent_size = (8, 20) if big else (2, 12)
        (count,) = struct.unpack(e + ('Q' if big else 'H'), r.read(at, cnt_size))
        body = r.read(at + cnt_size, count * ent_size + (8 if big else 4))
        here, at = body, struct.unpack(e + ('Q' if big else 'I'), body[-(8 if big else 4):])[0]
    tags = {}
    for k in range(count):
        ent = here[k * ent_size:(k + 1) * ent_size]
        tag, typ = struct.unpack(e + 'HH', ent[:4])
        n = struct.unpack(e + ('Q' if big else 'I'), ent[4:12] if big else ent[4:8])[0]
        tags[tag] = (typ, n, ent[12:20] if big else ent[8:12])

    def value(tag, k):
        typ, n, raw = tags[tag]
        w = {3: 2, 4: 4, 16: 8}[typ]
        fmt = e + {2: 'H', 4: 'I', 8: 'Q'}[w]
        if n * w <= len(raw):
            return struct.unpack(fmt, raw[k * w:(k + 1) * w])[0]
        (base,) = struct.unpack(e + ('Q' if big else 'I'), raw)
        return struct.unpack(fmt, r.read(base + k * w, w))[0]

    off, n = (324, 325) if 324 in tags else (273, 279)
    return r.read(value(off, tile), value(n, tile))


class Whole:
    def __init__(self, data):
        self.data = data

    def read(self, at, n):
        return self.data[at:at + n]


def fetch(row):
    """The bytes of one file of the list, from its source."""
    url, _, frag = row['source_url'].partition('#')
    url = https(url)
    opts = dict(urllib.parse.parse_qsl(frag.replace('#', '&')))
    member = opts.get('member')
    if '!' in url:
        url, member = url.split('!', 1)
    if 'ifd' in opts:
        return tiff_tile(Remote(url), int(opts['ifd']), int(opts.get('tile', 0)))
    data = zip_member(url, member) if member else get(url)
    if 'frame' in opts:
        return dicom_frame(data, int(opts['frame']))
    if 'obj' in opts:
        num, gen = opts['obj'].replace(' ', '+').split('+')
        return pdf_object(data, int(num), int(gen))
    return data


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith('-'):
        sys.exit(__doc__)
    dest, want, jobs = args[0], None, 8
    if '--set' in args:
        want = args[args.index('--set') + 1]
    if '--jobs' in args:
        jobs = int(args[args.index('--jobs') + 1])
    os.makedirs(dest, exist_ok=True)
    every = list(csv.DictReader(open(os.path.join(HERE, 'files.tsv')), delimiter='\t'))
    rows = [r for r in every if want is None or want in r.get('sets', '').split(',')]

    def good(name):
        p = os.path.join(dest, name)
        return os.path.exists(p) and hashlib.sha256(open(p, 'rb').read()).hexdigest() == name.split('.')[0]

    def one(r):
        if not good(r['name']):
            try:
                open(os.path.join(dest, r['name']), 'wb').write(fetch(r))
            except Exception as e:
                return f'{r["name"]}: {e}'
        return None if good(r['name']) else f'{r["name"]}: does not match its hash'

    todo = [r for r in rows if r['fetch'] != 'not-available']
    broken = []
    if '--broken' in args:
        sys.path.insert(0, HERE)
        import damage
        broken = list(csv.DictReader(open(os.path.join(HERE, 'broken.tsv')), delimiter='\t'))
        # The damaged copies need their source pictures.
        need = {r['made_from'] for r in broken if r['made_from']}
        have = {r['name'] for r in todo}
        todo += [r for r in every if r['name'] in need - have]
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        errors = [e for e in pool.map(one, todo) if e]
        errors += [e for e in pool.map(one, [r for r in broken if r['source_url']]) if e]
    for r in broken:
        if r['made_from'] and not good(r['name']) and good(r['made_from']):
            data = damage.apply(open(os.path.join(dest, r['made_from']), 'rb').read(), r['damage'])
            open(os.path.join(dest, r['name']), 'wb').write(data)
        if r['made_from'] and not good(r['name']):
            errors.append(f'{r["name"]}: could not be made from {r["made_from"]}')
    for e in errors:
        print(e, file=sys.stderr)
    missing = sum(r['fetch'] == 'not-available' for r in rows)
    total = len(rows) + len(broken)
    print(f'{total - missing - len(errors)} of {total} files in {dest}; '
          f'{missing} cannot be published, {len(errors)} failed')


if __name__ == '__main__':
    main()
