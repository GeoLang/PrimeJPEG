"""run.py : the speed test, one JSON line per picture.

    python3 run.py open LIST OUT [SAVES]   every test on every picture of LIST (lines of files.tsv)
    python3 run.py broken LIST OUT         each decoder once on each (damaged) picture of LIST

Opening: the whole picture, a quarter of its width and height (--reduce 2) and a 1024x1024 region
in its middle, on 1 thread and on 8, each decoder once (after one untimed try of the whole picture
on 8 threads, which also finds the pictures it cannot open). Every decoder's picture is compared
with PrimeJPEG's. Saving (pictures named in SAVES): the picture saved 4 ways (classic and HT,
lossless and lossy to an eighth of PrimeJPEG's lossless size) by every encoder that can, once on 1
thread and once on 8; size, exactness or quality, and whether other decoders open PrimeJPEG's files.

Each run is one process started by harness/runner.c, timed from start to exit, its peak memory read
from the same run. Every command of a picture runs with the same total size of arguments and
environment, padded to a size that changes from picture to picture, so where the stack falls is the
same for every program and spreads evenly over the set. Runs are pinned: 1 thread to one core, 8 threads to eight cores. A run
that takes longer than its limit is stopped and marked `hang`. Resumes: pictures in OUT are kept.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

H = os.path.expanduser('~')
K = os.environ.get('KIT', H + '/k')
B = K + '/bin'
FILES = os.environ.get('FILES', H + '/files')
KDU_DIR = K + '/kakadu'
KDU, KDUC = KDU_DIR + '/kdu_buffered_expand', KDU_DIR + '/kdu_buffered_compress'
DROPIN = K + '/dropin'
W = '/dev/shm/run'
GUARD_OPEN, GUARD_SAVE, GUARD_BROKEN = 120, 600, 60
MAX_SAMPLES = 512 << 20
LOSSY_SHARE = 8
ENV_BASE = 6144


def topology():
    """The first logical CPU of each physical core, in order, and the other CPUs."""
    cores = {}
    for d in sorted(os.listdir('/sys/devices/system/cpu')):
        m = re.fullmatch(r'cpu(\d+)', d)
        if not m:
            continue
        t = f'/sys/devices/system/cpu/{d}/topology'
        key = (int(open(t + '/physical_package_id').read()), int(open(t + '/core_id').read()))
        cores.setdefault(key, []).append(int(m[1]))
    firsts = [min(v) for _, v in sorted(cores.items(), key=lambda kv: min(kv[1]))]
    rest = sorted(c for v in cores.values() for c in v if c not in firsts)
    return firsts, rest


FIRSTS, REST = topology()
CORES = {1: str(FIRSTS[1]), 8: ','.join(map(str, FIRSTS[:8]))}


class Cmd(list):
    """A command and the variables it adds to the environment."""

    def __init__(self, args, **env):
        super().__init__(args)
        self.env = env


def env_for(cmd, t, pad_to):
    e = {'PATH': '/usr/local/bin:/usr/bin:/bin', 'HOME': H, 'LANG': 'C',
         'THREADS': str(t), 'PRIMEJPEG_THREADS': str(t), 'RAYON_NUM_THREADS': str(t)}
    e.update(getattr(cmd, 'env', {}))
    used = sum(len(k) + len(v) + 2 for k, v in e.items()) + sum(len(a) + 1 for a in cmd)
    e['PAD'] = 'x' * max(0, pad_to - used - 5)
    return e


def run(cmd, t, pad_to, limit):
    """One run, through harness/runner.c: ('ok' | 'exitN' | 'sigN' | 'hang', milliseconds, peak KiB)."""
    out = subprocess.run([B + '/runner', CORES[t], str(limit)] + list(cmd), env=env_for(cmd, t, pad_to),
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.split()
    if not out or out[0] != 'ok':
        return (out[0] if out else 'runner'), None, None
    return 'ok', round(float(out[1]), 2), int(out[2])


def kdu_threads(t):
    return ['-num_threads', '0' if t == 1 else str(t)]


def decoders(f, kind, t, view):
    """name -> command for opening f; view is {} | {'reduce': n} | {'region': (x, y, w, h)}."""
    ours, kdu = [], []
    if 'reduce' in view:
        ours, kdu = ['--reduce', str(view['reduce'])], ['-reduce', str(view['reduce'])]
    if 'region' in view:
        x, y, w, h = view['region']
        ours, kdu = ['--region', f'{x},{y},{w},{h}'], ['-int_region', f'{{{y},{x}}},{{{h},{w}}}']
    d = {
        'primejpeg': [B + '/pgxdump', f, '--engine'] + ours,
        'kakadu-fastest': Cmd([KDU, '-i', f] + kdu_threads(t) + kdu + ['-fastest'], LD_LIBRARY_PATH=KDU_DIR),
        'openjpeg': [B + '/opj_h', f, '--engine'] + ours,
        'primejpeg-openjp2': Cmd([B + '/opj_h', f, '--engine'] + ours, LD_LIBRARY_PATH=DROPIN),
        'grok': [B + '/grk_h', f, '--engine'] + ours,
        'openhtj2k': [B + '/ohtj_h', f, '--engine'] + ours,
        'j2k': [B + '/j2k_h', f, '--engine'] + ours,
    }
    if not os.path.exists(KDU):
        del d['kakadu-fastest']
    # OpenJPH has no threads and no region decoding; hayro has no threads, no reduce, no region
    # and no HTJ2K.
    if kind == 'ht' and t == 1 and 'region' not in view:
        d['openjph'] = [B + '/ojph_h', f, '--engine'] + ours
    if kind == 'classic' and t == 1 and not view:
        d['hayro'] = [B + '/hayro_h', f, '--engine']
    return d


def pgx(p):
    d = open(p, 'rb').read()
    nl = d.index(b'\n')
    m = re.match(rb'PG\s+(ML|LM)\s*([+-]?)\s*(\d+)\s+(\d+)\s+(\d+)', d[:nl])
    depth, w, h = int(m[3]), int(m[4]), int(m[5])
    n = 1 if depth <= 8 else 2 if depth <= 16 else 4
    t = ('>' if m[1] == b'ML' else '<') + ('i' if m[2] == b'-' else 'u') + str(n)
    return np.frombuffer(d, dtype=t, count=w * h, offset=nl + 1).reshape(h, w), depth, m[2] == b'-'


def comps(stem):
    out, i = [], 0
    while os.path.exists(f'{stem}_{i}.pgx'):
        out.append(f'{stem}_{i}.pgx')
        i += 1
    return out


def kdu_raw(path, shape, depth, signed):
    a = np.fromfile(path, dtype='<' + ('i' if signed else 'u') + ('1' if depth <= 8 else '2'))
    return a.reshape(shape) if a.size == shape[0] * shape[1] else None


def diff(a, b):
    if a.shape != b.shape:
        return 'size-differs'
    if np.array_equal(a, b):
        return 0
    return int(np.abs(a.astype(np.int64) - b.astype(np.int64)).max())


def verdict(peaks):
    bad = [p for p in peaks if isinstance(p, str)]
    if bad:
        return bad[0]
    m = max(peaks) if peaks else 0
    return 'same' if m == 0 else f'peak{m}'


def upsampled(a, b):
    """a is b's component filled in to a whole number of times its size."""
    return all(x > y and x % y == 0 for x, y in zip(a.shape, b.shape) if x != y)


def to8(a, depth, signed):
    """A component as 8 bits, the way a decoder that only gives 8 bits would show it."""
    v = a.astype(np.int64) + ((1 << (depth - 1)) if signed else 0)
    if depth > 8:
        v = v >> (depth - 8)
    elif depth < 8:
        v = (v * 255 + ((1 << depth) - 1) // 2) // ((1 << depth) - 1)
    return v.astype(np.uint8)


def check(f, kind, status, rec, pad):
    """Every decoder's picture against PrimeJPEG's; PrimeJPEG's kept for saving."""
    d = W + '/dec'
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    st, _, _ = run([B + '/pgxdump', f, d + '/ours'], 8, pad, GUARD_OPEN * 5)
    if st != 'ok':
        rec['check'] = {'primejpeg': st}
        return None
    ref = [pgx(p) for p in comps(d + '/ours')]
    res = {'primejpeg': 'ok'}
    tools = {'openjpeg': [B + '/opj_h'], 'primejpeg-openjp2': Cmd([B + '/opj_h'], LD_LIBRARY_PATH=DROPIN),
             'grok': [B + '/grk_h'], 'openhtj2k': [B + '/ohtj_h'], 'j2k': [B + '/j2k_h'],
             'openjph': [B + '/ojph_h'], 'hayro': [B + '/hayro_h']}
    for name, exe in tools.items():
        if status.get(name) != 'ok':
            continue
        cmd = Cmd(list(exe) + [f, f'{d}/{name}'], **getattr(exe, 'env', {}))
        st, _, _ = run(cmd, 8, pad, GUARD_OPEN * 5)
        if st != 'ok':
            res[name] = st
            continue
        o = comps(f'{d}/{name}')
        try:
            outs = [pgx(p) for p in o]
            if name == 'hayro' and (len(o) != len(ref) or any(r[1] > 8 for r in ref)):
                # hayro gives 8-bit colour channels: compared only where they are the coded ones.
                res[name] = 'not-compared'
            elif len(o) != len(ref):
                res[name] = f'components {len(o)}/{len(ref)}'
            elif any(dep != r[1] and name != 'hayro' or a.shape != r[0].shape and upsampled(a, r[0])
                     for (a, dep, _), r in zip(outs, ref)):
                # j2k and hayro apply palettes and fill in sub-sampled components themselves.
                res[name] = 'converted'
            else:
                want = [to8(*r) if name == 'hayro' else r[0] for r in ref]
                res[name] = verdict([diff(a, q) for (a, _, _), q in zip(outs, want)])
        except Exception:
            res[name] = 'unreadable-output'
        for p in o:
            os.remove(p)
    if status.get('kakadu-fastest') == 'ok' and max(r[1] for r in ref) <= 16:
        outs = [f'{d}/k_{i}.raw' for i in range(len(ref))]
        cmd = Cmd([KDU, '-i', f, '-num_threads', '8', '-fastest', '-o', ','.join(outs), '-little_endian'],
                  LD_LIBRARY_PATH=KDU_DIR)
        st, _, _ = run(cmd, 8, pad, GUARD_OPEN * 5)
        if st != 'ok':
            res['kakadu-fastest'] = st
        else:
            peaks = []
            for p, (a, dep, sg) in zip(outs, ref):
                k = kdu_raw(p, a.shape, dep, sg)
                peaks.append('size-differs' if k is None else diff(k, a))
            res['kakadu-fastest'] = verdict(peaks)
        for p in outs:
            if os.path.exists(p):
                os.remove(p)
    rec['check'] = res
    return ref


def psnr(a, b, depth):
    e = np.mean([np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2) for x, y in zip(a, b)])
    return 999.0 if e == 0 else round(10 * np.log10(((1 << depth) - 1) ** 2 / e), 3)


def encoders(way, s, geo, raw, dims, ratio, t, plus):
    """name -> command that saves the picture one of the 4 ways, at RATIO (0: lossless)."""
    w, h, c, depth, signed, each = dims
    out = f'{s}/%s.j2c'
    ht = way.startswith('ht')
    planar = geo[0]
    # The same bits-per-pixel target Kakadu is given.
    mode = ['--lossless'] if ratio == 0 else ['--irreversible', '--rate', f'{c * depth / ratio:.6f}']
    kdu = Cmd([KDUC, '-i', ','.join(each), '-little_endian', f'Sdims={{{h},{w}}}', f'Nprecision={{{depth}}}',
               f'Nsigned={{{"yes" if signed else "no"}}}', '-quiet', '-no_weights'] + kdu_threads(t),
              LD_LIBRARY_PATH=KDU_DIR)
    kdu += ['Creversible=yes'] if ratio == 0 else ['-rate', f'{c * depth / ratio:.6f}']
    hexa = [str(ratio)] + (['ht'] if ht else [])
    d = {}
    if not ht:
        d['primejpeg'] = [B + '/primejpeg', 'encode', planar, out % 'primejpeg', *raw, *mode]
    elif plus:
        d['primejpeg'] = [B + '/primejpeg-plus', 'encode', planar, out % 'primejpeg', *raw, *mode, '--ht']
    if os.path.exists(KDUC):
        k = Cmd(list(kdu) + (['Cmodes=HT'] if ht else []), **kdu.env)
        if ht and ratio:
            k += ['Cplex={6,EST,0.25,0}']
        d['kakadu'] = Cmd(list(k) + ['-o', out % 'kakadu'], **kdu.env)
    if not ht:
        d['openjpeg'] = [B + '/opj_e'] + geo + [out % 'openjpeg', str(ratio)]
    if not (ht and ratio):
        d['grok'] = [B + '/grk_e'] + geo + [out % 'grok'] + hexa
    if ht and ratio == 0 and t == 1:
        d['openjph'] = [B + '/ojph_e'] + geo + [out % 'openjph', '0', 'ht']
    d['openhtj2k'] = [B + '/ohtj_e'] + geo + [out % 'openhtj2k'] + hexa
    d['j2k'] = [B + '/j2k_h'] + geo + [out % 'j2k'] + hexa
    return d


def elsewhere(path, ours, planes, lossless, depth, signed, ht, pad):
    """PrimeJPEG's file opened by other decoders: lossless must give back the input, lossy our picture."""
    want = planes if lossless else ours
    out = {}
    x = W + '/x'
    shutil.rmtree(x, ignore_errors=True)
    os.makedirs(x)
    others = {'openjpeg': [B + '/opj_h'], 'grok': [B + '/grk_h'], 'openhtj2k': [B + '/ohtj_h']}
    if ht:
        others['openjph'] = [B + '/ojph_h']
    for name, exe in others.items():
        st, _, _ = run(exe + [path, x + '/o'], 8, pad, GUARD_SAVE)
        o = comps(x + '/o')
        if st != 'ok':
            out[name] = st
        elif len(o) != len(want):
            out[name] = 'components'
        else:
            out[name] = verdict([diff(pgx(p)[0], q) for p, q in zip(o, want)])
        for p in o:
            os.remove(p)
    if os.path.exists(KDU):
        outs = [f'{x}/k_{i}.raw' for i in range(len(want))]
        cmd = Cmd([KDU, '-i', path, '-num_threads', '8', '-o', ','.join(outs), '-little_endian'], LD_LIBRARY_PATH=KDU_DIR)
        st, _, _ = run(cmd, 8, pad, GUARD_SAVE)
        if st != 'ok':
            out['kakadu'] = st
        else:
            peaks = []
            for p, q in zip(outs, want):
                k = kdu_raw(p, q.shape, depth, signed)
                peaks.append('size-differs' if k is None else diff(k, q))
            out['kakadu'] = verdict(peaks)
    shutil.rmtree(x, ignore_errors=True)
    return out


def saves(ref, rec, plus, pad, order):
    planes = [r[0] for r in ref]
    depth, signed = ref[0][1], ref[0][2]
    h, w = planes[0].shape
    c = len(planes)
    why = None
    if any(p.shape != planes[0].shape for p in planes) or any(r[1] != depth or r[2] != signed for r in ref):
        why = 'mixed-components'
    elif depth > 16:
        why = 'deeper-than-16'
    elif w * h * c > MAX_SAMPLES:
        why = 'too-big'
    if why:
        rec['save'] = why
        return
    s = W + '/save'
    shutil.rmtree(s, ignore_errors=True)
    os.makedirs(s)
    dt = ('<i' if signed else '<u') + ('1' if depth <= 8 else '2')
    each = [f'{s}/c{i}.rawl' for i in range(c)]
    for p, name in zip(planes, each):
        p.astype(dt).tofile(name)
    planar = s + '/all.rawl'
    with open(planar, 'wb') as o:
        for name in each:
            with open(name, 'rb') as i:
                shutil.copyfileobj(i, o)
    geo = [planar, str(w), str(h), str(c), str(depth), str(int(signed))]
    raw = ['--raw', f'{w},{h},{c},{depth},{"s" if signed else "u"},le']
    dims = (w, h, c, depth, signed, each)
    res = {}
    for way in ('lossless', 'lossy', 'ht-lossless', 'ht-lossy'):
        ratio = 0
        if way.endswith('lossy'):
            ll = res.get('lossless', {}).get('primejpeg', {}).get('bytes')
            if not ll:
                continue
            ratio = res['lossy_ratio'] = round(c * w * h * depth / 8 * LOSSY_SHARE / ll, 4)
        r = res[way] = {}
        for t in (1, 8):
            enc = encoders(way, s, geo, raw, dims, ratio, t, plus)
            for name in rotate(list(enc), order):
                e = r.setdefault(name, {})
                st, ms, kb = run(enc[name], t, pad, GUARD_SAVE)
                e[f't{t}'] = ms if st == 'ok' else st
                if st == 'ok':
                    e[f'kb{t}'] = kb
        for name, e in r.items():
            path = f'{s}/{name}.j2c'
            if not os.path.exists(path) or not any(isinstance(e.get(k), float) for k in ('t1', 't8')):
                continue
            e['bytes'] = os.path.getsize(path)
            q = W + '/q'
            shutil.rmtree(q, ignore_errors=True)
            os.makedirs(q)
            st, _, _ = run([B + '/pgxdump', path, q + '/o'], 8, pad, GUARD_SAVE)
            if st != 'ok':
                e['reopen'] = st
            else:
                back = [pgx(p)[0] for p in comps(q + '/o')]
                if len(back) != c or any(b.shape != planes[0].shape for b in back):
                    e['reopen'] = 'size-differs'
                elif ratio == 0:
                    e['exact'] = all(np.array_equal(b, p) for b, p in zip(back, planes))
                else:
                    e['psnr'] = psnr(planes, back, depth)
                if name == 'primejpeg' and 'reopen' not in e:
                    e['opened_by'] = elsewhere(path, back, planes, ratio == 0, depth, signed, way.startswith('ht'), pad)
            shutil.rmtree(q, ignore_errors=True)
            os.remove(path)
    rec['save'] = res
    shutil.rmtree(s, ignore_errors=True)


def rotate(names, k):
    k %= max(1, len(names))
    return names[k:] + names[:k]


def picture(line, cols, saveset, plus):
    row = dict(zip(cols, line.rstrip('\n').split('\t')))
    name, kind = row['name'], row['kind']
    f = f'{FILES}/{name}'
    w, h = int(row['width']), int(row['height'])
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    pad = ENV_BASE + (seed % 256) * 16
    rec = {'name': name, 'kind': kind, 'group': row.get('group', ''), 'pad': pad}
    t0 = time.time()
    probe = decoders(f, kind, 8, {})
    probe.update({k: v for k, v in decoders(f, kind, 1, {}).items() if k in ('openjph', 'hayro')})
    status = {}
    for n in rotate(sorted(probe), seed):
        status[n] = run(probe[n], 1 if n in ('openjph', 'hayro') else 8, pad, GUARD_OPEN)[0]
    rec['open'] = status
    views = {'full': {}, 'reduce2': {'reduce': 2}}
    if w >= 2048 and h >= 2048:
        views['region'] = {'region': ((w - 1024) // 2, (h - 1024) // 2, 1024, 1024)}
    for v, view in views.items():
        r = rec[v] = {}
        for t in (1, 8):
            dec = decoders(f, kind, t, view)
            for n in rotate(sorted(dec), seed + t):
                if status.get(n) != 'ok':
                    continue
                st, ms, kb = run(dec[n], t, pad, GUARD_OPEN)
                e = r.setdefault(n, {})
                e[f't{t}'] = ms if st == 'ok' else st
                if st == 'ok':
                    e[f'kb{t}'] = kb
    rec['sec_open'] = round(time.time() - t0, 1)
    t0 = time.time()
    try:
        ref = check(f, kind, status, rec, pad)
        if ref and name in saveset:
            saves(ref, rec, plus, pad, seed)
    except MemoryError:
        rec['save'] = 'out-of-memory'
    rec['sec_rest'] = round(time.time() - t0, 1)
    shutil.rmtree(W + '/dec', ignore_errors=True)
    return rec


def broken(line, cols):
    row = dict(zip(cols, line.rstrip('\n').split('\t')))
    name = row['name']
    f = f'{FILES}/{name}'
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    pad = ENV_BASE + (seed % 256) * 16
    rec = {'name': name, 'kind': row.get('kind', ''), 'pad': pad, 'open': {}}
    # Every decoder on every file, whatever kind of coding the file claims.
    dec = {**decoders(f, 'ht', 1, {}), **decoders(f, 'classic', 1, {})}
    for n in rotate(sorted(dec), seed):
        st, ms, kb = run(dec[n], 1, pad, GUARD_BROKEN)
        rec['open'][n] = {'status': st, 'ms': ms, 'kb': kb}
    return rec


def main():
    mode, lst, out = sys.argv[1], sys.argv[2], sys.argv[3]
    saveset = set(open(sys.argv[4]).read().split()) if len(sys.argv) > 4 else set()
    plus = os.path.exists(B + '/primejpeg-plus')
    os.sched_setaffinity(0, set(REST[:1] or FIRSTS[:1]))
    done = set()
    if os.path.exists(out):
        kept = []
        for l in open(out):
            try:
                done.add(json.loads(l)['name'])
                kept.append(l)
            except ValueError:
                pass
        with open(out, 'w') as o:
            o.writelines(kept)
    os.makedirs(W, exist_ok=True)
    lines = open(lst).read().splitlines(True)
    cols = lines[0].rstrip('\n').split('\t')
    with open(out, 'a') as o:
        for line in lines[1:]:
            name = line.split('\t', 1)[0]
            if name in done:
                continue
            rec = picture(line, cols, saveset, plus) if mode == 'open' else broken(line, cols)
            o.write(json.dumps(rec, separators=(',', ':')) + '\n')
            o.flush()
    shutil.rmtree(W, ignore_errors=True)


if __name__ == '__main__':
    main()
