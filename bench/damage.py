"""damage.py : the damaged files of the broken-file test, made from pictures of the list.

    python3 damage.py pick FILES.tsv SRC_DIR N_CLASSIC N_HT OUT.tsv   choose sources and damage (once)
    python3 damage.py make BROKEN.tsv SRC_DIR OUT_DIR                remake every damaged file

Each row names its source picture (`made_from`, a file of the list, which fetch.py downloads) and
its damage, spelled out so the file can be remade byte for byte:
    cut N           keep the first N bytes
    flip A:B ...    flip bit B of byte A
    zero A+N        set N bytes from byte A to zero
    set A=V         set byte A to V (inside the main header)
    copy A+N@C      write a copy of the N bytes from A over the bytes from C
A remade file is checked against its name, the SHA-256 of its bytes.
"""

import csv
import hashlib
import os
import random
import sys

COLS = ['name', 'kind', 'group', 'bytes', 'source_url', 'licence', 'made_from', 'damage']


def apply(data, damage):
    b = bytearray(data)
    how, _, arg = damage.partition(' ')
    if how == 'cut':
        del b[int(arg):]
    elif how == 'flip':
        for p in arg.split():
            at, bit = map(int, p.split(':'))
            b[at] ^= 1 << bit
    elif how == 'zero':
        at, n = map(int, arg.split('+'))
        b[at:at + n] = bytes(n)
    elif how == 'set':
        at, v = map(int, arg.split('='))
        b[at] = v
    elif how == 'copy':
        src, dst = arg.split('@')
        at, n = map(int, src.split('+'))
        b[int(dst):int(dst) + n] = b[at:at + n]
    else:
        raise ValueError(damage)
    return bytes(b)


def header(data):
    """The main header of the codestream in `data`: from after SOC and SIZ's marker to the first SOT."""
    soc = data.find(b'\xff\x4f\xff\x51')
    sot = data.find(b'\xff\x90', soc + 4)
    return (soc + 4, sot) if 0 <= soc < sot else (0, min(len(data), 256))


def choose(data, rng):
    n = len(data)
    lo, hi = header(data)
    how = rng.choices(['cut', 'flip', 'zero', 'set', 'copy'], [30, 30, 15, 15, 10])[0]
    if how == 'cut':
        return f'cut {rng.randrange(lo, n)}'
    if how == 'flip':
        k = rng.choice([1, 2, 4, 8, 16, 64])
        return 'flip ' + ' '.join(f'{rng.randrange(hi, n)}:{rng.randrange(8)}' for _ in range(k))
    if how == 'zero':
        m = min(rng.choice([16, 256, 4096]), n - hi)
        return f'zero {rng.randrange(hi, n - m + 1)}+{m}'
    if how == 'set':
        return f'set {rng.randrange(lo, hi)}={rng.randrange(256)}'
    m = min(rng.choice([16, 256, 4096]), (n - hi) // 2)
    return f'copy {rng.randrange(hi, n - m)}+{m}@{rng.randrange(hi, n - m)}'


def pick(files, src, n_classic, n_ht, out):
    rows = [r for r in csv.DictReader(open(files), delimiter='\t') if int(r['bytes']) <= 1 << 20]
    rng = random.Random(2026)
    picked = []
    for kind, n in (('classic', n_classic), ('ht', n_ht)):
        pool = sorted((r for r in rows if r['kind'] == kind), key=lambda r: r['name'])
        # Spread over the groups: one of each group in turn.
        groups = {}
        for r in rng.sample(pool, len(pool)):
            groups.setdefault(r['group'], []).append(r)
        mine = []
        while len(mine) < n and any(groups.values()):
            for g in sorted(groups):
                if groups[g] and len(mine) < n:
                    mine.append(groups[g].pop())
        picked += mine
    need = [r['name'] for r in picked if not os.path.exists(os.path.join(src, r['name']))]
    if need:
        open(out + '.need', 'w').write(''.join(n + '\n' for n in need))
        sys.exit(f'{len(need)} sources missing from {src}: listed in {out}.need')
    seen = set()
    with open(out, 'w') as o:
        o.write('\t'.join(COLS) + '\n')
        for r in picked:
            data = open(os.path.join(src, r['name']), 'rb').read()
            while True:
                damage = choose(data, rng)
                bad = apply(data, damage)
                name = hashlib.sha256(bad).hexdigest() + os.path.splitext(r['name'])[1]
                if bad != data and name not in seen:
                    break
            seen.add(name)
            o.write('\t'.join([name, r['kind'], 'broken-made', str(len(bad)), '', r['licence'], r['name'],
                               damage]) + '\n')


def make(lst, src, dest):
    os.makedirs(dest, exist_ok=True)
    bad = 0
    for r in csv.DictReader(open(lst), delimiter='\t'):
        if r['group'] != 'broken-made':
            continue
        data = apply(open(os.path.join(src, r['made_from']), 'rb').read(), r['damage'])
        ok = hashlib.sha256(data).hexdigest() == r['name'].split('.')[0]
        bad += not ok
        open(os.path.join(dest, r['name']), 'wb').write(data)
        if not ok:
            print(f"{r['name']}: does not match its hash", file=sys.stderr)
    print(f'{bad} wrong')
    return bad


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['pick'] and len(a) == 6:
        pick(a[1], a[2], int(a[3]), int(a[4]), a[5])
    elif a[:1] == ['make'] and len(a) == 4:
        sys.exit(1 if make(a[1], a[2], a[3]) else 0)
    else:
        sys.exit(__doc__)
