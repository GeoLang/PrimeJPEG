"""tables.py [RESULTS] : the README's benchmark tables, in Markdown, from the results files.

    python3 bench/tables.py                 # bench/results
    python3 bench/tables.py ~/my-results    # your own run: CHIP.jsonl[.gz] and CHIP-broken.jsonl[.gz]

Every time is the total over the pictures that every program in that row finished, so each row
compares the same work. A program that does not do a test is left out of its table.
"""

import glob
import gzip
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
CHIPS = (('amd', 'AMD'), ('intel', 'Intel'))
DEC = [('primejpeg', 'PrimeJPEG'), ('primejpeg-openjp2', 'PrimeJPEG as OpenJPEG'), ('kakadu-fastest', 'Kakadu'),
       ('openjpeg', 'OpenJPEG'), ('grok', 'Grok'), ('openjph', 'OpenJPH'), ('openhtj2k', 'OpenHTJ2K'),
       ('j2k', 'j2k'), ('hayro', 'hayro')]
ENC = [('primejpeg', 'PrimeJPEG'), ('kakadu', 'Kakadu'), ('openjpeg', 'OpenJPEG'), ('grok', 'Grok'),
       ('openjph', 'OpenJPH'), ('openhtj2k', 'OpenHTJ2K'), ('j2k', 'j2k')]
OURS = ('primejpeg', 'primejpeg-openjp2')
MATCH = ('same', 'peak1')


def load(name):
    for p in (f'{D}/{name}.jsonl', f'{D}/{name}.jsonl.gz'):
        if os.path.exists(p):
            with (gzip.open if p.endswith('.gz') else open)(p, 'rt') as f:
                return [json.loads(l) for l in f]
    # A run split over machines: shard-K-CHIP.jsonl.
    return [json.loads(l) for p in sorted(glob.glob(f'{D}/shard-*-{name}.jsonl')) for l in open(p)]


recs = {c: load(c) for c, _ in CHIPS}
broken = {c: load(f'{c}-broken') for c, _ in CHIPS}
# A run on one kind of machine only.
CHIPS = tuple((c, n) for c, n in CHIPS if recs[c])
ONE = CHIPS[-1][0]
num = lambda v: isinstance(v, (int, float))


def official(name):
    """The published name of a file of the list, from its address."""
    with open(os.path.join(HERE, 'files.tsv')) as f:
        for line in f:
            row = line.rstrip('\n').split('\t')
            if row[0] == name:
                return row[12].split('#')[0].rsplit('/', 1)[-1]
    return name[:12]


def table(title, cols, rows, note=''):
    """rows: (label, {program: text}); columns no row fills are left out."""
    cols = [(k, h) for k, h in cols if any(k in v for _, v in rows)]
    bold = lambda k, s: f'**{s}**' if k in OURS else s
    print(f'\n#### {title}\n')
    print('| | ' + ' | '.join(bold(k, h) for k, h in cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for label, v in rows:
        print(f'| {label} | ' + ' | '.join(bold(k, v[k]) if k in v else '–' for k, _ in cols) + ' |')
    if note:
        print('\n> [!NOTE]\n> ' + note)


def secs(x):
    return f'{x / 1000:,.0f} s' if x >= 9500 else f'{x / 1000:,.1f} s'


def opening(view, kinds):
    rows, count = [], set()
    for chip, name in CHIPS:
        rs = [r for r in recs[chip] if r['kind'] in kinds]
        for t, tl in (('t1', '1 thread'), ('t8', '8 threads')):
            progs = [k for k, _ in DEC if any(num(r.get(view, {}).get(k, {}).get(t)) for r in rs)]
            common = [r for r in rs if all(num(r.get(view, {}).get(k, {}).get(t)) for k in progs)]
            count.add(len(common))
            rows.append((f'{name}, {tl}', {k: secs(sum(r[view][k][t] for r in common)) for k in progs}))
    return rows, max(count)


print('### Opening pictures')
print('\nTotal seconds; fewer is better.')
for view, kinds, title, note in (
        ('full', ('classic',), 'Whole pictures, classic files',
         'OpenJPH opens only HTJ2K files. hayro has no threads.'),
        ('full', ('ht',), 'Whole pictures, HTJ2K files',
         'hayro does not open HTJ2K files. OpenJPH has no threads.'),
        ('reduce2', ('classic',), 'A quarter of the size, classic files',
         'A quarter of the width and height. hayro cannot open smaller sizes.'),
        ('reduce2', ('ht',), 'A quarter of the size, HTJ2K files',
         'A quarter of the width and height. OpenJPH has no threads.'),
        ('region', ('classic', 'ht'), 'A 1024 x 1024 area',
         'From the middle of each picture of 2048 x 2048 or more. OpenJPH and hayro cannot open areas.')):
    rows, n = opening(view, kinds)
    table(f'{title} ({n:,} pictures)', DEC, rows, note)

# Memory, opening and agreement, on one run (the other gives the same).
r0 = recs[ONE]
mem, opened, agree = {}, {}, {}
for k, _ in DEC:
    ks = [r['full'][k]['kb1'] for r in r0 if num(r.get('full', {}).get(k, {}).get('kb1'))]
    if ks:
        mem[k] = f'{statistics.median(ks) / 1024:,.0f} MB'
    tried = [r for r in r0 if k in r['open']]
    if tried:
        opened[k] = f'{sum(r["open"][k] == "ok" for r in tried):,} of {len(tried):,}'
# Each decoder's picture is compared with PrimeJPEG's. Where most of the others match PrimeJPEG,
# a decoder agrees with most of them when it matches PrimeJPEG too.
others = [k for k, _ in DEC if k not in OURS]
split, n_ours = [], 0
tally = {k: [0, 0] for k, _ in DEC}
for r in r0:
    votes = {k: v in MATCH for k, v in r.get('check', {}).items()
             if k in others and (v in MATCH or v.startswith('peak') or v.startswith('components'))}
    if votes and sum(votes.values()) * 2 > len(votes):
        n_ours += 1
        for k, v in r.get('check', {}).items():
            if k == 'primejpeg' or k not in tally or v in ('not-compared', 'converted') or r['open'].get(k) != 'ok':
                continue
            tally[k][1] += 1
            tally[k][0] += v in MATCH
    elif votes:
        split.append(r['name'])
agree['primejpeg'] = f'{n_ours:,} of {len(r0):,}'
for k, (a, b) in tally.items():
    if b and k != 'primejpeg':
        agree[k] = f'{a:,} of {b:,}'
table('Memory and accuracy', DEC,
      [('Peak memory', mem), ('Pictures opened', opened), ('Same picture as the others', agree)],
      'Peak memory is the typical (median) peak while opening a whole picture on 1 thread. "Same '
      'picture as the others" counts the pictures where a decoder matches most of the other decoders '
      'to within one shade. OpenJPH opens only HTJ2K files and hayro only classic files; hayro always '
      'gives back 8-bit pictures, so it is compared only where those are the picture as coded. On 2 '
      f'official test files, {" and ".join(f"`{official(n)}`" for n in split)}, the decoders split into '
      'two groups, so those 2 are left out of the other decoders\' counts.')

print('\n### Saving pictures')
print('\nTotal seconds; fewer is better. Lossless files must give back every sample exactly; lossy '
      'files are made to the same size, and quality is the PSNR against the original (higher is better).')
SAVES = (('lossless', 'Classic lossless'), ('lossy', 'Classic lossy'), ('ht-lossless', 'HTJ2K lossless'),
         ('ht-lossy', 'HTJ2K lossy'))
for way, title in SAVES:
    rows, n = [], set()
    size, quality, fails = {}, {}, {}
    for chip, name in CHIPS:
        ws = [r['save'][way] for r in recs[chip] if isinstance(r.get('save'), dict) and isinstance(r['save'].get(way), dict)]
        names = sorted({e for w in ws for e in w})
        ok = lambda w, e: e in w and num(w[e].get('t1')) and (num(w[e].get('t8')) or e == 'openjph')
        common = [w for w in ws if all(ok(w, e) for e in names)]
        n.add(len(common))
        for t, tl in (('t1', '1 thread'), ('t8', '8 threads')):
            rows.append((f'{name}, {tl}', {e: secs(sum(w[e][t] for w in common))
                                            for e in names if not (e == 'openjph' and t == 't8')}))
        if chip == ONE:
            if 'lossless' in way:
                size = {e: f'{sum(w[e]["bytes"] for w in common) / 1e6:,.0f} MB' for e in names}
            else:
                q = [w for w in common if all(num(w[e].get('psnr')) and w[e]['psnr'] < 900 for e in names)]
                quality = {e: f'{sum(w[e]["psnr"] for w in q) / len(q):.2f} dB' for e in names}
        for e in names:
            fails[e] = fails.get(e, 0) + sum(1 for w in ws if e in w for k in ('t1', 't8') if isinstance(w[e].get(k), str))
    if 'lossless' in way:
        rows.append(('Total size', size))
    else:
        rows.append(('Average quality', quality))
    rows.append(('Failed or crashed', {e: str(v) for e, v in fails.items()}))
    # HTJ2K saving is PrimeJPEG Plus.
    cols = [(k, 'PrimeJPEG Plus' if k == 'primejpeg' and way.startswith('ht') else h) for k, h in ENC]
    note = 'Failed or crashed counts runs on both machines, on 1 and 8 threads.'
    if way.startswith('ht'):
        note = 'HTJ2K saving is part of PrimeJPEG Plus. ' + note
    if way == 'ht-lossless':
        note += ' OpenJPH has no threads.'
    if way == 'ht-lossy':
        note += ' Grok and OpenJPH cannot save HTJ2K to a size.'
    table(f'{title} ({max(n):,} pictures)', cols, rows, note)

print('\n### Damaged files')
rows = []
for chip, name in CHIPS:
    if not broken[chip]:
        continue
    for what, test in (('crashed', lambda s: s.startswith('sig')), ('hung', lambda s: s == 'hang')):
        rows.append((f'{name}: {what}', {k: str(sum(test(r['open'][k]['status']) for r in broken[chip] if k in r['open']))
                                         for k, _ in DEC if any(k in r['open'] for r in broken[chip])}))
shown = {k: f'{sum(r["open"][k]["status"] == "ok" for r in broken[ONE] if k in r["open"]):,}'
         for k, _ in DEC if any(k in r['open'] for r in broken[ONE])}
rows.append(('Showed a picture', shown))
table(f'{len(broken[ONE]):,} damaged files', DEC, rows,
      'Each decoder once on each file, on one thread. "Showed a picture" counts the files a decoder '
      'turned into a picture rather than an error.')
