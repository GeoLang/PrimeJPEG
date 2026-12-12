"""charts.py [RESULTS] : the README's benchmark charts in bench/charts, white and dark (NAME-dark), from
the same results as tables.py: SVG files, and PNG files at twice the size when Google Chrome is
installed to draw them (so the lettering is the same for every reader).

    python3 bench/charts.py                 # bench/results
"""

import gzip
import json
import math
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
OUT = os.path.join(HERE, 'charts')
OURS = ('primejpeg', 'primejpeg-openjp2')
NAMES = {'primejpeg': 'PrimeJPEG', 'primejpeg-openjp2': 'PrimeJPEG as OpenJPEG', 'kakadu-fastest': 'Kakadu',
         'kakadu': 'Kakadu', 'openjpeg': 'OpenJPEG', 'grok': 'Grok', 'openjph': 'OpenJPH',
         'openhtj2k': 'OpenHTJ2K', 'j2k': 'j2k', 'hayro': 'hayro'}
DEC = ['primejpeg', 'primejpeg-openjp2', 'kakadu-fastest', 'openjpeg', 'grok', 'openjph', 'openhtj2k', 'j2k', 'hayro']
ENC = ['primejpeg', 'kakadu', 'openjpeg', 'grok', 'openjph', 'openhtj2k', 'j2k']
num = lambda v: isinstance(v, (int, float))


def load(name):
    p = f'{D}/{name}.jsonl.gz'
    with (gzip.open(p, 'rt') if os.path.exists(p) else open(f'{D}/{name}.jsonl')) as f:
        return [json.loads(l) for l in f]


recs = {c: load(c) for c in ('amd', 'intel')}
broken = {c: load(f'{c}-broken') for c in ('amd', 'intel')}

# ---- figures, counted exactly as tables.py counts them ----


def opening(chip, kind, t):
    rs = [r for r in recs[chip] if r['kind'] == kind]
    progs = [k for k in DEC if any(num(r['full'].get(k, {}).get(t)) for r in rs)]
    common = [r for r in rs if all(num(r['full'].get(k, {}).get(t)) for k in progs)]
    return {k: sum(r['full'][k][t] for r in common) / 1000 for k in progs}, len(common)


def saves(chip, way):
    ws = [r['save'][way] for r in recs[chip] if isinstance(r.get('save'), dict) and isinstance(r['save'].get(way), dict)]
    names = [e for e in ENC if any(e in w for w in ws)]
    ok = lambda w, e: e in w and num(w[e].get('t1')) and (num(w[e].get('t8')) or e == 'openjph')
    return [w for w in ws if all(ok(w, e) for e in names)], names


def saving(chip, way, t):
    common, names = saves(chip, way)
    return {e: sum(w[e][t] for w in common) / 1000 for e in names if not (e == 'openjph' and t == 't8')}, len(common)


def quality(way):
    common, names = saves('intel', way)
    q = [w for w in common if all(num(w[e].get('psnr')) and w[e]['psnr'] < 900 for e in names)]
    return {e: sum(w[e]['psnr'] for w in q) / len(q) for e in names}


# ---- drawing ----

THEMES = {
    'light': dict(bg='#ffffff', text='#111111', value='#333333', sub='#444444', faint='#8a8a8a',
                  grid='#e6e6e6', ours='#2979d6', ours2='#8ab8ee', rival='#c5c4c0'),
    'dark': dict(bg='#0d1117', text='#f0f0f0', value='#dddddd', sub='#c9cdd2', faint='#8b9096',
                 grid='#2a2f36', ours='#3b89e6', ours2='#1f5fae', rival='#4b4e56'),
}
FONT = "Helvetica, 'Helvetica Neue', Arial, sans-serif"
LANG = {'primejpeg': 'Rust', 'primejpeg-openjp2': 'Rust', 'kakadu-fastest': 'C++', 'kakadu': 'C++',
        'openjpeg': 'C', 'grok': 'C++', 'openjph': 'C++', 'openhtj2k': 'C++', 'j2k': 'Rust', 'hayro': 'Rust'}
W, M, NAMEW, ROW, BAR = 1000, 40, 196, 54, 30


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def ticks(top, whole=False):
    """About four round steps up to `top`; whole numbers only for counts."""
    raw = top / 4
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw and not (whole and m * mag % 1))
    return [step * i for i in range(int(top / step) + 2) if step * i <= top * 1.02]


def value(v, unit):
    if unit == 's':
        return f'{v:,.0f} s' if v >= 9.5 else f'{v:.1f} s'
    if unit == 'dB':
        return f'{v:.2f} dB'
    return f'{v:,.0f}'


def tick(m, unit):
    return f'{m:,.0f}' if m >= 10 or m == int(m) else f'{m:g}'


def panel(x, y, w, heading, vals, unit, th, better, axis):
    """Bars of `vals` {program: value}, best first, in simdjson's manner. Returns (svg, height)."""
    # Values that print the same are a tie, and a tie lists ours first.
    order = sorted(sorted(vals, key=lambda k: k not in OURS), key=lambda k: float(value(vals[k], unit).split()[0].replace(',', '')),
                   reverse=(better == 'more'))
    out = []
    top = y
    if heading:
        out.append(f'<text x="{x}" y="{y + 20}" font-size="20" fill="{th["text"]}">{esc(heading)}</text>')
        top = y + 38
    zero = x + NAMEW + 14
    area = w - NAMEW - 14 - 110
    big = max(vals.values()) or 1
    marks = ticks(big, whole=unit == 'n')
    scale = area / max(marks[-1], big)
    bottom = top + len(order) * ROW
    for m in marks:
        gx = zero + m * scale
        out.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{bottom}" stroke="{th["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{bottom + 20}" font-size="13" text-anchor="middle" fill="{th["faint"]}">'
                   f'{esc(tick(m, unit))}</text>')
    out.append(f'<line x1="{zero}" y1="{top}" x2="{zero}" y2="{bottom}" stroke="{th["grid"]}" stroke-width="1.5"/>')
    for i, k in enumerate(order):
        by = top + i * ROW + (ROW - BAR) / 2
        colour = th['ours'] if k == 'primejpeg' else th['ours2'] if k in OURS else th['rival']
        out.append(f'<text x="{zero - 14}" y="{by + 15}" font-size="17" text-anchor="end" fill="{th["text"]}">'
                   f'{esc(NAMES[k])}</text>')
        out.append(f'<text x="{zero - 14}" y="{by + 31}" font-size="12" text-anchor="end" fill="{th["faint"]}">'
                   f'{esc(LANG[k])}</text>')
        v = vals[k]
        bw = max(v * scale, 2 if v else 0)
        if bw:
            out.append(f'<rect x="{zero}" y="{by:.1f}" width="{bw:.1f}" height="{BAR}" rx="2" fill="{colour}"/>')
        out.append(f'<text x="{zero + bw + 8:.1f}" y="{by + BAR / 2 + 6:.1f}" font-size="17" fill="{th["value"]}">'
                   f'{esc(value(v, unit))}</text>')
    out.append(f'<text x="{zero + area / 2:.1f}" y="{bottom + 46}" font-size="14" text-anchor="middle" '
               f'fill="{th["sub"]}">{esc(axis)}</text>')
    return '\n'.join(out), bottom + 50 - y


def chart(name, title, sub1, sub2, axis, panels, unit):
    """panels: [(heading, {program: value}, better)], one under another."""
    for theme, th in THEMES.items():
        y = 156
        body = []
        for heading, vals, better in panels:
            svg, h = panel(M, y, W - 2 * M, heading, vals, unit, th, better, axis)
            body.append(svg)
            y += h + 30
        height = int(y + 4)
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" '
               f'font-family="{FONT}">',
               f'<rect width="{W}" height="{height}" fill="{th["bg"]}"/>',
               f'<text x="{M}" y="62" font-size="34" fill="{th["text"]}">{esc(title)}</text>',
               f'<text x="{M}" y="96" font-size="16" fill="{th["sub"]}">{esc(sub1)}</text>',
               f'<text x="{M}" y="122" font-size="14" fill="{th["faint"]}">{esc(sub2)}</text>']
        svg += body
        svg.append('</svg>\n')
        path = os.path.join(OUT, f'{name}{"-dark" if theme == "dark" else ""}.svg')
        with open(path, 'w') as f:
            f.write('\n'.join(svg))
        png(path, height)


CHROME = next((c for c in ('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                           shutil.which('google-chrome') or '', shutil.which('chromium') or '') if c and os.path.exists(c)), None)


def png(svg, height):
    """The SVG drawn at twice its size by Chrome, so the lettering does not depend on the reader."""
    if not CHROME:
        return
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--hide-scrollbars', '--force-device-scale-factor=2',
                    f'--window-size={W},{height}', f'--screenshot={svg[:-4]}.png', 'file://' + svg],
                   capture_output=True, check=True)


os.makedirs(OUT, exist_ok=True)
for old in os.listdir(OUT):
    os.remove(os.path.join(OUT, old))
MACHINE = 'Intel Xeon Platinum 8581C  ·  Google Cloud c4-standard-16  ·  Ubuntu 24.04'
THREADS = (('t1', '1 thread'), ('t8', '8 threads'))

for kind, name, title in (('classic', 'opening-classic', 'Opening classic JPEG 2000 files'),
                          ('ht', 'opening-htj2k', 'Opening HTJ2K files')):
    panels, n = [], 0
    for t, tl in THREADS:
        vals, n = opening('intel', kind, t)
        panels.append((tl, vals, 'less'))
    chart(name, title, f'{n:,} real-world pictures, each decoded whole into memory', MACHINE,
          'Total time (seconds, lower is better)', panels, 's')

for way, name, title in (('lossless', 'saving-classic-lossless', 'Saving classic JPEG 2000, lossless'),
                         ('lossy', 'saving-classic-lossy', 'Saving classic JPEG 2000, lossy'),
                         ('ht-lossless', 'saving-htj2k-lossless', 'Saving HTJ2K, lossless'),
                         ('ht-lossy', 'saving-htj2k-lossy', 'Saving HTJ2K, lossy')):
    panels, n = [], 0
    for t, tl in THREADS:
        vals, n = saving('intel', way, t)
        panels.append((tl, vals, 'less'))
    what = 'every sample given back exactly' if 'lossless' in way else 'every library to the same file size'
    plus = '; PrimeJPEG\'s HTJ2K saving is PrimeJPEG Plus' if way.startswith('ht') else ''
    chart(name, title, f'{n:,} real-world pictures, {what}{plus}', MACHINE,
          'Total time (seconds, lower is better)', panels, 's')

panels = []
for way, t in (('lossy', 'Classic JPEG 2000'), ('ht-lossy', 'HTJ2K')):
    # The averages as the tables round them, so the two agree.
    panels.append((t, {e: round(v, 2) for e, v in quality(way).items()}, 'more'))
chart('quality', 'Quality of lossy files', 'Average PSNR against the original, every library saving to the same size',
      MACHINE, 'Average PSNR (dB, higher is better)', panels, 'dB')

bad = {k: 0 for k in DEC}
for chip in ('amd', 'intel'):
    for r in broken[chip]:
        for k, e in r['open'].items():
            bad[k] += e['status'].startswith('sig') or e['status'] == 'hang'
shown = {k: sum(r['open'][k]['status'] == 'ok' for r in broken['intel'] if k in r['open']) for k in DEC}
chart('damaged', 'Damaged files', f'{len(broken["intel"]):,} damaged files, each decoder once on each, on both machines',
      'Intel Xeon Platinum 8581C and AMD EPYC 9B45  ·  Google Cloud  ·  Ubuntu 24.04', 'Damaged files',
      [('Crashed or hung (lower is better)', bad, 'less'), ('Showed a picture (higher is better)', shown, 'more')], 'n')
print('charts in', OUT, '' if CHROME else '(SVG only: Chrome not found for the PNG files)')
