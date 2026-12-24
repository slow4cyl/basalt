"""Draw the upstream comparison, using the renderer and data shipped alongside it."""
import json
from pathlib import Path

import render as art

BASE = Path(__file__).resolve().parent
art.root = BASE.parents[1]
art.out = BASE / 'images'
COOL = '#86c6eb'
LABELS = ('Chat', 'Prose', 'Structured', 'Read 14,856', 'Read 59,331')


def draw(phone, summary):
    high = max(abs(r['change_pct']) for table in summary.values() for r in table)
    unit = next(step for step in (1, 2, 4, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200) if step * 2 >= high)
    f = art.Figure(phone, 1500 if phone else 1162)
    f.heading('Nano vs upstream Basalt 0.11.0',
              'RTX 5090  ·  600 W  ·  Heretic MXFP4')
    f.text(f.pad, 155 if phone else 139,
           'Speed in tok/s   ·   Higher is faster' if phone else
           'Generation and prompt reading in tok/s   ·   Higher is faster',
           26 if phone else 33, art.LABEL, 450)
    if not phone:
        f.text(f.right, 138, '1M context limit   ·   FP8 KV   ·   Spec 4', 29, art.MUTED, 460, True, align='right')
    marks = dict(auto='Automatic placement', fixed='Fixed placement')
    x = (346, 501, f.right) if phone else (633, 938, f.right)
    mid = f.w / 2 if phone else 1440
    half = (f.right - f.pad)/2 if phone else 391
    for k, (mode, title) in enumerate(marks.items()):
        y = (226 + 578*k) if phone else (223 + k*443)
        f.text(f.pad, y, title, 31 if phone else 37, art.WHITE, 595)
        if not phone:
            f.text(mid-half, y, 'Slower', 26, COOL, 490)
            f.text(mid, y, 'Same speed', 26, art.MUTED, 450, align='center')
            f.text(mid+half, y, 'Faster', 26, art.GOLD, 490, align='right')
        y += 45 if phone else 57
        for j, label in enumerate(['Upstream', 'Preview 2', 'Change']):
            f.text(x[j], y, label, 23 if phone else 30, art.LABEL, 500, align='right')
        f.text(f.pad, y, 'Test', 23 if phone else 30, art.LABEL, 500)
        if not phone:
            for t in (-2, -1, 0, 1, 2):
                xt = mid + half*t/2
                val = '0%' if not t else f'{unit*t:+d}%'.replace('-', '−')
                f.text(xt, y, val, 24, art.MUTED, 435, True, align='center')
                f.line(xt, y+20, xt, y+343, '#586671' if not t else art.LINE, 2)
        f.line(f.pad, y+15, f.right, y+15, art.BORDER, 2)
        for i, r in enumerate(summary[mode]):
            yy = y + (60 + 91*i if phone else 69 + 62*i)
            ink = art.GOLD if r['change_pct'] >= 0 else COOL
            f.text(f.pad, yy, LABELS[i], 26 if phone else 32, art.WHITE, 480, limit=178 if phone else 370)
            for j, key in enumerate(('upstream', 'preview')):
                txt = format(r[key], ',.0f' if i > 2 else ',.1f')
                f.text(x[j], yy, txt, 26 if phone else 33, art.WHITE, 470, True,
                       align='right', limit=141 if phone else 241)
            change = f"{r['change_pct']:+.1f}%".replace('-', '−')
            if abs(r['change_pct']) < 0.05:
                change = '0.0%'
            f.text(x[2], yy, change, 27 if phone else 34, ink, 585, True, align='right')
            cy = yy + 25 if phone else yy - 11
            if phone:
                f.line(f.pad, cy, f.right, cy, art.LINE, 3)
                f.line(mid, cy-12, mid, cy+12, '#677985', 2)
            dx = half*r['change_pct']/(unit*2)
            if abs(dx) > 1:
                height = 12 if phone else 21
                f.rect(min(mid,mid+dx), cy-height/2, abs(dx), height, min(3,abs(dx)/2), ink)
            f.dot(mid+dx, cy, 6 if phone else 8, ink)
    f.footer('Two runs per build in upstream / preview / preview / upstream order. Same hardware, model and portable build flags.',
             [f'Scale from −{2*unit}% to +{2*unit}%. Center means no change.',
              'Two runs per build in ABBA order.',
              '1M limit  ·  FP8 KV  ·  Spec 4  ·  Portable builds'])
    f.save('upstream')


if __name__ == '__main__':
    rows = json.loads((BASE / 'upstream-results.json').read_text())['summary']
    for small in (False, True):
        draw(small, rows)
