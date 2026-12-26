"""Render the R9 guide charts from the published records using the shared layout checks."""

import argparse
from pathlib import Path
import runpy

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
data = runpy.run_path(str(HERE / 'r9_data.py'))
drawing = runpy.run_path(str(HERE / 'render-serve.py'))
INK, HAIR, PAPER, MUTED = '#10151B', '#34414B', '#F6F2EA', '#B5C1CB'
COPPER, SKY, GREY = '#FFAF78', '#73CADD', '#B3BCCC'
SERIES = (('Upstream', SKY), ('R9', COPPER))
LENGTHS = data['LENGTHS']
TICKS = ('1K', '8K', '32K', '64K', '128K', '256K', '512K', '768K', '1M')


class Figure(drawing['Page']):
    def __init__(self, phone, height, index, title, description):
        super().__init__(HERE.parents[1], phone, height)
        x, y = self.pad, 55 if phone else 76
        for i, h in enumerate((19, 30, 24)):
            self.box(x+i*14, y-h, 10, h, COPPER if i == 1 else MUTED)
        self.text(x+55, y, f'NANO R9   /   {index:02}' if phone else f'MISTRAL 5 NANO    /    R9    /    {index:02}',
                  26 if phone else 32, COPPER, 610, mono=True)
        self.text(self.right, y, 'RTX 5090 · 600 W' if phone else 'EPYC 4585PX   /   RTX 5090   /   600 W',
                  26 if phone else 32, MUTED, 520, mono=True, align='right')
        self.text(x, 127 if phone else 179, title, 48 if phone else 81, PAPER, 645, limit=self.w-2*x)
        self.text(x, 176 if phone else 244, description, 27 if phone else 38, MUTED, 470, limit=self.w-2*x)

    def note(self, desktop, mobile):
        lines = mobile if self.phone else [desktop]
        size, gap = (26, 37) if self.phone else (32, 46)
        y = self.h - (35 if self.phone else 52) - gap*(len(lines)-1)
        self.line(self.pad, y-gap-13, self.right, y-gap-13, HAIR)
        for line in lines:
            self.text(self.pad, y, line, size, MUTED, 470, limit=self.w-2*self.pad)
            y += gap

    def finish(self, path, check):
        print(f'{path.name}  {self.w} × {self.h}  {len(self.words)} labels')
        if check:
            return
        canvas = Image.new('RGB', (drawing['px'](self.w), drawing['px'](self.h)), INK)
        draw = ImageDraw.Draw(canvas)
        for cmd, pos, options in self.commands:
            getattr(draw, cmd)(pos, **options)
        canvas.resize((self.w, self.h), Image.Resampling.LANCZOS).save(path, compress_level=7)


def bar_panels(fig, panels):
    p = fig.phone
    for col, (title, tasks) in enumerate(panels):
        x = fig.pad if p else fig.pad + 1060*col
        right = fig.right if p else x + 972
        y = 248 + col*532 if p else 347
        fig.text(x, y, title, 35 if p else 48, PAPER, 650)
        fig.line(x, y+21, right, y+21, HAIR, 2)
        for idx, (label, values) in enumerate(tasks):
            top = y + (74+150*idx if p else 95+206*idx)
            fig.text(x, top, label, 30 if p else 40, PAPER, 530)
            change = 100*(values[1]/values[0]-1)
            fig.text(right, top, f'{change:+.1f}%', 29 if p else 38, COPPER, 610, mono=True, align='right')
            start = x+(145 if p else 197)
            width = right-start-(145 if p else 209)
            scale = max(v for _, group in panels for v in group[idx][1])
            for j, ((name, color), value) in enumerate(zip(SERIES, values)):
                by = top+(44+41*j if p else 60+53*j)
                fig.text(x, by, name, 26 if p else 34, color, 535)
                fig.box(start, by-(18 if p else 24), width*value/scale, 16 if p else 22, color)
                fig.text(right, by, f'{value:,.1f}', 27 if p else 35, color, 580, mono=True, align='right')


def native(phone, results):
    page = Figure(phone, 1390 if phone else 1080, 1, 'R9 vs upstream Basalt',
                  'Native builds  ·  1M limit  ·  tokens/s' if phone else
                  'Generation in tokens/s   ·   Same Zen 5 compiler flags   ·   1M limit   ·   No profile training')
    panels = []
    for key, header in [('auto', 'Automatic placement'), ('fixed', '4,147 fixed GPU slots')]:
        rows = [(title, [results['native'][key][a][task] for a in data['SERVERS']])
                for title, task in zip(('Conversation', 'Prose', 'Structured output'), data['TASKS'])]
        panels.append((header, rows))
    bar_panels(page, panels)
    page.note('Percentages compare R9 with upstream 81a9943788. Each workload has its own scale. Two runs per build.',
              ['R9 change vs upstream 81a9943788.', 'Two runs per build. Scale varies by task.'])
    return page


def service(phone, results):
    page = Figure(phone, 1390 if phone else 1080, 3, 'Server throughput',
                  'HTTP  ·  tokens/s including reasoning' if phone else
                  'Seeded HTTP replies   ·   Same six prompts at both limits   ·   Generated tokens/s including reasoning')
    panels = []
    for profile in ('64K', '1M'):
        rows = [(label, [results['server'][profile][a][key]['rate'] for a in data['SERVERS']])
                for label, key in [('Chat', 'seeded_chat'), ('Prose', 'seeded_prose'), ('Chat + prose', 'seeded')]]
        panels.append((profile+' context limit', rows))
    bar_panels(page, panels)
    page.note('R9 vs upstream 81a9943788. Three chat and three prose replies per build and profile. Each row has its own scale.',
              ['R9 change vs upstream 81a9943788.', 'Three replies per task. Scale varies by row.'])
    return page


def point(fig, x, y, index, radius, color):
    r = radius
    if index == 0:
        fig.dot(x, y, r, color)
        fig.dot(x, y, r*.53, INK)
    else:
        fig.poly([(x-r, y), (x, y-r), (x+r, y), (x, y+r)], color)


def context(phone, results):
    page = Figure(phone, 1490 if phone else 1150, 2,
                  'From 1K to 1M tokens' if phone else 'Generation speed as the context grows',
                  'Cached prefix  ·  tokens/s  ·  FP8 KV' if phone else
                  'Cached prefix   ·   Output tokens/s   ·   FP8 KV   ·   One continuation per workload at each input size')
    for i, (name, color) in enumerate(SERIES):
        x = page.pad + ((0, 330) if phone else (0, 374))[i]
        y = 244 if phone else 323
        page.line(x, y-10, x+44, y-10, color, 5)
        point(page, x+22, y-10, i, 10 if phone else 12, color)
        page.text(x+57, y, name, 29 if phone else 38, color, 570)
    if not phone:
        page.text(page.right, 323, 'Input tokens by test point', 34, MUTED, 480, align='right')
    for col, (key, title) in enumerate([('conv', 'Chat'), ('prose', 'Prose')]):
        x = page.pad if phone else page.pad+col*1054
        right = page.right if phone else x+978
        y = 316+col*521 if phone else 427
        page.text(x, y, title, 36 if phone else 48, PAPER, 630)
        series = [[results['context'][a][n][key] for n in LENGTHS] for a in data['SERVERS']]
        page.text(right, y, f'R9 at 1M    {series[1][-1]:.1f} tok/s', 27 if phone else 33,
                  COPPER, 555, mono=True, align='right')
        start = x+(73 if phone else 92)
        gap = (right-start-(24 if phone else 34))/8
        bottom = y+(371 if phone else 502)
        def position(value):
            data['check'](195 < value < 550, 'adjust vertical scale')
            return bottom - (value-200)*(0.91 if phone else 1.24)
        for value in (200, 300, 400, 500):
            line_y = position(value)
            page.line(start, line_y, right, line_y, HAIR, 2)
            page.text(x, line_y+9, value, 26 if phone else 31, MUTED, 495, mono=True)
        for i, tick in enumerate(TICKS):
            page.text(start+i*gap, bottom+(51 if phone else 58), tick, 26 if phone else 32,
                      PAPER, 490, align='center')
        for idx, values in enumerate(series):
            color = SERIES[idx][1]
            points = [(start+i*gap, position(value)) for i, value in enumerate(values)]
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                if idx == 0:
                    for i in range(4):
                        page.line(x1+gap*i/4, y1+(y2-y1)*i/4, x1+gap*(i+.59)/4,
                                  y1+(y2-y1)*(i+.59)/4, color, 4)
                else:
                    page.line(x1, y1, x2, y2, color, 6)
            for xx, yy in points:
                point(page, xx, yy, idx, (9, 10)[idx]+(0 if phone else 2), color)
    page.note('Matched native builds. Upstream 81a9943788 vs R9. The final prompt has 1,047,552 tokens.',
              ['Input sizes shown at equal intervals.', 'Last input is 1,047,552 tokens.', 'Upstream 81a9943788 vs R9.'])
    return page


def cache(phone, results):
    page = Figure(phone, 1064 if phone else 961, 4, 'Revisiting 48K tokens',
                  'Prompt time in seconds  ·  lower is better' if phone else
                  '48,473-token document   ·   Prompt time in seconds   ·   The shorter the bar, the less waiting')
    table = []
    for profile in ('64K', '1M'):
        for arm in data['SERVERS']:
            times = results['server'][profile][arm]['raw48k']
            table.append([times[k]['seconds'] for k in ('insert', 'return', 'edit')])
    scale = max(map(sum, table))
    colors = (GREY, COPPER, SKY)
    for j, label in enumerate(('First read', 'Return', 'Late edit')):
        x = page.pad + ((0, 248, 455) if phone else (0, 354, 655))[j]
        y = 244 if phone else 322
        page.box(x, y-(21 if phone else 26), 25 if phone else 33, 21 if phone else 26, colors[j])
        page.text(x+(38 if phone else 50), y, label, 27 if phone else 37, PAPER, 540)
    for g, label in enumerate(('64K limit', '1M limit')):
        y = (320+g*345 if phone else 415+g*245)
        page.text(page.pad, y, label, 35 if phone else 41, PAPER, 620)
        page.text(page.right, y, 'Total (s)', 26 if phone else 32, MUTED, 500, align='right')
        page.line(page.pad, y+16, page.right, y+16, HAIR)
        for i, (name, _) in enumerate(SERIES):
            by = y+(63+i*125 if phone else 85+i*86)
            values = table[g*2+i]
            page.text(page.pad, by, name, 28 if phone else 35, PAPER, 540)
            page.text(page.right, by, f'{sum(values):.2f}', 29 if phone else 37, PAPER, 600, mono=True, align='right')
            x = page.pad if phone else page.pad + 230
            width = (page.right-x-(0 if phone else 161))/scale
            for j, value in enumerate(values):
                w = width*value
                page.box(x, by+(21 if phone else -37), w-3, 35 if phone else 49, colors[j])
                if phone:
                    page.text(page.pad+169+j*136, by, f'{value:.2f}', 26, colors[j], 565, mono=True)
                else:
                    page.text(x+w/2, by, f'{value:.2f}', 32, INK, 680, mono=True, align='center', limit=w-8)
                x += w
    page.note('One sequence per build and profile. Prompt time includes checkpoint restoration. Upstream 81a9943788.',
              ['One sequence per build and profile.', 'Upstream 81a9943788 vs R9.'])
    return page


def reads(phone, results):
    page = Figure(phone, 1456 if phone else 1182, 5, 'Reading a fresh prefix',
                  'Seconds  ·  lower is better' if phone else
                  'Seconds to process the uncached prefix   ·   One input at each size   ·   Lower is better')
    x, end = page.pad, page.right
    start = x+(109 if phone else 203)
    width = end-start-(134 if phone else 220)
    for j, (name, color) in enumerate(SERIES):
        xx, yy = x+j*(330 if phone else 355), 244 if phone else 320
        page.box(xx, yy-22, 25, 21, color)
        page.text(xx+41, yy, name, 29 if phone else 37, color, 560)
    limit = max(r['prefix'] for v in results['context'].values() for r in v.values())
    for idx, n in enumerate(LENGTHS):
        y = 334+idx*115 if phone else 395+idx*75
        page.text(x, y+14, TICKS[idx], 29 if phone else 36, PAPER, 570, mono=True)
        for j, (a, (_, color)) in enumerate(zip(data['SERVERS'], SERIES)):
            value = results['context'][a][n]['prefix']
            by = y+j*(39 if phone else 34)
            page.box(start, by-19, width*value/limit, 16, color)
            page.text(end, by, f'{value:.3f}', 27 if phone else 30, color, 540, mono=True, align='right')
    page.note('The cold prefix is 63 tokens shorter than the target. The last read covers 1,047,489 tokens. Upstream 81a9943788.',
              ['Each prefix is 63 tokens below the target.', 'Last read covers 1,047,489 tokens.'])
    return page


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='validate data and layout without writing files')
    args = parser.parse_args()
    measurements = data['load']()
    for chart in (native, context, service, cache, reads):
        for mobile, suffix in [(False, 'web'), (True, 'phone')]:
            figure = chart(mobile, measurements)
            figure.finish(HERE / 'images' / f'r9-{chart.__name__}-{suffix}.png', args.check)
