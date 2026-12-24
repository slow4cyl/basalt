#!/usr/bin/env python3
"""Render release figures at two GitHub widths using Python 3.11+ and Pillow.

Use Basalt's bundled Geist WOFF2 fonts and assets/basalt-mark.svg.
No external files are fetched. Omit a measurement file to skip its figures.
"""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import json
import math
from pathlib import Path
from random import Random
from statistics import median
from xml.etree import ElementTree

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
BG, BORDER, LINE = '#0c0f12', '#2a333c', '#29333b'
WHITE, PAPER, MUTED = '#e9ecee', '#fff1d6', '#a7b0b8'
LABEL, GRAY, EMBER, GOLD = '#c3cbd3', '#83909c', '#ff7a3d', '#ffb547'
FIRE = [(0, '#ca4b1c'), (.55, '#f2662b'), (1, GOLD)]
S = 2     # Supersample text, lines and faces together


def rgb(color):
    return bytes.fromhex(color[1:]) if isinstance(color, str) else color


def mix(a, b, frac):
    return tuple(round(x+(y-x)*frac) for x, y in zip(rgb(a), rgb(b)))


def ramp(stops, x):
    for (u, a), (v, b) in zip(stops, stops[1:]):
        if x <= v:
            return mix(a, b, (x-u)/(v-u))
    return stops[-1][1]


def px(x):
    return round(x*S)


def coords(points):
    return [(px(x), px(y)) for x, y in points]


@lru_cache(maxsize=100)
def face(size, weight, mono):
    folder = root / 'serve' / 'web' / 'fonts'
    f = folder / ('geist-mono-latin-wght.woff2' if mono else 'geist-latin-wght.woff2')
    font = ImageFont.truetype(str(f), px(size), layout_engine=ImageFont.Layout.BASIC)
    font.set_variation_by_axes([weight])
    return font


def width(text, size, weight=450, mono=False, track=0):
    return face(size, weight, mono).getlength(text)/S + (len(text)-1)*track


class Figure:
    def __init__(self, phone, h, bg=BG):
        self.phone, self.w, self.h = phone, 724 if phone else 2152, h
        self.pad = 30 if phone else 48
        self.right = self.w - self.pad
        self.im = Image.new('RGB', (self.w*S, h*S), bg)
        self.draw = ImageDraw.Draw(self.im)

    def text(self, x, y, text, size, color=WHITE, weight=450, mono=False, *,
             align='left', track=0, limit=None):
        font = face(size, weight, mono)
        length = width(text, size, weight, mono, track)
        if align == 'right':
            x -= length
        elif align == 'center':
            x -= length/2
        if limit and length > limit:
            raise ValueError(f'Label {text!r} needs {length} px, has {limit}')
        if not 0 < x <= self.w-length or not 0 < y-size*.78 < self.h or y+size*.2 > self.h:
            raise ValueError(f'Label {text!r} outside frame at {(x,y)}')
        if track:
            for c in text:
                self.draw.text((px(x),px(y)), c, font=font, fill=color, anchor='ls')
                x += font.getlength(c)/S + track
            return x-track
        self.draw.text((px(x),px(y)), text, font=font, fill=color, anchor='ls')
        return x+length

    def line(self, x1, y1, x2, y2, color=LINE, stroke=2):
        self.draw.line(coords([(x1,y1), (x2,y2)]), fill=color, width=px(stroke))

    def dot(self, x, y, radius, color):
        self.draw.ellipse(coords([(x-radius,y-radius),(x+radius,y+radius)]), fill=color)

    def rect(self, x, y, w, h, r=0, color=LINE, stroke=None, lw=2):
        self.draw.rounded_rectangle(coords([(x,y),(x+w,y+h)]), radius=px(r),
                                    fill=color, outline=stroke, width=px(lw))

    def bar(self, x, y, w, h, fraction, hot):
        assert 0 < fraction <= 1
        r = min(5, h/4)
        self.rect(x, y, w, h, r, '#1e262d')
        if not hot:
            self.rect(x, y, w*fraction, h, r, GRAY)
            return
        mask = Image.new('L', (px(w*fraction), px(h)), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0,0,mask.width-1,mask.height-1),px(r),fill=255)
        gradient = Image.new('RGB',(mask.width, 1))
        gradient.putdata([ramp(FIRE, i/(mask.width-1)) for i in range(mask.width)])
        self.im.paste(gradient.resize(mask.size), (px(x),px(y)), mask)

    def heading(self, title, subtitle):
        if self.phone:
            self.text(self.pad, 61, title, 38, WHITE, 625, track=-.8, limit=664)
            self.text(self.pad, 106, subtitle, 24, LABEL, 485, True, limit=664)
        else:
            self.text(self.pad, 80, title, 43, WHITE, 625, track=-1, limit=1270)
            self.text(self.right, 77, subtitle, 26, LABEL, 490, True, align='right', limit=790)

    def footer(self, web, mobile):
        lines = mobile if self.phone else [web]
        y = self.h - (49+36*len(lines) if self.phone else 87)
        self.line(0,y,self.w,y,BORDER,2)
        for i,s in enumerate(lines):
            self.text(self.pad,y+(45 if self.phone else 54)+i*36,s,
                      24 if self.phone else 27, MUTED, 430, limit=self.w-2*self.pad)

    def save(self, name):
        self.rect(1,1,self.w-2,self.h-2,18,None,BORDER,2.5)
        mask = Image.new('L',self.im.size,0)
        ImageDraw.Draw(mask).rounded_rectangle((0,0,self.im.width-1,self.im.height-1),px(19),fill=255)
        self.im.putalpha(mask)
        im = self.im.resize((self.w,self.h),Image.Resampling.LANCZOS)
        path = out / (name + ('-phone.png' if self.phone else '-web.png'))
        im.save(path, compress_level=9)


def logo(fig, x, y, size):
    svg = ElementTree.parse(root / 'assets' / 'basalt-mark.svg')
    ns = '{http://www.w3.org/2000/svg}'
    tile = svg.find(ns+'rect')
    fig.rect(x,y,size,size,size*int(tile.get('rx'))/64,tile.get('fill'))
    stops = [(float(s.attrib['offset']),s.attrib['stop-color']) for s in svg.iter(ns+'stop')]
    for shape in svg.iter(ns+'polygon'):
        points = [tuple(map(float,p.split(','))) for p in shape.get('points').split()]
        fill = shape.get('fill')
        if fill != 'url(#ember)':
            fig.draw.polygon(coords([(x+size*u/64,y+size*v/64) for u,v in points]), fill)
            continue
        left, top = map(min,zip(*points))
        right, bottom = map(max, zip(*points))
        mask = Image.new('L', (px(size),px(size)))
        ImageDraw.Draw(mask).polygon(coords([(size*u/64,size*v/64) for u,v in points]),255)
        gradient = Image.new('RGB',mask.size)
        for u in range(mask.width):
            for v in range(mask.height):
                if mask.getpixel((u,v)):
                    t = ((64*u/mask.width-left)/(right-left)+(64*v/mask.height-top)/(bottom-top))/2
                    gradient.putpixel((u,v), ramp(stops,min(1,max(t,0))))
        fig.im.paste(gradient,(px(x),px(y)),mask)


def columns(fig):
    """A seeded, orthographically projected field of hexagonal basalt columns."""
    rng = Random(5090)
    phone, w, h = fig.phone, fig.w, fig.h
    sky = '#090b0d'
    light = Image.new('RGB',(160,60))
    light.putdata([mix(sky,'#88350f',.65*math.exp(-((x/160-.85)/.22)**2-((y/60-.18)/.54)**2))
                   for y in range(60) for x in range(160)])
    fig.im.paste(light.resize(fig.im.size,Image.Resampling.BICUBIC))
    for n in range(480 if phone else 1550):
        x,y = rng.uniform(.38*w,1.0*w), rng.uniform(.02*h,.65*h)
        fig.dot(x,y,rng.uniform(.5,1.8), mix(sky,'#ffac42',rng.uniform(.05,.48)))
    sx, sy = (23,23) if phone else (41,28)
    # Faces are drawn rear to front. A gradual descent reveals the skyline.
    for i in range(17):
        row = []
        for j in range(15):
            x = w - (2*j+(i%2)-1)*sx
            t = x/w
            center = (.80 if phone else .69)
            height = h * (.32 - .17*math.exp(-((t-center)/.075)**2)
                          - .20*math.exp(-((t-1)/.082)**2) + 1.4*max(0,.65-t))
            y = height + (i-1)*1.49*sy + rng.uniform(-1,1)*sy*1.5
            if i < 2:
                y = max(y,sy+4)
            if y > h+sy:
                continue
            # Bright top surfaces cluster around a seam, with darker rock in front.
            seam = 2.3+1.25*math.sin(t*30)
            hot = i < seam+rng.uniform(-.9,.9) or (i < 6 and rng.random() < .16)
            if hot:
                a=rng.random()
                top=ramp([(0,'#522e21'),(.6,'#af5328'),(.9,'#eea043'),(1,'#ffdaa0')], a)
                edge=mix(top,'#ffda81',.48)
            else:
                top=ramp([(0,'#12171b'),(1,'#3b4248')],rng.uniform(.05,1.0))
                edge=mix(top,'#c5cace',rng.uniform(.13,.26))
            row.append((x, y, hot, top, edge))
        for x,y,hot,top,edge in row:
            b=h+200
            right = (x+sx-1,y+.5*sy)
            center = (x,y+sy)
            left = (x-sx+1,y+.5*sy)
            face = [left,(x-sx+1,y-.5*sy),(x,y-sy),(x+sx-1,y-.5*sy),right,center]
            fig.draw.polygon(coords([left,center,(x,b),(left[0],b)]),mix(top,'#07090b',.61))
            fig.draw.polygon(coords([right,center,(x,b),(right[0],b)]),mix(top,'#07090b',.86))
            if hot:
                fig.draw.line(coords([left,center,right]),edge,width=px(7))
            fig.draw.polygon(coords(face), top, outline=edge, width=px(.8))
            fig.draw.line(coords([left,center,right]),edge,width=px(1.25))
    shade = Image.new('L',(256,100))
    l,r = ((.47,.93) if phone else (.403,.69))
    shade.putdata([round(255*(1-max(0,min(1,(x/255-l)/(r-l)))**1.45 * (1-.82*(y/99)**2.2)))
                   for y in range(100) for x in range(256)])
    fig.im.paste(sky, (0,0,*fig.im.size), shade.resize(fig.im.size,Image.Resampling.BICUBIC))


def banner(phone):
    f = Figure(phone, 416 if phone else 562)
    columns(f)
    x = 32 if phone else 74
    logo(f, x-6, 31 if phone else 42, 58 if phone else 80)
    end = f.text(x+(62 if phone else 87), 76 if phone else 100, 'basalt',
                 39 if phone else 52, WHITE, 682, track=-1.8)
    tag = 'PREVIEW'
    size = 21 if phone else 26
    lx = end+(23 if phone else 33)
    f.rect(lx,43 if phone else 61,width(tag,size,510,True,1)+31,
           36 if phone else 46,10,'#201711','#75401e',1.6)
    f.text(lx+15,69 if phone else 93,tag,size,'#ff9054',510,True,track=1)
    f.text(x-2,187 if phone else 273,'Mistral 5 Nano',76 if phone else 151,
           '#f4f6f8',655,track=-3.6 if phone else -7)
    y = 255 if phone else 381
    size = 41 if phone else 76
    t = f.text(x,y,'MXFP4 MTP',size,'#ffab52',620,track=-1.1 if phone else -2.7)
    f.dot(t+size*.51,y-size*.36,size*.075,EMBER)
    f.text(t+size,y,'RTX 5090',size,WHITE,585,track=-1.1 if phone else -2.7)
    y = 354 if phone else 491
    t = f.text(x,y,'Zen 5 option',28 if phone else 39,LABEL,485,track=-.45)
    f.line(t+19,y-23 if phone else y-31,t+19,y+6,'#43505a',2)
    f.text(t+39,y,'./build-nano --zen5',27 if phone else 38,PAPER,475,True)
    f.save('banner')


def number_text(number, n=2):
    unit = Decimal(1).scaleb(-n)
    return format(Decimal(str(number)).quantize(unit, rounding=ROUND_HALF_UP), f',.{n}f')


def comparisons(f, records, captions, decimals):
    """Three pairs with independently specified zero-based scales."""
    for i, (title, pair, high) in enumerate(records):
        if f.phone:
            x, y, w, y1, y2, gutter, reserve = f.pad, 168+i*173, 664, 51, 98, 136, 156
            if i:
                f.line(x, y-48, x+w, y-48, LINE)
        else:
            x, y, w, y1, y2, gutter, reserve = 48+i*694, 161, 646, 66, 128, 138, 172
            if i:
                f.line(x-24, y-31, x-24, y+141)
        f.text(x, y, title, 29 if f.phone else 33, WHITE, 550, limit=w)
        for j, (offset, val) in enumerate(zip((y1,y2),pair,strict=True)):
            f.text(x, y+offset, captions[j], 25 if f.phone else 27, LABEL, 460, limit=gutter-10)
            h=24 if f.phone else 30
            f.bar(x+gutter, y+offset-h*.85, w-gutter-reserve,h,val/high,j==1)
            f.text(x+w, y+offset, number_text(val,decimals[i] if isinstance(decimals,list) else decimals), 29 if f.phone else 33,
                   GOLD if j else WHITE, 515, True, align='right', limit=reserve-12)


def speed(phone, data):
    f = Figure(phone, 786 if phone else 443)
    f.heading('Generation speed in tok/s','Basalt  ·  Nano  ·  RTX 5090')
    rows=[]
    keys=['conversation','prose','structured']
    pairs=[[data[k][name] for k in ('portable','zen5')] for name in keys]
    high=math.ceil(max(max(pair) for pair in pairs)/100)*100
    for label, pair in zip(keys,pairs,strict=True):
        rows.append((label.capitalize(),pair,high))
    comparisons(f, rows, ('Portable','Zen 5'), 1)
    f.footer('FP8 KV  ·  65,536-token limit  ·  Spec 4  ·  Mean of two runs per task and build. All bars start at zero.',
             ['FP8 KV  ·  65,536-token limit  ·  Spec 4',
              'Mean of two runs per task and build.'])
    f.save('speed')


def memory(phone, data):
    f = Figure(phone, 822 if phone else 461)
    f.heading('Memory usage in MiB','Basalt  ·  Local measurements')
    rows=[]
    for title, key, high in [
        ('Suffix index in RAM','suffix_index_mib',160),
        ('Peak index size','suffix_peak_mib',160),
        ('Peak VRAM used','peak_gpu_mib',32000)
    ]:
        pair = [data[key][k] for k in ('before','after')]
        rows.append((title,pair,high))
    comparisons(f,rows,('Earlier','Updated'),[2,2,0])
    tokens = data['suffix_probe_tokens']
    f.footer(f'CPU index at {tokens:,} tokens and its peak during growth. GPU peak sampled in a separate session. Each scale starts at zero.',
             [f'CPU index after {tokens:,} tokens and its peak.',
              'GPU peak sampled in a separate session.',
              'Each scale starts at zero.'])
    f.save('memory')


def latency(phone, data):
    pairs = data['pairs']
    assert len(pairs)==16 and all(400<p['new_tokens']<=1024 for p in pairs)
    times=[[Decimal(str(p['visible_ms'][k])) for p in pairs] for k in ('before','after')]
    savings=[a-b for a,b in zip(*times,strict=True)]
    assert min(savings)>-10 and max(savings)<=60
    f=Figure(phone, 826 if phone else 686)
    f.heading('Time saved on short requests','Basalt  ·  Profiled builds')
    left=96 if phone else 141
    right=685 if phone else 1394
    top=216 if phone else 200
    step=3.8 if phone else 4.3
    zero=top+60*step
    f.text(f.pad,162 if phone else 149,'Time to first visible text  ·  ms saved',
           26 if phone else 30,LABEL,480)
    for tick in [60,40,20,0,-10]:
        y=zero-tick*step
        f.text(left-16,y+8,str(tick).replace('-','−'),23 if phone else 27,
               WHITE if not tick else MUTED,460,True,align='right')
        f.line(left,y,right,y,GRAY if not tick else LINE,3 if not tick else 2)
    for i,v in enumerate(savings):
        x=left+(i+.5)*(right-left)/len(pairs)
        y=zero-float(v)*step
        c=GOLD if v>0 else LABEL
        # Keep the small differences and negative results visible.
        f.line(x,zero,x,y,c,4 if phone else 6)
        f.dot(x,y,6 if phone else 9,c)
        f.text(x,zero+10*step+(41 if phone else 48),str(i+1),20 if phone else 25,
               MUTED,460,True,align='center')
    first=f"{sum(v>0 for v in savings)} of {len(savings)}"
    duration=f"{number_text(median(savings))} ms"
    if phone:
        f.line(30,558,694,558)
        f.line(362,584,362,663)
        for x, value, label in [(30,first,'Reached text sooner'),(393,duration,'Median time saved')]:
            f.text(x,615,value,38,PAPER,535,True)
            f.text(x,658,label,24,LABEL,450,limit=303)
    else:
        f.line(1462,132,1462,536)
        for y,value,label in [(205,first,'Reached text sooner'),
                              (353,duration,'Median time saved per pair'),
                              (499,number_text(sum(savings))+' ms','Total time saved')]:
            f.text(1531,y,value,51,PAPER,520,True)
            f.text(1531,y+45,label,30,LABEL,450,limit=573)
    counts = [p['new_tokens'] for p in pairs]
    f.footer(f'Request order  ·  {min(counts)}–{max(counts)} new tokens each. A negative value means the updated build took longer.',
             [f'Request order  ·  {min(counts)}–{max(counts)} new tokens each.',
              'Below zero, the updated build took longer.'])
    f.save('latency')


def prefill(phone, data):
    assert data['placement']=='fixed' and data['prompt_cache']==0
    records = data['progress']
    assert all(a['tokens']<b['tokens'] and a['elapsed_ms']<b['elapsed_ms']
               for a,b in zip(records,records[1:]))
    nt = records[-1]['tokens']
    total = records[-1]['elapsed_ms']/1000
    assert nt <= 1048576 and total <= 60
    f=Figure(phone, 852 if phone else 711)
    f.heading('Reading one long prompt','Basalt  ·  Updated local build')
    f.text(f.pad,163 if phone else 150,'Elapsed prompt time in seconds',
           26 if phone else 30,LABEL,485)
    x0,x1=(92,635) if phone else (135,1425)
    y0,y1=(486,210) if phone else (483,191)
    def xcoord(ntokens):
        return x0 + ntokens*(x1-x0)/1048576
    def ycoord(seconds):
        return y0 - seconds*(y0-y1)/60
    for n in range(0,61,15):
        y=ycoord(n)
        f.line(x0,y,x1,y,LINE,2)
        f.text(x0-20,y+9,str(n),24 if phone else 27,MUTED,475,True,align='right')
    for n in range(0,1025,256 if phone else 128):
        x=xcoord(n*1024)
        f.line(x,y1,x,y0,LINE,2)
        label=f'{n:,}K' if n else '0'
        f.text(x,y0+43,label,22 if phone else 26,MUTED,475,True,align='center')
    f.text((x0+x1)/2,y0+89,'Input tokens read',25 if phone else 29,LABEL,475,align='center')
    points=[(xcoord(row['tokens']),ycoord(row['elapsed_ms']/1000)) for row in records]
    # No artificial time-zero sample. The line begins with the first progress report.
    mask=Image.new('L',f.im.size,0)
    ImageDraw.Draw(mask).polygon(coords(points+[(points[-1][0],y0),(points[0][0],y0)]),255)
    shade=Image.new('L',(1,px(y0-y1)))
    shade.putdata([round(60*(1-i/shade.height)) for i in range(shade.height)])
    tint=Image.new('L', f.im.size,0)
    tint.paste(shade.resize((f.im.width,shade.height)),(0,px(y1)))
    tint.paste(0,(0,0,*tint.size),mask.point(lambda a:255-a))
    f.im.paste('#f4782f',(0,0,*f.im.size),tint)
    f.draw.line(coords(points),fill='#ff9646',width=px(5 if phone else 6),joint='curve')
    for (x,y),r in zip(points,records,strict=True):
        if r['tokens']%262144==0 or r['tokens']==nt or r==records[0]:
            f.dot(x,y,9 if phone else 12,BG)
            f.dot(x,y,6 if phone else 8,'#ffab52')
    if phone:
        f.line(30,603,694,603)
        f.line(362,628,362,711)
        for x, value, label in [(30,f'{nt:,}','Input tokens'),(397,f'{total:.3f} s','Total read time')]:
            f.text(x,661,value,39,PAPER,525,True)
            f.text(x,704,label,25,LABEL,445)
    else:
        f.line(1535,137,1535,564)
        for y,value,label in [(198,f'{nt:,}','Input tokens'),
                              (355,f'{total:.3f} s','Total read time'),
                              (511,f'{nt/total:,.0f} tok/s','Average prompt speed')]:
            f.text(1605,y,value,51,PAPER,520,True,limit=501)
            f.text(1605,y+45,label,30,LABEL,450,limit=501)
    slots=data['expert_slots']
    f.footer(f'One uncached read during fixed-token replay  ·  {slots:,} fixed expert slots  ·  Generation excluded  ·  1K = 1,024 tokens.',
             [f'One uncached read  ·  {slots:,} fixed expert slots',
              'Generation excluded  ·  1K = 1,024 tokens.'])
    f.save('prefill')


def service(phone, data):
    """Show all generated tokens, including those sent as reasoning."""
    combined = data['combined']['after']
    total = combined['tokens']
    reasoning = combined['reasoning_tokens']
    ratio = reasoning/total
    assert 0 < reasoning < total
    tps = total*1000/combined['decode_ms']
    assert abs(tps - combined['tokens_per_second']) < 1e-5
    f = Figure(phone, 663 if phone else 516)
    f.heading('Generation and visible text','Basalt  ·  Updated profiled build')
    left, right = f.pad, f.right if phone else 1040
    y = 174 if phone else 162
    f.text(left,y,f'{total:,} generated tokens',30 if phone else 36,WHITE,540)
    top = y + (28 if phone else 44)
    split = left + (right-left)*ratio
    f.rect(left, top, right-left, 40, 6, GRAY)
    f.bar(left, top, split-left, 40, 1, True)
    f.line(split, top, split, top+40, BG, 5)
    for row, (label, count, color) in enumerate([
        ('Reasoning', reasoning, GOLD),
        ('Other output', total-reasoning, LABEL),
    ]):
        y=top+97+(48 if phone else 58)*row
        f.dot(left+9, y-10, 8, color)
        f.text(left+35, y, label, 27 if phone else 31, LABEL, 475)
        f.text(right-171 if phone else right-245, y, f'{count:,}', 28 if phone else 34,
               color, 505, True, align='right')
        f.text(right, y, f'{100*count/total:.1f}%', 28 if phone else 34,
               color, 505, True, align='right')
    metrics = [
        (f'{tps:.1f} tok/s','Generation speed'),
        (f"{combined['median_ttft_ms']:.1f} ms",'Median first streamed text'),
        (f"{combined['median_visible_ms']/1000:.3f} s",'Median first visible text')
    ]
    if phone:
        f.line(left,382,right,382)
        for row,(value,label) in enumerate(metrics):
            y=428+46*row
            f.text(left,y,label,25,LABEL,470,limit=375)
            f.text(right,y,value,30,PAPER,515,True,align='right',limit=248)
    else:
        f.line(1122,130,1122,380)
        for row,(value,label) in enumerate(metrics):
            y=182+88*row
            f.text(1205,y,label,32,LABEL,475,limit=528)
            f.text(f.right,y,value,46,PAPER,520,True,align='right',limit=355)
    group=f"{data['chat']['requests']} chat and {data['prose']['requests']} prose replies"
    f.footer(f'{group}. The first text can include reasoning. Generation speed includes all output tokens.',
             [f'{group}  ·  All tokens count.',
              'The first text can include reasoning.'])
    f.save('service')


def read_context(path):
    """Reject partial sweeps and check every displayed rate against the timing."""
    with path.open(newline='') as source:
        runs = list(csv.DictReader(source))
    lengths = (1, 8, 32, 64, 128, 256, 512, 768, 1023)
    expected = [(length*1024, task) for length in lengths for task in ('conv','prose')]
    if [(int(r['context']),r['task']) for r in runs] != expected:
        raise ValueError('Expected complete chat and prose pairs at all nine lengths')
    values = {}
    for r in runs:
        n, seconds = int(r['generated']), float(r['decode_ms'])/1000
        accepted, drafted = int(r['accepted']), int(r['drafted'])
        if not 0 < n <= 256 or seconds <= 0 or r['finish'] not in ('stop','length'):
            raise ValueError('Expected one complete reply of up to 256 tokens')
        if abs(n/seconds-float(r['tok_s'])) > .00501 or not 0 <= accepted <= drafted:
            raise ValueError('Unexpected token rate or draft counts')
        task = r['task']
        point = int(r['context'])//1024
        rate = Decimal(r['tok_s'])
        fraction = Decimal(100)*accepted/drafted if drafted else None
        values.setdefault(point,{})[task] = (rate, fraction)
    return values


def context(phone, values):
    """Equally spaced categories show the measured lengths in test order."""
    f = Figure(phone, 1370 if phone else 873)
    f.heading('Generation by prompt length','Basalt  ·  Zen 5  ·  RTX 5090  ·  1M')
    x0, x1 = (92,654) if phone else (138,1196)
    y0, y1 = (467,205) if phone else (632,192)
    n = len(values)
    colors = {'conv':'#ff9f4e', 'prose':'#ebeff0'}

    def symbol(x, y, task, size):
        if task == 'conv':
            f.dot(x, y, size+2, BG)
            f.dot(x, y, size, colors[task])
        else:
            for a,c in ((size+4,BG),(size+1,colors[task])):
                f.draw.polygon(coords([(x-a,y),(x,y-a),(x+a,y),(x,y+a)]), fill=c)

    def legend(x, y, task):
        symbol(x,y-9 if phone else y-11,task,7 if phone else 9)
        f.text(x+19,y,'Chat' if task == 'conv' else 'Prose',26 if phone else 31,
               colors[task],560)

    # Choose a zero-based scale whose tick labels are whole numbers.
    peak = max(float(rate) for pair in values.values() for rate, pct in pair.values())
    unit = next(step for step in (10,20,25,40,50,75,100,125,150,175,200,250,300,400,500,750,1000)
                if 4*step >= peak*1.04)
    def xx(i):
        return x0 + i*(x1-x0)/(n-1)
    def yy(speed):
        return y0 - float(speed)*(y0-y1)/(4*unit)
    title_y = 159 if phone else 141
    f.text(f.pad, title_y, 'Output in tok/s', 26 if phone else 32, LABEL, 490)
    legend(445 if phone else 914,title_y,'conv')
    legend(587 if phone else 1099,title_y,'prose')
    for tick in range(5):
        y = yy(tick*unit)
        f.line(x0,y,x1,y,LINE,2)
        f.text(x0-15,y+8,str(tick*unit),23 if phone else 28,MUTED,470,True,align='right')
    for i, k in enumerate(values):
        x=xx(i)
        f.line(x,y1,x,y0,LINE,2)
        f.text(x,y0+40,f'{k:,}',20 if phone else 28,MUTED,470,True,align='center')
    f.text((x0+x1)/2,y0+91,'Input length in K tokens, in test order',
           24 if phone else 29,LABEL,465,align='center')
    for task in ('conv','prose'):
        points=[(xx(i), yy(pair[task][0])) for i,pair in enumerate(values.values())]
        color=colors[task]
        if task == 'conv':
            f.draw.line(coords(points),color,width=px(5 if phone else 6),joint='curve')
        else:
            for (x,y),(a,b) in zip(points,points[1:]):
                count=max(1,round(math.hypot(a-x,b-y)/(18 if phone else 23)))
                for j in range(count):
                    u,v=j/count,(j+.62)/count
                    f.line(x+(a-x)*u,y+(b-y)*u,x+(a-x)*v,y+(b-y)*v,color,4 if phone else 5)
        for (x,y), pair in zip(points, values.values(), strict=True):
            # A larger circle keeps both series visible when their rates coincide.
            close = abs(yy(pair['conv'][0]) - yy(pair['prose'][0])) < (16 if phone else 24)
            radius = 7 if phone else 10
            if close:
                radius += (4 if phone else 5) if task=='conv' else -1
            symbol(x, y, task, radius)

    # The side table keeps exact labels available even where points overlap.
    if phone:
        f.line(30,594,694,594)
        left, head, dy = 30,642,48
        a,b,c,d = 252,390,555,694
    else:
        f.line(1287,130,1287,726)
        left, head, dy = 1342,160,54
        a,b,c,d = 1591,1755,1938,2104
    legend((a+b)/2 - (82 if phone else 100),head,'conv')
    legend((c+d)/2 - (82 if phone else 100),head,'prose')
    label_size = 22 if phone else 27
    header_y = head+46 if phone else head+52
    f.text(left,header_y,'Input',label_size,LABEL,520)
    for x,s in zip((a,b,c,d),('tok/s','Accepted','tok/s','Accepted'),strict=True):
        f.text(x,header_y,s,label_size,LABEL,470,align='right')
    f.line(left,header_y+17,d,header_y+17)
    for i,(k,pair) in enumerate(values.items()):
        y=header_y+dy*(i+1)+8
        f.text(left,y,f'{k:,}K',24 if phone else 28,LABEL,455,True)
        for key,x,z in [('conv',a,b),('prose',c,d)]:
            rate,pct = pair[key]
            rate_size = (21 if rate >= 1000 else 25) if phone else 29
            f.text(x,y,number_text(rate,2),rate_size,colors[key],510,True,
                   align='right',limit=(109 if phone else 150))
            label = number_text(pct,1)+'%' if pct is not None else '–'
            f.text(z,y,label,23 if phone else 27,MUTED,450,True,align='right')
    f.footer('One greedy reply per task and length, up to 256 tokens. Repeated filler can change draft acceptance. 1K = 1,024 tokens.',
             ['One greedy reply per point, up to 256 tokens.',
              'Repeated filler can change draft acceptance.',
              '1K = 1,024 tokens.'])
    f.save('context')


def main():
    global root, out
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HERE.parents[1],
                        help='Basalt source root with Geist fonts and Basalt mark')
    parser.add_argument('--measurements', type=Path, help='Archived local comparisons')
    parser.add_argument('--context', type=Path, help='Complete synthetic prompt-length sweep CSV')
    parser.add_argument('--decode', type=Path, help='Measured portable and Zen 5 rates')
    parser.add_argument('--out', type=Path, default=HERE/'images')
    args=parser.parse_args()
    root=args.source
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    measurements=json.loads(args.measurements.read_bytes()) if args.measurements else None
    decode=json.loads(args.decode.read_bytes()) if args.decode else None
    sweep=read_context(args.context) if args.context else None
    for phone in (False,True):
        banner(phone)
        if measurements:
            latency(phone,measurements['followups'])
            memory(phone,measurements['memory'])
            service(phone,measurements['generation'])
            prefill(phone,measurements['fixed_replay'])
        if sweep:
            context(phone,sweep)
        if decode:
            speed(phone,decode)


if __name__=='__main__':
    main()
