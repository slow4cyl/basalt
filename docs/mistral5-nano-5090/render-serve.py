#!/usr/bin/env python3
"""Render Mistral 5 Nano serving figures from the two local data files.

Use Python 3.12+ with Pillow 13 and FreeType with WOFF2 support. Run with
--check to validate measurements, labels and layout without creating images.
No server, model, telemetry, network access or hardware tests are involved.
"""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import hashlib
import json
from math import ceil, isclose
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
GREEN, FIR, RED = '#0A2624', '#196957', '#A8273C'
IVORY, GOLD, SAGE = '#FFF7E6', '#F1BD65', '#A4CFC2'
LENGTHS = (1024, 8192, 32768, 65536, 131072, 262144, 524288, 786432, 1047552)
SCALE = 2


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def n(x, precision=1, signed=False):
    value = Decimal(str(x)).quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP)
    result = f'{value:,.{precision}f}'
    return ('+' if signed and value > 0 else '') + result


def change(old, new):
    return 100 * (new / old - 1)


def read_data(folder):
    doc = json.loads((folder / 'serve-results.json').read_bytes())
    path = folder / 'context.csv'
    check(doc['schema_version'] == 1 and doc['power_limit_w'] == 600, 'unexpected measurement type')
    check(hashlib.sha256(path.read_bytes()).hexdigest() == doc['curve']['csv_sha256'], 'context digest')
    for suite, count in [('full',105), ('short',15)]:
        cases = doc[suite]['requests']
        check(len(cases) == count, 'request count')
        for arm in ('upstream','r3'):
            build = doc[suite]['builds'][arm]
            check(build['context'] == (65536 if suite == 'short' else 1048576) and build['kv'] == 'fp8'
                  and build['spec'] == 4 and build['spill'] == 0, 'wrong context, cache, speculation or spill')
            for category in ('chat','prose','combined'):
                phase = 'natural' if suite == 'full' else 'seeded'
                label = f'{phase}/{category}'
                use = {category} if category != 'combined' else {'chat','prose'}
                rows = [r[arm] for r in cases if r['phase'] == phase and r['group'] in use and not r['warm']]
                m = doc[suite]['summary'][label][arm]
                check(m['requests'] == len(rows) == len(use) * (10 if suite == 'full' else 3), 'reply count')
                check(sum(t['tokens'] for t in rows) == m['tokens'] and
                      isclose(1000*m['tokens']/sum(t['decode_ms'] for t in rows),m['tok_s'],abs_tol=1e-6), 'rate')
                visible = [r['visible_ms'] for r in rows if r['visible_ms'] is not None]
                check(len(visible) == m['with_visible_time'] and
                      (not visible or isclose(median(visible),m['median_visible_ms'],abs_tol=.00001)), 'visibility')
    points = {}
    with path.open(newline='') as source:
        for row in csv.DictReader(source):
            a, size, task = row['build'],int(row['context']),row['task']
            key = (a,size,task)
            check(key not in points, 'duplicate point')
            check(int(row['prompt']) == int(row['read_n']) + int(row['reused']) ==
                  size - (63 if task == 'prefix' else 0), 'prompt accounting')
            check(0 < int(row['generated']) <= (1 if task=='prefix' else 256), 'answer length')
            rate=1000*int(row['generated'])/float(row['decode_ms'])
            check(isclose(rate,float(row['tok_s']),abs_tol=.000001), 'context rate')
            check(row['commit'] == doc['curve']['builds'][a]['revision'][:10], 'context revision')
            points[key] = row
    check(len(points) == 54, 'context count')
    for size in LENGTHS:
        for task in ('prefix', 'conv', 'prose'):
            check(points['upstream',size,task]['prompt_sha256']==points['r3',size,task]['prompt_sha256'],
                  'context inputs differ')
    return doc, points


def px(value):
    return round(value*SCALE)


@lru_cache(maxsize=96)
def font(root, size, weight, mono):
    name = 'geist-mono-latin-wght.woff2' if mono else 'geist-latin-wght.woff2'
    path = root / 'serve' / 'web' / 'fonts' / name
    f = ImageFont.truetype(str(path), px(size), layout_engine=ImageFont.Layout.BASIC)
    f.set_variation_by_axes([weight])
    return f


class Page:
    def __init__(self, root, phone, height):
        self.root, self.phone, self.h = root, phone, height
        self.w = 724 if phone else 2152
        self.pad = 32 if phone else 60
        self.right = self.w - self.pad
        self.commands, self.words = [], []

    def line(self, x, y, xx, yy, color=FIR, width=2):
        self.commands.append(('line', (px(x),px(y),px(xx),px(yy)), dict(fill=color,width=px(width))))

    def box(self, x, y, width, height, color):
        check(width >= 0 and height > 0 and x >= 0 and x+width <= self.w, 'bar bounds')
        self.commands.append(('rectangle', (px(x),px(y),px(x+width)-1,px(y+height)-1), dict(fill=color)))

    def dot(self,x,y,r,color):
        self.commands.append(('ellipse', (px(x-r),px(y-r),px(x+r),px(y+r)), dict(fill=color)))

    def poly(self,coords,color):
        self.commands.append(('polygon', [(px(x),px(y)) for x,y in coords], dict(fill=color)))

    def text(self,x,y,value,size,color=IVORY,weight=500,*,mono=False,align='left',limit=None):
        text=str(value)
        check(size >= (26 if self.phone else 28), 'small label')
        f=font(self.root,size,weight,mono)
        length=f.getlength(text)/SCALE
        if align=='right':
            x-=length
        elif align=='center':
            x-=length/2
        if limit is not None:
            check(length <= limit, f'{text!r} width {length} > {limit}')
        l,t,r,b=f.getbbox(text,anchor='ls')
        bounds=(x+l/SCALE,y+t/SCALE,x+r/SCALE,y+b/SCALE)
        check(bounds[0]>=0 and bounds[1]>=0 and bounds[2]<=self.w and bounds[3]<=self.h, f'{text} outside canvas')
        for prev,other in self.words:
            if min(bounds[2],prev[2])-max(bounds[0],prev[0])>1 and min(bounds[3],prev[3])-max(bounds[1],prev[1])>1:
                raise ValueError(f'labels overlap: {text!r} and {other!r}')
        self.words.append((bounds,text))
        self.commands.append(('text',(px(x),px(y)),dict(text=text,fill=color,font=f,anchor='ls')))

    def star(self,x,y,r,color=GOLD):
        s=.24*r
        self.poly([(x-r,y),(x-s,y-s),(x,y-r),(x+s,y-s),(x+r,y),(x+s,y+s),(x,y+r),(x-s,y+s)],color)

    def decorate(self):
        x,y=self.right-25,57 if self.phone else 68
        r=20 if self.phone else 24
        self.star(x,y,r)
        self.star(x-52,y-13,9,IVORY)
        self.line(x-33,y+14,x-69,y+4,SAGE,3)
        self.line(x-42,y+11,x-46,y-2,SAGE,3)
        self.line(x-51,y+9,x-63,y+17,SAGE,3)
        self.dot(x-32,y+14,10,RED)
        self.dot(x-20,y+22,7,RED)
        self.dot(x-34,y+11,2,IVORY)

    def top(self,title,explain):
        self.decorate()
        x=self.pad
        self.text(x,59 if self.phone else 79,'NANO  /  CHRISTMAS EDITION' if self.phone else
                  'MISTRAL 5 NANO   /   CHRISTMAS EDITION',26 if self.phone else 30,
                  GOLD,570,mono=True,limit=520 if self.phone else 1800)
        self.text(x,132 if self.phone else 170,title,52 if self.phone else 74,IVORY,640,limit=self.w-2*x)
        self.text(x,185 if self.phone else 231,explain,28 if self.phone else 36,SAGE,480,limit=self.w-2*x)

    def legend(self,y,*,curves=False):
        p=self.phone
        for x,clr,label in [(self.pad,SAGE,'Upstream'), (self.pad+(237 if p else 340),GOLD,'R3  ·  PGO + BOLT')]:
            size=28 if p else 33
            if curves:
                self.line(x,y-10,x+36,y-10,clr,4)
                self.mark(x+18,y-10,clr,7)
            else:
                self.box(x,y-(21 if p else 24),32,(20 if p else 23),clr)
            self.text(x+50,y,label,size,clr,570)
        if not p:
            self.text(self.right,y,'ZEN 5     /     FP8 KV     /     SPEC 4',28,SAGE,510,mono=True,align='right')

    def mark(self,x,y,clr,r):
        if clr == SAGE:
            self.dot(x,y,r+2,GREEN)
            self.dot(x,y,r,SAGE)
            self.dot(x,y,r*.53,GREEN)
        else:
            self.poly([(x-r,y),(x,y-r),(x+r,y),(x,y+r)],clr)

    def bottom(self,lines):
        size,gap= (26,36) if self.phone else (29,44)
        y=self.h - (38 if self.phone else 52) - (len(lines)-1)*gap
        self.line(self.pad,y-(49 if self.phone else 56),self.right,y-(49 if self.phone else 56))
        for line in lines:
            self.text(self.pad,y,line,size,IVORY,440,limit=self.w-2*self.pad)
            y+=gap

    def save(self,path,dry):
        print(f'{path.name} {self.w}x{self.h} • {len(self.words)} labels')
        if dry:
            return
        canvas=Image.new('RGB',(px(self.w),px(self.h)),GREEN)
        draw=ImageDraw.Draw(canvas)
        for cmd,pos,kwargs in self.commands:
            getattr(draw,cmd)(pos,**kwargs)
        scaled=canvas.resize((self.w,self.h),Image.Resampling.LANCZOS)
        scaled.save(path,format='PNG',compress_level=9)


def service(root,phone,doc):
    summary=doc["full"]["summary"]
    stats=summary['natural/combined']
    u,r=stats['upstream'],stats['r3']
    page=Page(root,phone,1250 if phone else 1080)
    x,right=page.pad,page.right
    page.top('Chat and prose' if phone else 'Chat and prose on one RTX 5090',
             '20 unseeded replies  ·  1M limit  ·  FP8 KV' if phone else
             '20 unseeded replies from short prompts    ·    1,048,576-token limit    ·    Decode speed in tokens per second')
    page.legend(258 if phone else 310)
    groups=[(label,summary['natural/'+group]) for label,group in
            [('Chat','chat'),('Prose','prose'),('Combined','combined')]]
    scale=ceil(max(results[key]['tok_s'] for _,results in groups for key in ('upstream','r3'))/50)*50
    if phone:
        page.text(x,325,'DECODE  /  TOKENS PER SECOND',26,SAGE,550,mono=True)
    for i,(label,d) in enumerate(groups):
        y=(391+i*195) if phone else (407+i*163)
        if not phone:
            page.line(x,y-52,right,y-52)
        page.text(x,y if phone else y+36,label,33 if phone else 46,IVORY,600)
        old,new=d['upstream']['tok_s'],d['r3']['tok_s']
        pct=change(old,new)
        page.text(right,y if phone else y+36,n(pct,1,True)+'%',32 if phone else 47,
                  GOLD if pct>0 else IVORY,610,align='right',mono=True)
        left=x if phone else x+312
        w=506 if phone else 1248
        h=24 if phone else 35
        for j,(v,clr) in enumerate([(old,SAGE),(new,GOLD)]):
            top=(y+25+51*j) if phone else y-28+j*62
            page.box(left,top,w*v/scale,h,clr)
            page.text(right if phone else right-320,top+(23 if phone else 32),n(v),31 if phone else 42,clr,575,align='right',mono=True)
    a,b=(v['median_visible_ms']/1000 for v in (u,r))
    if u['with_visible_time'] == r['with_visible_time'] == 20:
        coverage = 'All 20 replies per build had visible text.'
    else:
        coverage = f"Visible text in {u['with_visible_time']}/20 vs {r['with_visible_time']}/20 replies."
    if phone:
        page.text(x,965,'Median time to visible text',30,IVORY,555)
        page.text(x,1018,f'{n(a,2)} s',36,SAGE,605,mono=True)
        page.text(x+241,1018,f'{n(b,2)} s',36,GOLD,605,mono=True)
        page.bottom([coverage,
                     'Both use Zen 5. R3 adds PGO and BOLT.',
                     'Rates include reasoning. Reply lengths vary.'])
    else:
        page.text(x,892,'Median time to visible text',36,IVORY,550)
        page.text(x+612,892,'Upstream  '+n(a,2)+' s',34,SAGE,560,mono=True)
        page.text(x+1228,892,'R3  '+n(b,2)+' s',34,GOLD,560,mono=True)
        page.bottom([coverage+" Rates include reasoning and exclude prompt time.",
                     "Both builds use Zen 5. R3 adds profile-guided optimization and BOLT. Each build generated its own replies."])
    return page


def context(root, phone, points):
    page = Page(root,phone,1560 if phone else 1214)
    page.top("Nine prompt sizes" if phone else "Decode speed across nine prompt sizes",
             "Chat and prose  ·  Up to 256 new tokens" if phone else
             "Greedy decoding    ·    Up to 256 new tokens per reply    ·    1,024 to 1,047,552 input tokens")
    page.legend(249 if phone else 306,curves=True)
    rates = {k:float(r['tok_s']) for k,r in points.items() if k[2]!='prefix'}
    scale = ceil(max(rates.values())/200)*200
    for i,(task,name) in enumerate([('conv','Chat'),('prose','Prose')]):
        x0 = page.pad if phone else page.pad+1055*i
        width = page.w-2*page.pad if phone else 975
        title_y = 332+556*i if phone else 412
        left = x0+(72 if phone else 93)
        right = x0+width-(35 if phone else 49)
        top = title_y+(48 if phone else 72)
        bottom = top+(275 if phone else 343)
        page.text(x0,title_y,name,38 if phone else 44,IVORY,600)
        page.text(x0+width,title_y,'TOKENS / SECOND',26 if phone else 29,SAGE,510,mono=True,align='right')
        def xx(j):
            return left+(right-left)*j/(len(LENGTHS)-1)
        def yy(rate):
            return bottom-(bottom-top)*rate/scale
        for value in range(0,scale+1,200):
            y=yy(value)
            page.line(left,y,right,y,FIR,2)
            page.text(left-14,y+9,str(value),26 if phone else 29,SAGE,500,mono=True,align='right')
        for j,size in enumerate(LENGTHS):
            page.line(xx(j),bottom,xx(j),bottom+8,SAGE,2)
            page.text(xx(j),bottom+44,str(size//1024),26 if phone else 29,IVORY,520,mono=True,align='center')
        for arm,clr in [('upstream',SAGE),('r3',GOLD)]:
            coords=[(xx(j),yy(rates[arm,size,task])) for j,size in enumerate(LENGTHS)]
            for k in range(1,len(coords)):
                page.line(*coords[k-1],*coords[k],clr,4 if phone else 5)
            for x,y in coords:
                page.mark(x,y,clr,8 if phone else 10)
        y=bottom+(116 if phone else 137)
        page.text(x0,y,'At 1,047,552',27 if phone else 32,IVORY,550)
        old,new=(rates[arm,LENGTHS[-1],task] for arm in ('upstream','r3'))
        page.text(x0+(363 if phone else 528),y,n(old),31 if phone else 42,SAGE,600,mono=True,align='right')
        page.text(x0+(508 if phone else 754),y,n(new),31 if phone else 42,GOLD,600,mono=True,align='right')
        page.text(x0+width,y,n(change(old,new),1,True)+'%',27 if phone else 34,IVORY,565,mono=True,align='right')
    if phone:
        page.bottom(['Inputs in multiples of 1,024 tokens.',
                     'Equal spacing marks the nine tests.',
                     'Both use Zen 5. Prompt time excluded.'])
    else:
        page.bottom(['Input lengths in multiples of 1,024 tokens. Equal spacing marks the tested lengths. Rates exclude prompt time.',
                     'Both use one RTX 5090 with FP8 KV. Each prompt has one reply per build. R3 includes CPU profiling and BOLT.'])
    return page


def cache(root,phone,doc):
    page = Page(root,phone,1540 if phone else 1210)
    page.top('One report, two limits' if phone else "Reopening a 48,473-token report",
             'Prompt time in ms  ·  Lower is faster' if phone else
             'Plain-text completions    ·    Prompt time includes restoring the cache    ·    Lower is faster')
    page.legend(246 if phone else 308)
    x,right=page.pad,page.right
    panels=[]
    for suite,cap in [('short','64K'),('full','1M')]:
        selected=[r for r in doc[suite]['requests'] if r['group']=='raw48k' and r['name']!='1-switch']
        check([r['name'] for r in selected]==['1-insert','1-return','1-edit'],'inventory order')
        for r,length in zip(selected,(48473,48473,48472),strict=True):
            for key in ('upstream','r3'):
                check(r[key]['prompt']==length==r[key]['reused']+r[key]['fresh_tokens'],'cache accounting')
        panels.append((cap,selected))
    scale=ceil(max(d[k]['prompt_ms'] for _,rows in panels for d in rows for k in ('upstream','r3'))/250)*250
    if phone:
        page.line(x,280,right,280)
        page.text(x,328,'LIMIT',26,SAGE,545,mono=True)
        page.text(518,328,'PROMPT MS',26,SAGE,545,mono=True,align='right')
        page.text(right,328,'REUSED',26,SAGE,545,mono=True,align='right')
    else:
        page.text(x,427,'REQUEST',28,SAGE,550,mono=True)
        for j,(cap,_) in enumerate(panels):
            p=x+368+j*866
            page.text(p,406,cap+' limit',38,IVORY,600)
            page.text(p+595,406,'PROMPT MS',28,SAGE,550,mono=True,align='right')
            page.text(p+798,406,'REUSED',28,SAGE,550,mono=True,align='right')
    for i,label in enumerate(('First read','Return after switching tasks','Edit near the end')):
        y=395+i*280 if phone else 516+i*172
        page.line(x,y-(44 if phone else 58),right,y-(44 if phone else 58))
        if phone:
            page.text(x,y,label,32,IVORY,600,limit=650)
        else:
            parts=(['First read'],['Return after','switching tasks'],['Edit near the end'])[i]
            for k,line in enumerate(parts):
                page.text(x,y+30+(k-(len(parts)-1)*.5)*45,line,36,IVORY,565,limit=344)
        for j,(cap,rows) in enumerate(panels):
            p=x+368+j*866
            d=rows[i]
            if phone:
                page.text(x,y+68+96*j,cap,30,IVORY,570,mono=True)
            for b,(key,clr) in enumerate([('upstream',SAGE),('r3',GOLD)]):
                v=d[key]['prompt_ms']
                top=y+23+j*96+b*38 if phone else y-28+b*62
                left=x+95 if phone else p
                width=235 if phone else 385
                page.box(left,top,width*v/scale,21 if phone else 32,clr)
                a=(top+21 if phone else top+31)
                page.text(518 if phone else p+595,a,n(v,1),28 if phone else 37,clr,580,mono=True,align='right')
                page.text(right if phone else p+798,a,n(d[key]['reused'],0),28 if phone else 37,clr,580,mono=True,align='right')
    totals=[sum(row['upstream']['prompt_ms']-row['r3']['prompt_ms'] for row in rows)/1000 for _,rows in panels]
    check(totals[0]<0<totals[1],'unconfirmed direction')
    if phone:
        page.line(x,1203,right,1203)
        page.text(x,1250,'R3 across all three reads',29,IVORY,545)
        page.text(x,1308,'64K   '+n(-totals[0],2)+' s longer',31,SAGE,560,mono=True)
        page.text(x,1356,'1M    '+n(totals[1],2)+' s saved',31,GOLD,560,mono=True)
        page.bottom(['Reused counts are input tokens.',
                     '48,473 input tokens, then 48,472 after edit.',
                     'Excludes the other task and reply time.'])
    else:
        page.line(x,955,right,955)
        page.text(x,1028,'Three reads',37,IVORY,565)
        page.text(x+368,1028,'64K    R3 took '+n(-totals[0],2)+' s longer',37,SAGE,575,mono=True)
        page.text(x+1234,1028,'1M     R3 saved '+n(totals[1],2)+' s',37,GOLD,575,mono=True)
        page.bottom(['Reused counts are input tokens. The first read and return had 48,473 tokens each. The edit had 48,472.',
                     'Each row is one request per build. Totals exclude the switch and generation. Both builds target Zen 5 and use FP8 KV.'])
    return page


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE.parents[1],help='source root containing the bundled fonts')
    parser.add_argument('--data',type=Path,default=HERE)
    parser.add_argument('--out',type=Path,default=HERE/'images')
    parser.add_argument('--check',action='store_true',help='check figures without creating images')
    args=parser.parse_args()
    doc,points=read_data(args.data)
    names=doc['figures']
    check(names and set(names)<= {'service','context','cache'} and len(names)==len(set(names)),'figure manifest')
    if not args.check:
        args.out.mkdir(parents=True,exist_ok=True)
    for name in names:
        method={'service':service,'context':context,'cache':cache}[name]
        for phone,suffix in [(True,'phone'),(False,'web')]:
            canvas=method(args.root,phone,doc if name in ('cache','service') else points)
            canvas.save(args.out / f'{name}-{suffix}.png',args.check)


if __name__=='__main__':
    main()
