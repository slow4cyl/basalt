#!/usr/bin/env python3
"""Summarize raw cold launches without treating repeated windows as independent runs."""
from pathlib import Path
import sys, collections, json, math, statistics as st, csv, random
def tail(vals, f=.99):
    return sorted(vals)[max(0,math.ceil(f*len(vals))-1)]
def table(series,stat):
    for label,dd in series.items():
        aa,bb=[],[]
        for seq,values in sorted(dd.items()): (aa if seq.endswith('-base') else bb).append(stat(values))
        if not aa or not bb:continue
        am,bm=st.mean(aa),st.mean(bb)
        change='%+6.3f%%'%(100*(bm/am-1)) if am else 'n/a'
        span='%.3f%%'%(100*(max(aa)-min(aa))/am) if am else 'n/a'
        print(f'{label:26s}', ' '.join(f'{stat(v):8.4f}' for _,v in sorted(dd.items())),
              '| %.5f %.5f %s'%(am,bm,change),'| A span '+span)
def group():
    return collections.defaultdict(lambda:collections.defaultdict(list))
for path in sys.argv[1:]:
    root=Path(path)
    if not root.exists():continue
    print('\n'+path)
    normal=group(); overall=group();tseries=group(); durations=group(); widths=group()
    for directory in sorted(root.glob('[0-9]*-*')):
        name=directory.name
        args=directory/'results.json'
        names=[]
        if args.is_file() and args.stat().st_size:
            record=json.loads(args.read_text())
            for r in record['results']:
                fixture=r['test'].replace('tg ','')
                names.append(fixture)
                if 'prompt_ms' in r:
                    normal[fixture+' first_ms' if r['repetition']==1 else fixture+' repeat_ms'][name].append(r['prompt_ms'])
                    normal[fixture+' reused'][name].append(r['reused_tokens'])
                    continue
                for field in ['ms_per_window','passes_per_s','tokens','tok_s','accepted','windows','acceptance_pct','mix_verify_ms','hit_pct']:
                    if field in r:normal[fixture+' '+field][name].append(r[field])
                if 'windows' in r:
                    overall['decode ms'][name].append(r['decode_ms'])
                    overall['windows'][name].append(r['windows'])
                normal[fixture+' ms/token'][name].append(r['decode_ms']/r['tokens'])
        elif (directory/'requests.json').exists():
            for r in json.loads((directory/'requests.json').read_text()):
                if r['case']=='forced':continue
                names.append(r['case'])
                normal[r['case']+' gen'][name].append(r['gen'])
                normal[r['case']+' wall_ms'][name].append(r['wall_ms'])
                done=r['reply'].split()
                n=int(done[16]);lat=float(done[4])
                assert n>0
                normal[r['case']+' ms_per_window'][name].append(lat/n)
                normal[r['case']+' passes_per_s'][name].append(1000*n/lat)
                overall['decode ms'][name].append(lat); overall['windows'][name].append(n)
        else:continue
        draft=next((p for p in [directory/'engine/draft.log',directory/'draft.log'] if p.exists()),None)
        ix=-1
        if draft:
            for line in draft.read_text().splitlines():
                s=line.split()
                if not s:continue
                if s[0]=='R':ix+=1;continue
                if s[0]!='W' or ix<0 or ix>=len(names) or names[ix].startswith('pp'):continue
                t=int(s[1]); a=int(s[2]); suffix=int(s[3])
                if suffix or not 1<=t<=4:continue
                width='T'+str(t);test=names[ix]
                val=float(s[5])
                for k in [width,test+' '+width]:
                    tseries[k][name].append(val)
                    durations[k][name].append(sum(map(float,s[4:7])))
                    widths[k][name].append(1)
    if overall.get('decode ms'):
        for tag,v in overall['decode ms'].items():
            tot=sum(v);wins=sum(overall['windows'][tag])
            normal['pooled ms/window'][tag]=[tot/wins];normal['pooled passes/s'][tag]=[1000*wins/tot]
    print('Per-run means | mean A, mean B, relative change B/A | range A / mean A')
    table(normal,st.mean)
    for title,tvals in [('verify ms',tseries),('pre + verify + post ms',durations)]:
        print('Pooled descriptive '+title+' (nearest-rank p99, no lookup or prefill)')
        for k,g in sorted(tvals.items()):
            vals=[]
            for aa in [True,False]:
                x=[m for s,w in g.items() if s.endswith('-base')==aa for m in w]
                if not x: break
                vals.append((len(x),round(st.mean(x),5),round(st.median(x),5),round(tail(x),5)))
            print(k, *vals)
