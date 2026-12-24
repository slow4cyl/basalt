#!/usr/bin/env python3
"""Check the attestations against the text records. Run from the nano folder."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, json, statistics as st, sys
P=Path
arms={'A':'base','B':'nano'}
def tag(x): return arms[x]
revs={k:(P('build')/x/'commit').read_text().strip()[:10] for k,x in arms.items()}
def hashbytes(v):return hashlib.sha256(v).hexdigest()
def summary(v):return ', '.join(str(x) for x in v)
def digest(path):return hashbytes(path.read_bytes())
def trace(d):
    counts=Counter()
    lines=(d/'dispatch.txt').read_text().splitlines()
    assert lines[0]=='# status 0 0' and not any('dropped' in line for line in lines)
    for row in lines[1:]:
        if 'mx_vrescore' not in row:continue
        v=row.split()
        kind='striped' if 'mx_vrescore_striped_kernel' in row else 'general'
        assert v[4]==('256' if kind=='striped' else '340') and v[7]=='512'
        counts[kind]+=1
        if int(v[3]):counts[kind+'_in_graph']+=1
    print(d,dict(counts))
    assert counts['general']>0 and ((counts['striped']>0)==(d.name.endswith('nano')))
    if d.parent.name=='profile':
        bytime=sorted((int(v[0]),int(v[4]),int(v[3])) for v in (row.split() for row in lines if 'mx_vrescore' in row))
        groups=[]
        for line in (d/'draft.log').read_text().splitlines():
            v=line.split()
            if not v:continue
            if v[0]=='R':groups.append([])
            if v[0]=='W':groups[-1].append(int(v[1]))
        assert len(groups)==8 and len(bytime)==sum(map(len,groups))
        for key,ww in zip(['conv','struct','prose','forced1','forced2','forced3','forced4','forced5'],groups):
            group=bytime[:len(ww)]
            bytime=bytime[len(ww):]
            widths=[k for _,k,_ in group]
            expected=[256 if d.name=='nano' and 2<=t<=4 else 340 for t in ww]
            assert widths==expected, (d,key,len([i for i,j in zip(widths,expected) if i!=j]))
            print(' ',key,'striped/total',widths.count(256),len(ww),'striped in graph',sum(k==256 and g>0 for _,k,g in group))
def compare(label,h):
    print(label, len(h),'launches',len(set(h)),'distinct sequences')
    if len(set(h))==1:print('  sha256',h[0])
def measure(root,order):
    folder=P(root)
    series=[];paths=[];ticks=[];gens=[];raw=[];windows=[];cache=[]
    for i,key in enumerate(order,1):
        d=folder/(f'{i}-{tag(key)}' if root!='profile' else tag(key))
        if root in ('profile','proof'):trace(d)
        if root in ('profile','minp'):
            ready=(d/'ready.txt').read_text()
            assert 'commit='+revs[key] in ready and 'expert_slots=5510' in ready and 'spill_experts=0' in ready
            assert 'main card 190, second card 0, RAM 322, file 0' in (d/'engine.log').read_text()
            recs=json.loads((d/'requests.json').read_text())
            rr=[r for r in recs if r['case']!='forced']
            calls=[r['reply'].split() for r in rr]
            raw.append(digest(d/'score-hashes.csv'))
            assert len(list(csv.DictReader(open(d/'score-hashes.csv'))))==480
            assert (d/'score-hashes.csv').read_bytes()==P('profile/base/score-hashes.csv').read_bytes()
            gens.append(hashbytes('\n'.join(r['sha256'] for r in rr).encode()))
            assert len(rr)==3 and all(r['gen']==768 for r in rr)
            total=sum(float(z[4]) for z in calls); n=sum(int(z[16]) for z in calls)
            draft=d/'draft.log';num=3;skip=set()
        else:
            b=json.loads((d/'results.json').read_text())
            a=b['engine_info']
            assert b['commit']==a['commit']==revs[key] and b['power_limit']=='600 W'
            assert a['expert_slots']==('5320' if root=='control' else '5510') and a['spill_experts']==a['spill_bytes']=='0'
            log=(d/'engine/engine.log').read_text()
            assert 'main card 190, second card 0, RAM 322, file 0' in log and 'promoted 0, dropped 0' in log
            rr=[r for r in b['results'] if r['test'].startswith('tg ')]
            pp=[r for r in b['results'] if r['test'].startswith('pp')]
            assert all(r['reused_tokens']==0 and r['prompt_tokens']==14856 for r in pp)
            cache.append([r['prompt_ms'] for r in pp])
            total=sum(r['decode_ms'] for r in rr)
            n=sum(r.get('windows',0) for r in rr)
            num=len(b['results']); draft=d/'engine/draft.log'
            skip={i for i,r in enumerate(b['results'],1) if r['test'].startswith('pp')}
            if not n:n=sum(r['tokens'] for r in rr)
        series.append((key,total/n)); windows.append(n)
        lines=draft.read_text().splitlines() if draft.exists() else []
        data=[];widths=Counter();ix=0
        for v in lines:
            if v.startswith('R '):ix+=1
            if ix==0 or ix in skip:continue
            if v.startswith('R ') and ix<=num:data.append('R')
            if ix>num:break
            if v.startswith('W '):
                fields=v.split()
                data.append(' '.join(fields[:4]))
                widths[int(fields[1])]+=1
        if widths:
            if root!='control':assert sum(widths.values())==n,(d,n,widths)
            paths.append(hashbytes('\n'.join(data).encode()))
            ticks.append(dict(sorted(widths.items())))
    print(root,order,'counts',summary(windows))
    if paths:
        compare('  sequence of width / accepted / from_lookup in draft log',paths)
        if root in ('minp','profile','fixed','matched'):assert len(set(paths))==1
        print('  width counts',ticks[0] if len(set(paths))==1 else ticks)
    if raw:
        compare('  generated token SHA-256 strings joined with LF',gens)
        compare('  forced rows CSV',raw)
        assert len(set(gens))==len(set(raw))==1
    if cache:print('  prefill ms by launch',cache)
    if root in ('proof','profile'):return
    av=[x for k,x in series if k=='A'];bv=[x for k,x in series if k=='B']
    delta=lambda a,b:100*(st.mean(b)/st.mean(a)-1)
    print('  decode ms per window (per token if no windows)',summary(round(x,6) for _,x in series))
    print('  B/A %.4f%%, A span %.4f%%, without slowest A %.4f%%'%(delta(av,bv),100*(max(av)-min(av))/st.mean(av),delta(sorted(av)[:-1],bv)))
    print('  adjacent pair deltas, B/A percent',summary(round(delta([pair['A']],[pair['B']]),4) for i in range(0,len(series),2) for pair in [dict(series[i:i+2])]))
    print('  four-run block deltas, B/A percent',summary(round(delta(av[i:i+2],bv[i:i+2]),4) for i in range(0,len(av),2)))
for src in ['replay','synthetic','equal','band']:
    if not (P('parity/base')/(src+'-check.csv')).exists():continue
    rows=list(csv.DictReader(open('parity/base/'+src+'-check.csv')))
    for kind in ['0','7']:
        sub=[r for r in rows if r['depth']==kind]
        data=defaultdict(list)
        for d in sorted(P('kernel').iterdir()):
            for r in csv.DictReader(open(d/(src+'-timing.csv'))):
                if r['depth']==kind and int(r['width']) in range(2,5):
                    data[(r['index'],r['width'],r['sample'])].append(float(r['rescore_us']))
        dc=[st.mean(v[i] for i in (1,2,4,7))-st.mean(v[i] for i in (0,3,5,6)) for v in data.values()]
        assert len(dc)==sum(r['width'] in ('2','3','4') for r in sub)
        print(src,'depth',kind,'all widths',len(sub),'calls',sum(int(r['accepted']) for r in sub),'selected',sum(int(r['rejected']) for r in sub),'untouched')
        print('  eligible windows compared by index across 4 launches per arm, B-A in us')
        print('  n',len(dc),'faster',sum(x<0 for x in dc),'tied',sum(x==0 for x in dc),'slower',sum(x>0 for x in dc),'mean, median, min, max',*(round(f(dc),4) for f in [st.mean,st.median,min,max]))
for label,order in [('engine','ABBABAAB'),('fixed','ABBABAAB'),('matched','ABBABAAB'),('profile','AB'),('minp','ABBABAAB'),('control','ABBABAAB'),('proof','AB')]:
    if len(sys.argv)==1 or label in sys.argv:measure(label,order)
