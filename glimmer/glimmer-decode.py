#!/usr/bin/env python3
"""Compare the seeded generation work twice and inspect the structured fixture by width and lookup source."""
import collections,hashlib,json,math,statistics as st
from pathlib import Path as P
def p99(v):return sorted(v)[math.ceil(.99*len(v))-1]
def fmt(v):return ', '.join('%.5f'%x for x in v)
def key(d):return 'A' if d.name.endswith('-base') else 'B'
def delta(a,b):return 100*(st.mean(b)/st.mean(a)-1)
def metric(label,data,detail):
    ordered=[v for arm,v in data]
    a,b=[[v for arm,v in data if arm==which] for which in 'AB']
    assert len(a)==len(b)
    print(f'{label:26s} {st.mean(a):.6f} -> {st.mean(b):.6f} {delta(a,b):+.4f}%  A range {100*(max(a)-min(a))/st.mean(a):.4f}%')
    if detail:
        print('  order',fmt(ordered))
        print('  four-run deltas %',fmt([delta(a[i:i+2],b[i:i+2]) for i in range(0,len(a),2)]))
def runs(d):
    r=json.load(open(d/'results.json'))
    req=r['results']
    draft=(d/'engine/draft.log').read_text().strip().splitlines()
    n=-1;data=collections.defaultdict(list)
    for line in draft:
        q=line.split()
        if q[0]=='R':n+=1
        if q[0]!='W' or n<0 or n>=len(req) or not req[n]['test'].startswith('tg '):continue
        data[req[n]['test']].append([*map(int,q[1:4]),*map(float,q[4:7])])
    gen=[x for x in req if x['test'].startswith('tg ')]
    assert all(len(data[r['test']])==r['windows'] for r in gen)
    events=[[k,[v[:3] for v in values]] for k,values in data.items()]
    signature=hashlib.sha256(json.dumps(events,separators=(',',':')).encode()).hexdigest()
    return gen,data,signature
sets=['engine','confirm']
grouped={}
for group in sets:
    byrun=[(key(p),*runs(p)) for p in sorted(P(group).glob('[1-8]-*'))]
    assert ''.join(tag for tag,*_ in byrun)=='ABBABAAB'
    grouped[group]=byrun
grouped['both']=sum(grouped.values(),[])
for extra in ('device','focused','isolate'):
    if P(extra).exists():grouped[extra]=[(key(p),*runs(p)) for p in sorted(P(extra).glob('[1-8]-*'))]
for name,byrun in grouped.items():
    print(name)
    sig=set(q[-1] for q in byrun)
    print('distinct generation width / acceptance / lookup paths',len(sig))
    if len(sig)==1:print('path SHA256',next(iter(sig)))
    vals=collections.defaultdict(list)
    details=collections.defaultdict(list)
    for tag,gen,series,_ in byrun:
        dec=sum(x['decode_ms'] for x in gen)
        wins=sum(x['windows'] for x in gen)
        vals['ms/window'].append((tag,dec/wins))
        vals['passes/s'].append((tag,1000*wins/dec))
        for it in gen:
            k=it['test']
            vals[k+' ms/window'].append((tag,it['decode_ms']/it['windows']))
            vals[k+' passes/s'].append((tag,1000*it['windows']/it['decode_ms']))
            records=series[k]
            for i,title in enumerate(['before','verify','after'],3):
                vals[k+' '+title].append((tag,st.mean(q[i] for q in records)))
            for lookup in [0,1]:
                values=[q[4] for q in records if q[2]==lookup]
                if values:
                    title=k+(' suffix' if lookup else ' other')
                    vals[title+' verify'].append((tag,st.mean(values)))
            if k=='tg struct':
                for t,_,suffix,pre,verify,post in records:details[t,suffix].append((tag,verify))
    for label,seq in vals.items():
        if not all(v for _,v in seq) or len(seq)!=len(byrun):continue
        metric(label,seq,label in ['ms/window','passes/s','tg struct ms/window'])
    print('structured generation, verify interval only, pooled by actual width and lookup source')
    print('width,from_lookup,nA,nB,mean_ms_A,mean_ms_B,change_percent,p99_ms_A,p99_ms_B')
    for (width,source),records in sorted(details.items()):
        a,b=[[v for name,v in records if name==x] for x in 'AB']
        if a and b:print(width,source,len(a),len(b),fmt([st.mean(a),st.mean(b),delta(a,b),p99(a),p99(b)]),sep=',')
