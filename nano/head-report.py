#!/usr/bin/env python3
"""Read the CSV files in the evidence directory. Run in its nano folder."""
from pathlib import Path
import statistics as st, math, csv, collections
def q99(vals):return sorted(vals)[math.ceil(.99*len(vals))-1]
def select(name):
    vals=collections.defaultdict(lambda:collections.defaultdict(list))
    for i,p in enumerate(sorted(Path("kernel").glob("*/"+name+".csv"))):
        tag=p.parent.name
        with open(p) as f:
            for v in csv.DictReader(f):
                t=v['width']
                case=v.get('depth',v.get('scenario'))
                vals[case,t][tag].append(v)
                if t in '234':vals[case,'2..4'][tag].append(v)
    return vals
for group in ('replay','synthetic','equal','band'):
    if not (Path('parity/base')/(group+'-check.csv')).exists():continue
    rows={}
    for tag in ['base','nano']:
        data=list(csv.DictReader(open('parity/'+tag+'/'+group+'-check.csv')))
        assert all(x['bad']=='0' for x in data)
        if tag=='base':
            before=data
            print(group, 'cases',len(data),'selected',sum(int(r['accepted']) for r in data),'unselected',sum(int(r['rejected']) for r in data))
            for r in data:
                n=int(r['width'])
                rows[r['index'],r['depth']]=3168*int(r['union_rows'])+n*(262144*4+3456+4)+4*int(r['accepted'])
        else:assert data==before
    print('depth width | n per launch series | mean rescore us by run (ABBA BAAB) | pooled mean A B | p99 A B | logical GB/s A B | mean score+rescore us A B')
    for (d,t),by in sorted(select(group+'-timing').items()):
        assert len(by)==8
        ab=collections.defaultdict(list)
        means=[]
        for run,v in by.items():
            means.append(st.mean(float(r['rescore_us']) for r in v))
            ab[run.split('-')[1]].extend(v)
        def stats(x):
            u=[float(r['rescore_us']) for r in x]
            b=sum(rows[r['index'],r['depth']] for r in x)
            h=[float(r['score_us'])+float(r['rescore_us']) for r in x]
            return st.mean(u),q99(u),b/(1000*sum(u)),st.mean(h)
        print(d,t,len(v),' '.join('%.3f'%m for m in means),'|',' | '.join('%.3f %.3f'%pair for pair in zip(stats(ab['base']),stats(ab['nano']))))
for basename in ['synthetic-stress','edge-stress']:
    print(basename, 'width | union | n/run | medians us by run | pooled A B medians | p99 A B')
    for (d,t),by in sorted(select(basename).items()):
        if t=='2..4':continue
        ab=collections.defaultdict(list)
        med=[]
        for run,v in by.items():
            u=[float(r['rescore_us']) for r in v]
            med.append(st.median(u)); ab[run.split('-')[1]].extend(u)
        print(d,t,v[0]['union_rows'],len(v),' '.join('%.3f'%m for m in med),'|',*(round(f(ab[x]),3) for f in [st.median,q99] for x in ['base','nano']))
