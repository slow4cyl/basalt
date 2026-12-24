#!/usr/bin/env python3
"""Use from the evidence directory. A and B always denote process-level baselines and candidates."""
from pathlib import Path as P
from collections import defaultdict,Counter
import json,hashlib,csv,math,statistics as st,sys
mean=st.mean
def p99(values):return sorted(values)[math.ceil(.99*len(values))-1]
def sha(values):
    return hashlib.sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()
def fmt(values):return ', '.join(f'{i:.3f}' for i in values)
def delta(a,b):return 100*(mean(b)/mean(a)-1)
def summary(label,items,full=False):
    a=[v for arm,v in items if arm=='base']; b=[v for arm,v in items if arm!='base']
    assert len(a)==len(b) and len(a) in (2,4)
    if full:print(f'{label}  {fmt([x for arm,x in items])}')
    if not mean(a):print(label,fmt(a),"->",fmt(b),"percent undefined");return
    print(f'{label:31s} {mean(a):10.4f} -> {mean(b):10.4f}  {delta(a,b):+8.3f}%  range(A)={100*(max(a)-min(a))/mean(a):.3f}%')
    if full:
        pairs=[dict(items[x:x+2]) for x in range(0,len(items),2)]
        print('  adjacent B/A percent',fmt(delta([q['base']],[q['glimmer']]) for q in pairs))
        print('  four-launch blocks percent',fmt(delta(a[i:i+2],b[i:i+2]) for i in range(0,len(a),2)))
        print(f'  if slowest A removed {delta(sorted(a)[:-1],b):+.3f}%')
def table(root,order):
    print('\n'+str(root),order)
    out=[]
    for i,x in enumerate(order,1):
        arm='base' if x=='A' else 'glimmer'
        d=P(root)/(str(i)+'-'+arm)
        assert '600.00 W' in (d/'gpu.log').read_text()
        out.append((arm,d))
    return out
def native(group,order):
    data=[];ids=[];requests=[];traces=[];widths=[];gl=[];decs=[]
    for name,d in table(group,order):
        cfg=json.load(open(d/'config.json'))
        rec=json.load(open(d/'results.json'))
        inf=(d/'info.txt').read_text()
        log=(d/'engine.log').read_text()
        rev=(P('build')/name/'commit').read_text().strip()[:10]
        assert 'commit='+rev in inf and 'spec='+str(cfg['spec']) in inf
        assert 'kv='+cfg['kv'] in inf and 'gpu_weight_bytes=17537523712 host_weight_bytes=0' in inf
        assert 'spill_experts=0 spill_total=0 spill_bytes=0' in inf and 'DFlash 2' in log
        assert ('global layers in host NUMA VMM' in log)==(cfg['placement']=='host')
        assert cfg['prefix']==rec[0]['requested'] and cfg['tails']==[r['requested'] for r in rec[1:]]
        for j,r in enumerate(rec):
            prev=rec[j-1]['n'] if j else 0
            assert r['index']==j and r['read']==r['requested']==r['n']-r['reused'] and prev==r['reused']
            a=r['reply'].split()
            assert a[5] in ('length','stop') and int(a[1])==len(r['tokens']) and int(a[2])==r['n']
            assert int(a[14])==r['read'] and int(a[8])==prev and r['read_ms']==float(a[17])
        ids.append([x['tokens'] for x in rec]); requests.append([x['request_sha256'] for x in rec])
        data.append((name,rec))
        draft=(d/'draft.log').read_text().splitlines()
        decs.append([s.split()[:4] for s in draft if s.startswith('W ')])
        f=d/'dispatch.txt'
        if f.exists():
            lines=f.read_text().splitlines()
            assert lines[0]=='# status 0 0' and not any('dropped' in s for s in lines)
            rows=sorted((s.split() for s in lines[1:] if 'attn_prompt_kernel' in s),key=lambda q:int(q[0]))
            short=[s for s in rows if 'attn_prompt_kernelILi0ELi32ELi4ELi0ELb0E' in s[-1]]
            expected=[]
            if name=='glimmer' and cfg['placement']=='host':
                for r in rec:
                    at=r['reused'];dest=r['n']-1
                    while at<dest:
                        limit=min(dest,(at//2048+1)*2048)
                        n=limit-at
                        if (limit-1)%2048>=16 and at>0 and limit>=4096 and n<=170:
                            expected.extend([2*((n+1)//2 if n>85 else n)]*13)
                        at=limit
            assert [int(r[4]) for r in short]==expected and all(r[7]=='224' for r in short),(name,len(expected),len(short))
            print(name,'all attention',len(rows),'short',len(short),'short grids',sorted(Counter(expected).items()),'short in graph',sum(int(s[3])!=0 for s in short))
            print('  kernel parameters/counts',sorted(Counter(q[-1].split('attn_prompt_kernelI')[1].split('EEv')[0] for q in rows).items()))
    assert all(r==ids[0] for r in ids) and all(r==requests[0] for r in requests)
    print('requests per arm launch',len(ids[0]),'generated IDs per launch',sum(map(len,ids[0])),'all launches identical')
    print('  request hash vector',sha(requests[0]),'ID vector',sha(ids[0]))
    print('  distinct width, accepted, lookup paths',len(set(map(sha,decs))))
    if 'trace' in group:return
    n=9 if group=='long' else 6
    print('actual prefix',data[0][1][0]['n'],'all following reads start at the previous exact length')
    for what in ['read_ms','first_ms']:
        def stat(label,pick,full=False):
            summary(label,[(arm,pick(r)) for arm,r in data],full)
        stat('cold '+what,lambda r:r[0][what],True)
        stat('first trio mean '+what,lambda r:mean(x[what] for x in r[1:4]),True)
        stat('all trios mean '+what,lambda r:mean(x[what] for x in r[1:n+1]),True)
        stat('all trios sum '+what,lambda r:sum(x[what] for x in r[1:n+1]))
        for w in [59,65,47]:
            stat('all '+str(w)+' '+what,lambda r:mean(x[what] for x in r[1:n+1] if x['requested']==w))
        for j in range(n+1,len(data[0][1])):
            w=data[0][1][j]['requested']
            stat('+'+str(w)+' '+what,lambda r:r[j][what],w==172)
        for arm in ['base','glimmer']:
            v=[x[what] for name,rr in data if name==arm for x in rr[1:n+1]]
            print('  pooled',arm,what,'N, median, p99, max',len(v),st.median(v),p99(v),max(v))
def micro(group='micro'):
    items=table(group,'ABBABAAB')
    raw=defaultdict(list);checks=[];maxes=[]
    for arm,d in items:
        rows=list(csv.DictReader(open(d/'timing.csv')))
        assert len(rows)==5*21*11
        digests={};samples=defaultdict(list)
        for r in rows:
            p=int(r['prefix']);w=int(r['rows']);k=(p,w)
            assert not int(r['bad']) and int(r['stage_used'])==int(w>=(1 if arm=='glimmer' else 128))
            assert digests.setdefault(k,r['sha256'])==r['sha256']
            samples[k].append(float(r['us']))
        checks.append(sorted(digests.items()))
        maxes.append(tuple(max(float(x[c]) for x in rows) for c in ['maxabs_cpu','maxrel_cpu','rms_rel_cpu']))
        for key,ts in samples.items():
            assert len(ts)==11
            raw[key].append((arm,st.median(ts),ts))
    assert all(h==checks[0] for h in checks) and all(e==maxes[0] for e in maxes)
    print('cases per launch',len(checks[0]),'distinct geometry vector',sha(checks[0]))
    print('elements in one entire output set',sum(w*4096 for (p,w),digest in checks[0]))
    print('CPU reference at prefix 4096 max(abs), max(rel), max(case RMS relative)',*maxes[0])
    print('A and B times are means of per-process medians, each of 11 samples. P99 pools 44 samples per arm.')
    print('prefix,rows,mean_median_us_A,mean_median_us_B,delta_percent,p99_A_us,p99_B_us,A_TFLOPS,B_TFLOPS,ordered_medians')
    eligible=[]
    for (p,w),alltimes in sorted(raw.items()):
        a,b=[mean(x[1] for x in alltimes if x[0]==tag) for tag in ['base','glimmer']]
        pa,pb=[p99([v for x in alltimes if x[0]==tag for v in x[2]]) for tag in ['base','glimmer']]
        flops=4*32*128*w*(p+(w+1)/2)
        change=100*(b/a-1)
        if w<=170:eligible.append(change)
        print(f'{p},{w},{a:.3f},{b:.3f},{change:+.3f},{pa:.3f},{pb:.3f},{flops/a/1e6:.4f},{flops/b/1e6:.4f},'+fmt(x[1] for x in alltimes))
    print('eligible cases N, min/max delta percent',len(eligible),min(eligible),max(eligible))
orders={'follow':'ABBABAAB','trace':'AB','default':'ABBA','negative-trace':'AB','long':'ABBABAAB','micro':'ABBABAAB'}
for group in (sys.argv[1:] or orders):
    if group=='micro':micro()
    else:native(group,orders[group])
