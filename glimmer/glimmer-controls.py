#!/usr/bin/env python3
"""Check the separate host, graph and dispatch controls without pooling them with performance measurements."""
from pathlib import Path as P
import csv,collections,hashlib,json,re
def sha(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def records(p):return list(csv.DictReader(p.open()))
def read(path):
    d=P(path)
    arm=d.name.rsplit('-',1)[1]
    assert arm in ('base','glimmer')
    txt=(d/'info.txt').read_text()
    rev=(P('build')/arm/'commit').read_text().strip()[:10]
    weight='17537523712' if 'spec=16 ' in txt else '15668011008'
    assert 'commit='+rev in txt and 'gpu_weight_bytes='+weight+' host_weight_bytes=0' in txt
    assert 'spill_experts=0 spill_total=0 spill_bytes=0' in txt and '600.00 W' in (d/'gpu.log').read_text()
    tr=d/'dispatch.txt'
    if tr.exists():
        data=tr.read_text().splitlines()
        assert data[0]=='# status 0 0' and not any('dropped' in s for s in data)
        attn=[s for s in data if 'attn_prompt_kernel' in s]
        changed=[s for s in attn if 'attn_prompt_kernelILi0ELi32ELi4ELi0ELb0E' in s]
        assert not changed or arm=='glimmer'
        grids=sorted(collections.Counter(int(x.split()[4]) for x in changed).items())
        print(d,'short/all',len(changed),len(attn),'short grid counts',grids)
        if d.parent.name=='hybrid':
            s=(d/'engine.log').read_text()
            match=re.search(r'host-VMM auto: (\d+) of (\d+) global layers in VRAM, (\d+) in host NUMA VMM',s)
            dev,total,host=map(int,match.groups())
            print(d,'global layers on device, host',dev,host)
            assert dev+host==total==13 and min(dev,host)>0
    return json.load(open(d/'results.json'))
def pair(name):
    return [read(P(name)/k) for k in ['1-base','2-glimmer']]
def check(tag,data):
    assert data[0]==data[1],tag
    print(tag,'request and output digest',sha(data[0]),'reference token count',sum(len(x[1]) for x in data[0]))
def series(label,data):
    out=[]
    for rows in data:
        assert len(rows)==9
        for i,x in enumerate(rows):
            assert x['read']==x['requested'] and x['n']==x['read']+x['reused']
            assert x['reused']==(rows[i-1]['n'] if i else 0)
            assert len(x['tokens'])==int(x['reply'].split()[1])
        out.append([(r['request_sha256'],r['tokens']) for r in rows])
    check(label,out)
for kv in ['nvfp4','fp8','fp16','int8']:
    series('host '+kv,[read('formats/'+kv+'-'+tag) for tag in ['base','glimmer']])
series('auto int8',pair('hybrid'))
out=[]
for d in pair('multi'):
    ref=d['reference']
    assert len(ref)==2 and [q['order'] for q in d['rotations']]==[[0,1],[1,0]]
    for run in d['rotations']:
        for slot,j in enumerate(run['order']):assert run['tokens'][str(slot)]==ref[j]['tokens']
    out.append([(x['ids'],x['tokens']) for x in ref])
check('slots both orders',out)
out=[]
for d in pair('abort'):
    for tag in ['interrupted','prefill_stop']:
        q=d[tag]
        assert q['reply'].split()[5]=='cancel'
        print(tag,'read',q['reply'].split()[14],'of',q['n'],'generated',len(q['tokens']))
    assert int(d['prefill_stop']['reply'].split()[14])<d['prefill_stop']['n']
    cut=d['interrupted']['tokens']
    assert cut and cut==d['repeat']['tokens'][:len(cut)]
    assert d['interrupted']['ids']==d['repeat']['ids'] and d['prefill_stop']['ids']==d['retry']['ids']
    out.append([(d[k]['ids'],d[k]['tokens']) for k in ['cold','repeat','retry']])
check('cancel and retry',out)
graphs=[]
for arm in ['base','glimmer']:
    data=records(P('parity')/arm/'glim-graph.csv')
    assert len(data)==84 and all(int(x['replays'])==4 and int(x['floats'])==4096*int(x['rows']) for x in data)
    print(arm,'graph cases',len(data),'replays',sum(int(x['replays']) for x in data),
          'FP32 elements checked',sum(int(x['replays'])*int(x['floats']) for x in data),
          'node counts',sorted(collections.Counter(x['nodes'] for x in data).items()))
    graphs.append([(x['prefix'],x['rows'],x['request'],x['sha256']) for x in data])
    def index(rows):
        out={}
        for x in rows:
            k=(int(x['prefix']),int(x['rows']))
            assert x['bad']=='0' and out.setdefault(k,x['sha256'])==x['sha256']
        return out
    digests=index(records(P('parity')/arm/'glim-ci.csv'))
    assert len(digests)==105 and digests==index(records(P('micro/1-base/timing.csv')))
    print(arm,'offline CUDA 13.0 results match CUDA 13.5 baseline on',len(digests),'cases')
assert graphs[0]==graphs[1]
print('graph digest',sha(graphs[0]))
for tool in ['memcheck','racecheck','synccheck']:
    content=(P('parity/glimmer')/(tool+'.log')).read_text().splitlines()
    assert re.search(r'(?:ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards)',content[-1]),content[-1]
    print(tool,content[-1])
for name in ['pdl.log','spills.log']:
    a,b=[(P('build')/tag/name).read_bytes() for tag in ['base','glimmer']]
    print(name,'identical',a==b,'base',hashlib.sha256(a).hexdigest(),'candidate',hashlib.sha256(b).hexdigest())

if P('offline').exists():
    import statistics as st
    for group in ['inline','prefetch']:
        series=collections.defaultdict(list)
        hashes=[]
        for i,key in enumerate('ABBABAAB',1):
            arm='base' if key=='A' else 'glimmer'
            d=P('offline')/group/(str(i)+'-'+arm)
            assert '600.00 W' in (d/'gpu.log').read_text()
            raw=collections.defaultdict(list)
            digests={}
            for r in records(d/'timing.csv'):
                k=(int(r['prefix']),int(r['rows']))
                assert r['bad']=='0' and int(r['stage_used'])==(arm=='glimmer' and group=='prefetch')
                assert digests.setdefault(k,r['sha256'])==r['sha256']
                raw[k].append(float(r['us']))
            assert len(digests)==24
            hashes.append(digests)
            for k,x in raw.items():
                assert len(x)==11
                series[k].append((key,st.median(x)))
        assert hashes.count(hashes[0])==8
        if group=='inline':reference=hashes[0]
        else:assert hashes[0]==reference
        print('CUDA 13.0 device object',group,'ABBABAAB, means of process medians in us')
        print('prefix,rows,A,B,B/A delta percent,A span percent,ordered medians')
        total_a=total_b=0.
        for (p,n),times in sorted(series.items()):
            a,b=[[x for tag,x in times if tag==arm] for arm in 'AB']
            av,bv=st.mean(a),st.mean(b)
            total_a+=av;total_b+=bv
            print('%d,%d,%.4f,%.4f,%+.4f,%.4f,'%(p,n,av,bv,100*(bv/av-1),100*(max(a)-min(a))/av)+','.join('%.4f'%v for q,v in times))
        print('sum across 24 cases %.3f -> %.3f (%+.4f%%)'%(total_a,total_b,100*(total_b/total_a-1)))

if P('profile').exists():
    for d in sorted(P('profile').glob('[1-2]-*')):
        b=json.load(open(d/'results.json'))
        arm=d.name.split('-',1)[1]
        rev=(P('build')/arm/'commit').read_text().strip()[:10]
        assert b['commit']==b['engine_info']['commit']==rev and b['power_limit']=='600 W'
        assert b['engine_info']['spec']=='16' and b['engine_info']['kv']=='int8'
        assert 'global layers in host NUMA VMM' in (d/'engine/engine.log').read_text()
        r=(d/'dispatch.txt').read_text().splitlines()
        assert r[0]=='# status 0 0' and not any('dropped' in s for s in r)
        prompt=[s.split() for s in r if 'attn_prompt_kernel' in s]
        scoped=[x for x in prompt if 'attn_prompt_kernelILi0ELi32ELi4ELi0ELb0E' in x[-1]]
        print(d,'short/all prompt attention',len(scoped),len(prompt),'grid sizes',sorted(collections.Counter(int(x[4]) for x in scoped).items()),'short in graphs',sum(int(x[3])>0 for x in scoped))
        assert bool(scoped)==(arm=='glimmer')
        print(' job/window or prompt counts',[(x['test'],x.get('windows',x.get('prompt_tokens'))) for x in b['results']])
