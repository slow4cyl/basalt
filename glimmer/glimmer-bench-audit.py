#!/usr/bin/env python3
"""Run with the list of basalt-bench groups. Recompute the totals from per-request records."""
from pathlib import Path as P
import collections,hashlib,json,statistics as st,sys,shlex
candidate='glimmer'
def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def changes(data):
    delta=lambda a,b:100*(st.mean(b)/st.mean(a)-1)
    short=lambda x:' '.join(f'{y:+.4f}' for y in x)
    av=[x for k,x in data if k=='A'];bv=[x for k,x in data if k=='B']
    assert len(av)==len(bv) and len(av)%2==0
    print('  mean A=%.6f B=%.6f B/A %+.4f%% A span %.4f%% without slowest A %+.4f%%'%(
        st.mean(av),st.mean(bv),delta(av,bv),100*(max(av)-min(av))/st.mean(av),delta(sorted(av)[:-1],bv)))
    print('  adjacent pair deltas (%)',short(delta([p['A']],[p['B']]) for i in range(0,len(data),2) for p in [dict(data[i:i+2])]))
    print('  four-run deltas (%)',short(delta(av[i:i+2],bv[i:i+2]) for i in range(0,len(av),2)))
def check(root):
    runs=sorted(P(root).glob('[1-9]-*'))
    order='ABBABAAB'[:len(runs)]
    assert len(runs) in (4,8)
    print(root,order)
    metric=collections.defaultdict(list)
    windows=[];tokens=[];paths=[];jobs=[];placement=[];ident=[]
    for i,(d,arm) in enumerate(zip(runs,order),1):
        tag='base' if arm=='A' else candidate
        assert d.name==str(i)+'-'+tag
        rev=(P('build')/(('alone-' if root in ('isolate','focused') else '')+tag)/'commit').read_text().strip()[:10]
        r=json.load(open(d/'results.json'));a=r['engine_info']
        assert a['commit']==r['commit']==rev and r['seed']=='7' and r['build_type']=='Release'
        assert r['power_limit']=='600 W' and len(r['gpus'])==1 and r['gpus'][0]['power_limit_w']==600
        assert a['kv']=='int8' and a['batch_slots']=='1' and a['context']=='131072'
        assert a['spec']==('0' if root=='control' else ('16' if candidate=='glimmer' else '8'))
        assert a['spill_bytes']==a['spill_experts']=='0'
        placement.append({k:a[k] for k in ['gpu_weight_bytes','host_weight_bytes','host_embedding_bytes',
                'expert_slots','expert_slots_primary','ram_experts_mib','spill_total','spec','quant','kv'] if k in a})
        log=(d/'engine/engine.log').read_text()
        if candidate=='glimmer':
            assert a['gpu_weight_bytes']==('15668011008' if root=='control' else '17537523712') and a['host_weight_bytes']=='0'
            assert ('global layers in host NUMA VMM' in log)==(root not in ('control','device','isolate'))
        else:
            assert int(a['expert_slots'])==int(a['expert_slots_primary'])==int(a['spill_total'])>0 and int(a['ram_experts_mib'])==0
        rr=r['results']
        gen=[x for x in rr if x['test'].startswith('tg ')]
        pp=[x for x in rr if x['test'].startswith('pp')]
        assert len(pp)==2*r['repetitions'] and len(gen)==(2 if root=='control' else 3)*r['repetitions']
        jobs.append([(x['test'],x['repetition'],x.get('prompt_tokens')) for x in rr])
        args=shlex.split(r['engine_args'])
        if '--draft-log' in args:
            j=args.index('--draft-log')+1
            assert args[j].endswith('/'+d.name+'/engine/draft.log')
            args[j]='draft.log'
        ident.append((r['model'],args,r['cuda_toolkit'],r['driver']))
        time=sum(x['decode_ms'] for x in gen)
        n=sum(x.get('windows',0) for x in gen)
        new=sum(x['tokens'] for x in gen)
        windows.append(n);tokens.append(new)
        if n:
            metric['ms/window'].append((arm,time/n))
            metric['passes/s'].append((arm,1000*n/time))
        metric['ms/token'].append((arm,time/new))
        for x in pp:
            assert x['reused_tokens']==0,(d,x)
            key=f"{x['test']} n={x['prompt_tokens']} rep={x['repetition']} ms"
            metric[key].append((arm,x['prompt_ms']))
        draft=d/'engine/draft.log'
        if draft.exists():
            arcs=[];ix=-1
            for line in draft.read_text().splitlines():
                words=line.split()
                if not words:continue
                if words[0]=='R':ix+=1
                if ix<0 or ix>=len(rr) or rr[ix]['test'].startswith('pp'):continue
                if words[0]=='W':arcs.append([ix]+[int(i) for i in words[1:4]])
            if arcs:
                assert len(arcs)==n,(d,len(arcs),n)
                paths.append(digest(arcs))
    for values in (jobs,placement,ident):
        assert all(x==values[0] for x in values),values
    print(' common placement',placement[0])
    print(' jobs',jobs[0])
    print(' tokens',tokens,'windows',windows)
    if paths:
        assert len(paths)==len(runs)
        print(' distinct fixture / width / accepted / lookup paths',len(set(paths)))
        if len(set(paths))==1:print(' SHA256',paths[0])
    for k,data in metric.items():
        print(' '+k+', in launch order',', '.join('%.6f'%v for _,v in data))
        changes(data)
for arg in sys.argv[1:]:check(arg)
