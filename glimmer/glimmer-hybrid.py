#!/usr/bin/env python3
"""Generate a repeatable native sequence from the upstream public Muse Glimmer bench IDs."""
import os,sys,json,signal,subprocess as sp,time,hashlib,shlex
from pathlib import Path as P
tag,out,prefix,tails,placement=sys.argv[1:6]
prefix=int(prefix);sizes=[int(q) for q in tails.split(',')]
assert prefix>0 and min(sizes)>0
src=P(os.environ.get('SRC','src')).resolve()
root=P(os.environ.get('LAB','.')).resolve()
pack=os.environ.get('MODEL') or (root/'pack-glimmer').read_text().strip()
exe=os.environ.get('ENGINE') or str(root/'bin'/tag/'basalt')
folder=root/'logs'/out; folder.mkdir(exist_ok=True,parents=True)
assert not (folder/'results.json').exists()
ctx=int(os.environ.get('CTX','524288'))
slots=int(os.environ.get('SLOTS','4'))
reserve=int(os.environ.get('RESERVE','6144'))
spec=int(os.environ.get('SPEC','16'))
max_gen=int(os.environ.get('LAST','32'))
format_name=os.environ.get('KV','int8')
cmd=[exe,'--serve','--model',pack,'--gpu','0','--kv',format_name,'--spec',str(spec),'--max-context',str(ctx),
     '--max-running',str(slots),'--ram-reserve-mib','4096','--vram-reserve-mib',str(reserve),'--prompt-cache','2',
     '--draft-log',str(folder/'draft.log')]
if placement!='default':cmd+=['--kv-resident',placement]
meta={'tag':tag,'prefix':prefix,'tails':sizes,'placement':placement,'ctx':ctx,'spec':spec,'kv':format_name,'last':max_gen,'slots':slots,'reserve':reserve}
(folder/'config.json').write_text(json.dumps(meta,indent=2)+'\n')
(folder/'command').write_text(shlex.join(cmd)+'\n')
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',XDG_CACHE_HOME=str(folder/'cache'))
if 'trace' in out or 'hybrid' in out:env.update(CUDA_INJECTION64_PATH=str(root/'verify/trace.so'),PROFILE_DIR=str(folder))
sha=lambda b:hashlib.sha256(b).hexdigest()
lines=(src/'data/bench/museglimmer/prefill.ids').read_text().strip().splitlines()
head,body,tail=[list(map(int,x.split(','))) for x in lines]
assert prefix>=len(head)+len(tail)
def stretch(n,offset=0):return [body[(i+offset)%len(body)] for i in range(n)]
ids=head+stretch(prefix-len(head)-len(tail))+tail
def alarm(sig,f):raise TimeoutError('engine timeout')
signal.signal(signal.SIGALRM,alarm)
if (root/'checkwindow').exists():sp.run([str(root/'checkwindow')],check=True,stdout=(folder/'gpu.log').open('w'))
assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
results=[]
with (folder/'engine.log').open('w') as err,(folder/'info.txt').open('w') as info:
 p=sp.Popen(cmd,env=env,stdin=sp.PIPE,stdout=sp.PIPE,text=True,bufsize=1,stderr=err)
 def read(line=None):
    tokens=[]
    first=None;start=time.monotonic_ns();signal.alarm(1200)
    if line:print(line,file=p.stdin,flush=True)
    for raw in p.stdout:
        a=raw.split()
        if not a:continue
        if a[0] in ['ERR','FATAL']:raise RuntimeError(raw)
        if a[0]=='INFO':info.write(raw);info.flush()
        if a[0]=='T':
            tokens.append(int(a[1]))
            if first is None:first=(time.monotonic_ns()-start)/1e6
        if a[0]==('DONE' if line else 'READY'):
            signal.alarm(0)
            return a,tokens,first,(time.monotonic_ns()-start)/1e6
    raise RuntimeError('engine ended early, see engine.log')
 try:
    a,_,_,setup=read()
    info.write(' '.join(a)+'\n');info.flush()
    revision=root/'logs'/tag/'commit'
    if revision.is_file():
        assert 'commit='+revision.read_text().strip()[:10] in (folder/'info.txt').read_text()
    print(tag,'ready in',round(setup,2),'ms',flush=True)
    for i,n in enumerate([prefix]+sizes):
        count=max_gen if i==len(sizes) else 1
        if i:
            ids.extend(previous)
            ids.extend(stretch(n-len(previous),i*977))
        line=f'GEN {count} temperature=0 top_p=1 top_k=0 min_p=0 seed=7 '+','.join(map(str,ids))
        a,tokens,first,elapsed=read(line)
        assert int(a[1])==len(tokens) and tokens and int(a[2])==len(ids) and a[5] in ('length','stop')
        entry=dict(index=i,requested=n,request_sha256=sha((line+'\n').encode()),n=len(ids),reused=int(a[8]),
                   read=int(a[14]),read_ms=float(a[17]),prompt_ms=float(a[3]),first_ms=round(first,3),
                   wall_ms=round(elapsed,3),wall_end_ns=time.time_ns(),tokens=tokens,reply=' '.join(a))
        results.append(entry)
        (folder/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        print(f"{tag} +{n} reused {entry['reused']} read {entry['read']} in {entry['read_ms']:.1f} ms, first {first:.2f} ms, {len(tokens)} tokens",flush=True)
        previous=tokens
    print('QUIT',file=p.stdin,flush=True)
    assert p.wait(timeout=120)==0
 finally:
    signal.alarm(0)
    if p.poll() is None:
        p.terminate()
        try:p.wait(timeout=12)
        except sp.TimeoutExpired:p.kill();p.wait()
