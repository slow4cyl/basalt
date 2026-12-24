#!/usr/bin/env python3
"""Private verification run. Only public benchmark fixtures are used. Raw vocabulary vectors stay local."""
import os,sys,subprocess as sp,signal,time,json,struct,hashlib,shlex,math
from pathlib import Path as P
w=P.cwd()
tag,out=sys.argv[1:3]
path=w/'logs'/out; path.mkdir(parents=True,exist_ok=True)
model=P(os.environ['A'])
fx=w/'src/data/bench/mistral5'
tmp=P((w/'tempdir').read_text().strip())/('rows-'+tag)
assert not tmp.exists()
cmd=[str(w/'bin'/tag/'basalt'),'--serve','--model',str(model),'--gpu','0','--spec','4','--kv','fp8',
     '--max-context','32768','--max-running','1','--pool-workers','15','--expert-cache','5510','--diag-tier-frozen',
     '--expert-profile',str(w/'src/data/profiles/mistral5-72x512.prof'),'--ram-reserve-mib','4096','--vram-reserve-mib','512',
     '--reproducible','--draft-log',str(path/'draft.log'),'--ppl-out',str(tmp)]
(path/'command').write_text(shlex.join(cmd)+'\n')
env=os.environ.copy()
env['XDG_CACHE_HOME']=str(path/'cache')
if 'profile' in out:env.update(CUDA_INJECTION64_PATH=str(w/'verify/trace.so'), PROFILE_DIR=str(path))
def digest(data):return hashlib.sha256(data).hexdigest()
def alarm(sig,frame):raise TimeoutError('no response')
signal.signal(signal.SIGALRM,alarm)
res=[]
def append(**rec):
    res.append(rec)
    (path/'requests.json').write_text(json.dumps(res,indent=2)+'\n')
    print(rec,flush=True)
with open(path/'gpu.log','w') as g:sp.run(['./checkwindow'],stdout=g,check=True)
assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
with open(path/'engine.log','w') as err,open(path/'requests.txt','w') as requests,open(path/'score-hashes.csv','w') as hashes:
    p=sp.Popen(cmd,env=env,stdin=sp.PIPE,stdout=sp.PIPE,text=True,bufsize=1,stderr=err)
    info=[]
    def request(line):
        toks=[]; start=time.monotonic()
        signal.alarm(180)
        if line:
            print(line,file=requests,flush=True);print(line,file=p.stdin,flush=True)
        for raw in p.stdout:
            vals=raw.split()
            if not vals:continue
            if vals[0] in ['FATAL','ERR']:raise RuntimeError(raw)
            if vals[0]=='INFO':info.append(raw)
            if vals[0]=='T':toks.append(int(vals[1]))
            if vals[0]==('DONE' if line else 'READY'):
                signal.alarm(0)
                return raw.strip(),toks,round((time.monotonic()-start)*1000,3)
        raise RuntimeError("engine ended")
    try:
        ready,_,_=request('')
        ready=''.join(info)+ready
        (path/'ready.txt').write_text(ready+'\n')
        assert 'expert_slots=5510' in ready and 'commit='+P('logs',tag,'commit').read_text()[:10] in ready,ready[:350]
        for i,name in enumerate(('conv','struct','prose')):
            ids=(fx/(name+'.ids')).read_text().strip()
            reply,toks,ms=request(f"GEN 768 temperature=0.6 top_p=1 top_k=0 min_p=0.005 seed={87+i} {ids}")
            assert toks and len(toks)==int(reply.split()[1]) and reply.split()[5] in ('length','stop')
            append(case=name,gen=len(toks),sha256=digest(','.join(map(str,toks)).encode()),reply=reply,wall_ms=ms)
        content=list(map(int,(fx/'prefill.ids').read_text().splitlines()[1].split(',')))
        stride=12+262144*4
        print('width,offset,position,target,sha256',file=hashes)
        r=0
        for i,width in enumerate([1,2,3,4,5]):
            prefix=96;scored=96
            ids=content[400*i:400*i+prefix+scored];assert len(ids)==prefix+scored
            line=f"GEN 1 score={prefix-1} score_top=0 ppl_t={width} temperature=0 top_p=1 top_k=0 min_p=0 seed=12345 "+','.join(map(str,ids))
            reply,toks,ms=request(line)
            assert tmp.stat().st_size==(r+scored)*stride,(tmp.stat().st_size,r,reply)
            with open(tmp,'rb') as inp:
                inp.seek(r*stride);h=hashlib.sha256()
                for n in range(scored):
                    x=inp.read(stride)
                    pos,truth=struct.unpack('<qi',x[:12])
                    assert pos==prefix-1+n and truth==ids[pos+1]
                    print(width,r+n,pos,truth,digest(x[12:]),sep=',',file=hashes)
                    h.update(x[12:])
            r+=scored
            append(case='forced',width=width,scored=scored,sha256=h.hexdigest(),wall_ms=ms)
        print("QUIT",file=requests); print("QUIT",file=p.stdin,flush=True)
        assert p.wait(timeout=90)==0
        print('Full-row equality control: hashes written for',r,'rows',r*262144,'values',flush=True)
    finally:
        signal.alarm(0)
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=10)
            except sp.TimeoutExpired:p.kill();p.wait()
        if tmp.is_file(): tmp.unlink()
