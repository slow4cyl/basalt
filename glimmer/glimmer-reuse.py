#!/usr/bin/env python3
"""Run two independent, non-timing engine checks using public Muse Glimmer fixtures."""
import hashlib,json,os,shlex,signal,subprocess as sp,sys,time
from pathlib import Path as P
root=P(os.environ.get('LAB','.')).resolve()
src=P(os.environ.get('SRC',root/'src')).resolve()
sys.path.insert(0,str(src/'tools'))
from batch_identity import run_slots
pack=os.environ.get('MODEL') or (root/'pack-glimmer').read_text().strip()
tag,kind=sys.argv[1:3];assert kind in ('multi','abort')
dest=root/'logs'/('glimmer-'+kind)/(('1-' if tag=='base' else '2-')+tag)
dest.mkdir(exist_ok=True,parents=True)
assert not (dest/'results.json').exists()
if (root/'checkwindow').exists():
    sp.run([root/'checkwindow'],check=True,stdout=(dest/'gpu.log').open('w'))
assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
exe=os.environ.get('ENGINE') or str(root/'bin'/tag/'basalt')
args=['--serve','--model',pack,'--gpu','0','--max-context','65536','--kv','int8','--kv-resident','host',
      '--vram-reserve-mib','512','--ram-reserve-mib','4096','--spec','0',
      '--max-running','2' if kind=='multi' else '1','--prompt-cache','0' if kind=='multi' else '2']
cmd=[exe,*args]
(dest/'command').write_text(shlex.join(cmd)+'\n')
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',XDG_CACHE_HOME=str(dest/'cache'))
if (root/'verify/trace.so').exists():env.update(CUDA_INJECTION64_PATH=str(root/'verify/trace.so'),PROFILE_DIR=str(dest))
lines=(src/'data/bench/museglimmer/prefill.ids').read_text().strip().splitlines()
head,body,tail=[list(map(int,x.split(','))) for x in lines]
def stretch(n,offset=0):return [body[(i+offset)%len(body)] for i in range(n)]
def ids(n,offset=0):return head+stretch(n-len(head)-len(tail),offset)+tail
def text(v):return ','.join(map(str,v))
def sha(v):return hashlib.sha256(text(v).encode()).hexdigest()
def timeout(signal,frame):raise TimeoutError('waiting for native protocol')
signal.signal(signal.SIGALRM,timeout)
class Driver:
    def __init__(self):
        self.err=(dest/'engine.log').open('w')
        self.info=(dest/'info.txt').open('w')
        self.pipe=sp.Popen(cmd,env=env,stdin=sp.PIPE,stdout=sp.PIPE,stderr=self.err,text=True,bufsize=1)
    def read(self):
        s=self.pipe.stdout.readline()
        if not s or s.startswith(('ERR','FATAL')):raise RuntimeError(s)
        self.info.write(s);self.info.flush()
        return s.rstrip()
    def send(self,s):print(s,file=self.pipe.stdin,flush=True)
    def solo(self,v,limit,cancel=None):
        self.send(f'GEN {limit} temperature=0 '+text(v))
        if cancel=='read':
            time.sleep(.07)
            self.send('STOP')
        toks=[]
        while True:
            s=self.read();f=s.split()
            if not f:continue
            if f[0]=='T':
                toks.append(int(f[1]))
                if cancel=='token' and len(toks)==1:self.send('STOP')
            if f[0]=='DONE':break
        assert int(f[1])==len(toks) and int(f[2])==len(v)
        if cancel:assert f[5]=='cancel',s
        else:assert toks and f[5] in ('length','stop'),s
        return dict(ids=sha(v),n=len(v),tokens=toks,reply=s)
    def close(self):
        if self.pipe.poll() is None:
            try:self.send('QUIT');self.pipe.wait(timeout=60)
            except (OSError,sp.TimeoutExpired):
                self.pipe.terminate();self.pipe.wait(timeout=30)
        self.err.close();self.info.close()
def multi(e):
    prompts=[ids(8192+59,19),ids(10240+87,731)]
    ref=[e.solo(q,64) for q in prompts]
    results=[]
    for order in [[0,1],[1,0]]:
        jobs=[(i,'temperature=0 '+text(prompts[j])) for i,j in enumerate(order)]
        toks,_=run_slots(e,jobs,64)
        for i,j in enumerate(order):assert toks[i]==ref[j]['tokens'],(i,j,order)
        results.append(dict(order=order,tokens=toks))
    return dict(reference=ref,rotations=results)
def abort(e):
    prefix=ids(16384+47)
    cold=e.solo(prefix,1)
    plus=prefix+cold['tokens']+stretch(58,1337)
    partial=e.solo(plus,256,'token')
    assert 0<len(partial['tokens'])<256
    repeat=e.solo(plus,64)
    assert repeat['tokens'][:len(partial['tokens'])]==partial['tokens']
    other=ids(32768+65,863)
    cut=e.solo(other,64,'read')
    assert int(cut['reply'].split()[14])<len(other)
    retry=e.solo(other,64)
    return dict(cold=cold,interrupted=partial,repeat=repeat,prefill_stop=cut,retry=retry)
def signature(data):
    if kind=='abort':return [data[i]['tokens'] for i in ('cold','repeat','retry')]
    return [x['tokens'] for x in data['reference']]
e=Driver();signal.alarm(480)
try:
    while not e.read().startswith('READY'):pass
    rev=root/'logs'/tag/'commit'
    if rev.exists():assert 'commit='+rev.read_text().strip()[:10] in (dest/'info.txt').read_text()
    result=multi(e) if kind=='multi' else abort(e)
finally:
    signal.alarm(0);e.close()
assert e.pipe.returncode==0
if tag!='base':
    ref=json.load(open(dest.parent/'1-base/results.json'))
    assert signature(ref)==signature(result)
(dest/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(kind,tag,'passed',sum(map(len,signature(result))),'reference ids')
