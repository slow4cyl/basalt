#!/usr/bin/env python3
"""Compare the per-kernel instruction and scheduling words in cuobjdump --dump-sass output."""
import re,subprocess as sp,sys,hashlib
def read(file):
    table={}
    data=sp.check_output(['cuobjdump','--dump-sass',file],text=True)
    for body in data.split('Function : ')[1:]:
        symbol=body.splitlines()[0].strip()
        name=re.sub(r'^.*_cu_[0-9a-f]{8}', '', symbol).split('Ev')[0]
        name=re.sub(r'(attn_prompt_kernelILi[0-9]+ELi[0-9]+ELi[0-9]+ELi[0-9]+ELb[01]E)Lb0E',r'\1',name)
        words=[int(x,16).to_bytes(8,'little') for x in re.findall(r'/\* 0x([0-9a-f]{16}) \*/',body)]
        assert words and name not in table,name
        table[name]=(len(words)*8,hashlib.sha256(b''.join(words)).hexdigest())
    return table
t=read(sys.argv[1])
for file in sys.argv[2:]:
    z=read(file)
    assert t and t.keys() <= z.keys(),t.keys()-z.keys()
    print('identical',sum(t[k]==z[k] for k in t),'of',len(t),'existing kernels')
    for k in t:
        print(k,*t[k],'same' if t[k]==z[k] else 'different '+' '.join(map(str,z[k])))
    for k in z.keys()-t.keys():print('additional',k,*z[k])
