"""Read literal integer sequences only. The pinned serialization is never loaded as code."""
import json,pickletools,sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
def records(archive,compact):
    raw=Path(archive).read_bytes()
    ops=[(op.name,arg,pos) for op,arg,pos in pickletools.genops(raw) if op.name!='FRAME']
    worlds=[]
    for i,(op,arg,pos) in enumerate(ops):
        if op!='MARK' or not 336020<=pos<=547625:continue
        candidate=ops[i+1:i+18]
        if len(candidate)==17 and all(x[0].startswith('BININT') for x in candidate):
            w=tuple(x[1] for x in candidate)
            assert w[0]==0 and set(w[1:])<={-10,-5,5,10}
            worlds.append(w)
    data=json.loads(Path(compact).read_bytes())
    ids=[];memo={}
    for i,(op,arg,pos) in enumerate(ops):
        if 507<=pos and len(ids)<3405:
            if op=='SHORT_BINUNICODE' and arg.startswith('w'):
                memo[len(memo)+59]=arg;ids.append(arg)
            if op in ('BINGET','LONG_BINGET') and arg in memo:ids.append(memo[arg])
    assert len(worlds)==len(ids)==3405
    groups=defaultdict(list)
    for id,w in zip(ids,worlds):groups[id].append(w)
    results=[]
    for id,trials in data.items():
        for t,w in zip(trials,groups[id][-len(trials):],strict=True):
            assert all(w[n]==v for n,v in t['reveals'])
            assert sum(w[n] for n in t['route'])==t['score']
            results.append((id,t,w))
    assert len(results)==2375
    return results
if __name__=='__main__':print(len(records(*sys.argv[1:])))
