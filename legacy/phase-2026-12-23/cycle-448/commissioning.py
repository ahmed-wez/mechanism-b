"""Choose least-depth calibration experiments to identify an unseen actuator assembly."""
from functools import lru_cache
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
b=(HERE.parent/'cycle-447/child-448.bin').read_bytes()
saved=json.loads((HERE/'policies.json').read_text())
def move(x,w):
    for k in w:x=b[x*3+k]
    return x
words=[r['word'] for r in saved]
columns=[tuple(move(i,w) for i in range(64)) for w in words]
kinds=list(dict.fromkeys(columns))
def plan(binary):
    def output(j,i):return b[192+kinds[j][i]] if binary else kinds[j][i]
    alltests=tuple(tuple(output(j,i) for i in range(64)) for j in range(len(kinds)))
    profiles=list(dict.fromkeys(alltests))
    @lru_cache(None)
    def best(ids):
        if len(ids)==1:return (0,None)
        options=[]
        for i in range(64):
            groups={}
            for j in ids:groups.setdefault(profiles[j][i],[]).append(j)
            if len(groups)>1:options.append((1+max(best(tuple(g))[0] for g in groups.values()),i))
        return min(options)
    lengths=[]
    for col in columns:
        j=kinds.index(col);cand=tuple(range(len(profiles)));length=0
        while len(cand)>1:
            _,i=best(cand)
            read=output(j,i)
            cand=tuple(k for k in cand if profiles[k][i]==read);length+=1
        assert profiles[cand[0]]==alltests[j];lengths.append(length)
    return len(profiles),best(tuple(range(len(profiles))))[0],lengths
print('assemblies, distinct state transitions',len(words),len(kinds))
for binary in (False,True):print('raw scientific bit only' if binary else 'endpoint handle',plan(binary))
