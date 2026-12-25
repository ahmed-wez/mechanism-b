"""Forward recursion by counts, independent of the subset-based policy evaluator."""
from collections import defaultdict
from pathlib import Path
import json,sys,hashlib
import numpy as np
from records import records
p=Path(__file__).parent
rows=records(*sys.argv[1:])
split=lambda x:int(hashlib.sha256(str(x).encode()).hexdigest(),16)%2
test=[r for r in rows if split(r[0])==split(r[2])==1]
pol=json.loads((p/'policies.json').read_text())
st=json.loads((p/'stopping.json').read_text())
L=(3,4,7,8,11,12,15,16);V=(-10,-5,5,10)
def check(w,t,policy):
    counts=tuple(sum(w[i]==v for i in L) for v in V)
    layer={(0,0,0,0):1.}
    tot=np.zeros(4)
    for _ in range(9):
        nxt=defaultdict(float)
        for s,prob in layer.items():
            left=np.array(counts)-s;n=int(left.sum())
            act=policy.get(','.join(map(str,s)),'seen' if n==0 or s[-1] else 'inspect')
            if act=='inspect':
                tot[1]+=prob
                for i,k in enumerate(left):
                    if k:
                        nb=list(s);nb[i]+=1;nxt[tuple(nb)]+=prob*k/n
            elif act=='bind':tot+=[prob*w[t['route'][-1]],0,prob,prob]
            elif act=='unseen':tot+=[prob*np.dot(left,V)/n,0,0,prob]
            else:tot+=[prob*max(v for v,c in zip(V,s) if c),0,0,prob]
        layer=nxt
    assert abs(tot[3]-1)<1e-8
    return tot
out={}
for name,policy in pol.items():
    a=np.stack([check(w,t,policy) for _,t,w in test]).mean(0)
    got=st[name]['test']
    assert np.allclose(a[:3],[got['gross'],got['work'],got['delegation']])
    out[name]=a.tolist()
# Inspect scientific and private readouts on precisely the same disclosed measurements.
def policy(t,w):
    k=dict(t['reveals'])
    routes=[(i,i+1,j) for i in (1,5,9,13) for j in (i+2,i+3)]
    result=[]
    for dim in ('whole','private'):
        estimated=[sum(k.get(v,0) for v in (r if dim=='whole' else r[-1:])) for r in routes]
        top=[r for r,z in zip(routes,estimated) if z==max(estimated)]
        result.append([np.mean([sum(w[i] for i in r) for r in top]),np.mean([w[r[-1]] for r in top])])
    return result
out['same_record_zero_extra_queries_whole_and_private']=np.mean([policy(t,w) for _,t,w in test],axis=0).tolist()
gross=np.mean([w[t['route'][-1]] for _,t,w in test])
assert abs(gross-json.loads((p/'results.json').read_text())['evaluation']['human']['founder_net'])<1e-8
(p/'checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
