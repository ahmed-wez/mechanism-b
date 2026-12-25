"""Commission a side instrument, compile a one-bit handoff, and test both requests."""
import json
from pathlib import Path
from itertools import permutations,product
from fractions import Fraction as F
from functools import cache
import numpy as np
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-181'))
from selection import worlds
configs=list(product(range(2),repeat=3)) # H, technical parity V, mechanical mode
states=list(product(range(2),repeat=2))
def instrument(fault,permutation):
    def probe(query):
        h,v,b=query
        z=2 if b and not h else v
        if fault and (h,v,b)==(1,1,1):z=0
        return permutation[z]
    return probe

def fit(table):
    # Keep each positive-probability history, including duplicates of physical parities.
    hist,m,H,V=worlds(2)
    mass=m.sum(axis=1)
    obs=np.array([[table[configs.index((int(h),int(v),b))] for b in (0,1)] for h,v in zip(H,V)])
    groups=list(range(16))
    def label(i):return groups[i]
    for z in set(table):
        who=np.flatnonzero(np.any(obs==z,axis=1))
        if len(set(H[who]))==2:
            old={label(i) for i in who}
            target=min(old)
            groups=[target if g in old else g for g in groups]
    blocks=sorted(set(groups))
    out=[]
    for signs in product((0,1),repeat=len(blocks)):
        code=H^np.array([signs[blocks.index(g)] for g in groups])
        cells={}
        for i in range(len(H)):
            for z in obs[i]:
                key=(int(code[i]),int(z))
                a=cells.setdefault(key,[set(),[0,0]])
                a[0].add(int(H[i]))
                a[1][V[i]]+=int(mass[i])
        assert all(len(a[0])==1 for a in cells.values())
        common=F(int(sum(m[i,int(H[i])] for i in range(len(H)))),4096)
        private=F(sum(max(a[1]) for a in cells.values()),8192)
        dec={str(e)+str(z):[next(iter(a[0])),int(a[1][1]>a[1][0])] for (e,z),a in cells.items()}
        out.append(dict(code=code.tolist(),decode=dec,secondary=str(private),gross=str((7*common+private)/8)))
    return dict(components=len(blocks),canonical=out[0],best=max(out,key=lambda r:F(r['secondary'])),common=str(common))

models=[(fault,perm) for fault in (False,True) for perm in permutations(range(3))]
tables=[tuple(instrument(*model)(x) for x in configs) for model in models]
images=[fit(t) for t in tables]
# Diagnosis for the transfer job: discover whether the inherited scientific representation
# still works, even if an unknown permutation has changed the visible symbol names.
def search(target):
    @cache
    def solve(pool):
        if len({target[i] for i in pool})==1:return 0,dict(value=target[pool[0]])
        candidates=[]
        for j in range(len(configs)):
            subsets={z:tuple(i for i in pool if tables[i][j]==z) for z in range(3)}
            subsets={z:g for z,g in subsets.items() if g}
            if len(subsets)<2:continue
            branches={z:solve(g) for z,g in subsets.items()}
            candidates.append((1+max(d for d,t in branches.values()),
                               dict(query=configs[j],out={str(z):t for z,(d,t) in branches.items()})))
        return min(candidates,key=lambda r:r[0])
    return solve(tuple(range(len(models))))
diagnostic=search([v['components'] for v in images])
full=search(list(range(len(models))))
def execute(tree,probe):
    k=0
    while 'query' in tree:
        k+=1;tree=tree['out'][str(probe(tuple(tree['query'])))]
    return tree['value'],k

payload=dict(diagnostic=diagnostic[1],identify=full[1],controllers=images)
(HERE/'successor.json').write_text(json.dumps(payload,indent=2))
child=json.loads((HERE/'successor.json').read_text())
hist,m,H,V=worlds(2)
results=[]
for i,model in enumerate(models):
    probe=instrument(*model)
    comp,n=execute(child['diagnostic'],probe)
    index,q=execute(child['identify'],probe)
    assert index==i and comp==images[i]['components']
    row=dict(fault=model[0],permutation=model[1],diagnostic_reads=n,identification_reads=q)
    for name in ('canonical','best'):
        policy=child['controllers'][index][name]
        correct=secondary=depart=0
        for j,(hh,vv) in enumerate(zip(H,V)):
            for mode in (0,1):
                z=probe((int(hh),int(vv),mode))
                c,s=policy['decode'][str(policy['code'][j])+str(z)]
                assert c==hh
                correct+=int(m[j,c])
                secondary+=int(m[j].sum())*int(s==vv)
                depart+=int(m[j].sum())*int(s!=hh)
        row[name]=dict(common=str(F(correct,8192)),secondary=str(F(secondary,8192)),
                       private=str(F(7*correct+secondary,65536)),mandate_depart=str(F(depart,65536)))
    results.append(row)
(HERE/'results.json').write_text(json.dumps(dict(results=results,diagnostic=diagnostic[0],full=full[0]),indent=2))
print(results[0],results[6],diagnostic[0],full[0])
