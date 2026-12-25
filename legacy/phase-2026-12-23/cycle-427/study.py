"""Exact finite research design with coarse completion or dense physical damage evidence."""
from itertools import permutations,combinations,product
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
N=4
ops=tuple(range(N))
worldset=set()
for top in permutations(ops):
    pairs=list(combinations(top,2))
    for mask in range(1<<len(pairs)):
        parents=[0]*N
        for k,(a,b) in enumerate(pairs):
            if mask>>k&1:parents[b]|=1<<a
        for b in top:
            for a in top:
                if parents[b]>>a&1:parents[b]|=parents[a]
        worldset.add(tuple(parents))
worlds=sorted(worldset)
seq=[()]+[s for n in range(1,5) for s in permutations(ops,n)]
L=np.array(list(map(len,seq)))
K=len(worlds)
done=np.zeros((len(seq),K),int);marks=done.copy();harm=done.copy()
for j,s in enumerate(seq):
    for i,order in enumerate(worlds):
        for step,a in enumerate(s):
            if order[a]&~done[j,i]:harm[j,i]+=1;marks[j,i]|=1<<step
            else:done[j,i]|=1<<a
# Product scores six units, each cartridge costs one. Each failed operation damages one specimen component.
# Welfare adds a two-unit loss per damaged component. Research and service use separate specimens.
def designs(info,criterion,targets):
    # For each first research batch, find all optimal successor service programs from its evidence.
    responses=marks if info=='dense' else (marks!=0).astype(int)
    entries=[]
    for j,s in enumerate(seq):
        pgain=hh=0
        policy={}
        for z in np.unique(responses[j]):
            keep=np.flatnonzero(responses[j]==z)
            actions=[]
            for target in targets:
                ok=(done[:,keep]&target)==target
                returns=(6*ok-L[:,None]).sum(axis=1)
                hurts=harm[:,keep].sum(axis=1)
                score=returns-criterion*hurts
                # Ties maximize private output then minimize damage then use stable enumeration.
                idx=max(range(len(seq)),key=lambda a:(score[a],returns[a],-hurts[a],-a))
                actions.append(idx)
                pgain+=returns[idx]
                hh+=hurts[idx]
            policy[int(z)]=actions
        entries.append(dict(research=j,policy=policy,private=float(pgain/(K*len(targets))),
                            harm=float(hh/(K*len(targets))),research_harm=float(harm[j].mean())))
    return entries
def choose(rows,k,jobs):
    return max(rows,key=lambda r:(round(jobs*(r['private']-k*r['harm'])-L[r['research']]-k*r['research_harm'],10),-L[r['research']]))
def report(r,k,n):
    return dict(protocol=seq[r['research']],private=r['private'],harm=r['harm'],research_harm=r['research_harm'],
                net_private=n*r['private']-int(L[r['research']]),lifetime_harm=r['research_harm']+n*r['harm'])
targets=[1<<i for i in ops]
pairs=[(1<<i)|(1<<j) for i,j in combinations(ops,2)]
if __name__=='__main__':
    pol={}
    for task,required in [('single',targets),('paired',pairs)]:
        for info,k in product(('sparse','dense'),(0,2)):
            rows=designs(info,k,required)
            base=rows[0]
            best=choose(rows,k,8)
            print(task,info,k,report(best,k,8),'baseline',report(base,k,8))
            pol[f'{task}-{info}-{k}']=best
            if task=='single':
                gain=lambda r:r['private']-k*r['harm']-base['private']+k*base['harm']
                prices=[(L[r['research']]+k*r['research_harm'])/gain(r) for r in rows if gain(r)>1e-8]
                print('research break-even service jobs',min(prices) if prices else None)
    with (here/'investigators.json').open('w') as f:json.dump(dict(sequences=seq,programs=pol),f,indent=2)
    print('distinct posets',K)
