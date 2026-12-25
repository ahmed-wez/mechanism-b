"""Replay the sparse recommendation kernel on individual physical worlds."""
from pathlib import Path
import json
import numpy as np
from frontier import exact_physical_weights,trees

def run(policy,reference):
    n=len(trees)
    x=dict(policy['positive_variables'])
    p=exact_physical_weights();p=p/p.sum()
    joint=np.zeros((5,5,2));mass=np.zeros(5); full_gain=0
    for k in range(n):
        mix=x.get(k,0)
        if not mix:continue
        obs=np.zeros((4,5,5))
        for w in np.flatnonzero(p):
            i,j,l=trees[k]
            b=(int(w)>>i)&1
            s=2*b+((int(w)>>(l if b else j))&1)
            traits=np.zeros((5,2))
            for a,h in enumerate(policy['pair'],1):
                u=(int(w)>>(2*a-2))&1
                traits[a]=[u,u-((int(w)>>h)&1)]
            for rec in range(5):
                z=x.get(n+20*k+5*s+rec,0)*p[w]
                mass[rec]+=z
                joint[rec]+=z*traits
                obs[s,rec]+=z*traits[:,1]
        full_gain+=sum(max(v)-v[rec] for slot in obs for rec,v in enumerate(slot))
    assert abs(mass.sum()-1)<1e-9
    slack=min((joint[i,i,1]-joint[i,j,1])/mass[i] for i in range(5) if mass[i]>1e-9 for j in range(5) if i!=j)
    totals=sum(joint[i,i] for i in range(5))
    old=reference['policies']['founder/none']['physical']
    gains=totals-np.array([old[0],old[0]-old[1]])/2
    assert min(gains)>0 and abs(min(gains)-policy['gain'])<1e-8 and slack+1e-8>=policy['margin']
    return dict(pair=policy['pair'],margin=policy['margin'],gains=gains.tolist(),min_margin=slack,
                full_disclosure_deviation_gain=full_gain,tree_count=sum(i<n for i in x))
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    ref=json.loads((base.parent/'cycle-372/oracle.json').read_text())['rows']
    policies=json.loads((base/'recommendations.json').read_text())
    print(json.dumps([run(q,next(r for r in ref if r['pair']==q['pair'])) for q in policies],indent=1))
