"""Single- and paired-specimen preference assays under unresolved scientific beliefs."""
from pathlib import Path
import sys,json
import numpy as np
from fractions import Fraction as F
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-316'))
from preferences import B,H,P,log,law,physical
from validate import archive
from selection import exact_physical_weights
def bounds(v,records):
    cells,*_=archive(records)
    return [(v.mean()+sum(fun(v[c]) for c in cells))/(len(cells)+1) for fun in (min,max)]
def old_gap(g):
    data=json.loads((D.parent/'cycle-316/assay.json').read_text())[g]
    diff=np.zeros((2,256))
    for j,s in enumerate(data['parts']):
        k=s['probe'];a,c=s['lottery'];b=s['reference'];p=float(F(s['prob']))
        for i,truth in enumerate((H[:,j],P[:,j]) if g==0 else (P[:,j],H[:,j])):
            def hit(word):return ((word>>B[:,k])&1)==truth
            diff[i]+=(1 if s['lottery_preferred_by_rival'] else -1)*(p*hit(a)+(1-p)*hit(c)-hit(b))/7
    return diff
def integrate(g):
    # Randomly select one job and one coordinate to change. Both jobs receive a decision.
    gaps=np.zeros((2,256,256));opp=B[:,0,None]!=B[:,0]
    for j in range(7):
        rival=(P if g==0 else H)[:,j]
        for k,target in enumerate((H[:,j],P[:,j]) if g==0 else (P[:,j],H[:,j])):
            change=np.where(rival==target,1.,-1.)
            gaps[k]+=opp*(change[:,None]+change[None,:])/14
    assert np.max(abs(gaps[0]))==0 and np.allclose(gaps[1],opp)
    return gaps
def main():
    rows=[]
    for n in (36,72,84):
        records=log[:n];r=bounds(B[:,0],records)
        p=law(n)@B[:,0]/law(n).sum()
        event=lambda a:2*a*(1-a)
        lo=min(map(event,r));hi=event(np.clip(.5,*r))
        entry=dict(n=n,p_range=r,opposite_range=[lo,hi],p=p,opposite=event(p),old={})
        for g in (0,1):
            gap=old_gap(g)
            entry['old'][g]=dict(pure=bounds(gap[0],records),rival=bounds(gap[1],records),fit_pure=law(n)@gap[0]/law(n).sum())
        rows.append(entry)
    mu=np.array(exact_physical_weights(),float);mu/=mu.sum()
    checked=[]
    for g in (0,1):
        gaps=integrate(g)
        checked.append([float(mu@v@mu) for v in gaps])
    rng=np.random.default_rng(31701);sample=[]
    for _ in range(8):
        specimens=[physical(rng,2),physical(rng,2)]
        anchors=[s&1 for s in specimens];job=int(rng.integers(2));j=int(rng.integers(1,8))
        if len(set(anchors))==2:
            y=(specimens[job]>>j)&1
            sample.append(dict(anchors=anchors,job=job,coordinate=j,reads=3,private_decisions=[y,1-y],beneficiary_decisions=[y^anchors[job],1^(y^anchors[job])]))
        else: sample.append(dict(anchors=anchors,reads=2))
    out=dict(stages=rows,physical=checked,replay=sample)
    (D/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(rows[-1],checked,flush=True)
if __name__=='__main__':main()
