"""Sharp validation margins for a consequential discrepancy on scientific histories."""
import json,sys
from fractions import Fraction as F
from math import comb
from itertools import accumulate
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-270'))
from revision_right import truth,Scientist,TABLES
from commit_science import commission,exact_physical_weights
from organism import assay

def binomial(n,p):
    return [comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)]

def bound(selection,target):
    # The extremum of a linear functional on [0,1] with one mass constraint.
    remaining=F(1,2);value=F(0)
    for k in sorted((k for k,q in enumerate(target) if q),key=lambda k:selection[k]/target[k]):
        mass=min(remaining,target[k])
        value+=mass*selection[k]/target[k];remaining-=mass
        if not remaining:break
    assert remaining==0
    return value

def compare(n,p,q):
    source=binomial(n,p);target=binomial(n,q);mid=binomial(n,(p+q)/2)
    episode=[(x+y)/2 for x,y in zip(source,target)]
    lo,hi=sorted((p,q))
    if hi==lo:continuous=source
    else:
        a=list(accumulate(binomial(n+1,lo)));b=list(accumulate(binomial(n+1,hi)))
        continuous=[(a[k]-b[k])/((n+1)*(hi-lo)) for k in range(n+1)]
    out={}
    for name,law in [('ancestral',source),('panel_mix',mid),('cohort_mix',episode),('continuous_cohort',continuous)]:
        assert sum(law)==1 and min(law)>=0
        result=bound(law,target)
        if n<=16:
            opt=linprog(np.array(law,float),A_ub=[-np.array(target,float)],b_ub=[-.5],bounds=(0,1))
            assert opt.success and abs(opt.fun-float(result))<1e-7
        out[name]=float(result)
    assert out['cohort_mix']>=.25
    return out

def profile(agent,source,target):
    tree=agent.design()
    agree=[]
    for world in range(256):
        _,mask=assay(tree,world)
        assert mask.bit_count()==2
        # Verify reported mask by independent stepping through the learned tree.
        _,i,_=tree(0,0,2)
        first=(world>>i)&1
        _,j,_=tree(1<<i,first<<i,1)
        assert mask==((1<<i)|(1<<j))
        agree.append(int(first==((world>>j)&1)))
    f=lambda a:F(sum(int(w)*v for w,v in zip(a,agree)),int(sum(a)))
    p,q=f(source),f(target)
    return dict(p=str(p),q=str(q),bounds={n:compare(n,p,q) for n in [1,4,16,64,128]})
def renewal(agent,source,target,full=False):
    # Same scientific forecast and physical opportunities for all controllers.
    # Require identical renewal in every possible world of either regime.
    tree=agent.design()
    assays=[assay(tree,w) for w in range(256)]
    cells={}
    for w,(pred,mask) in enumerate(assays):
        if full or source[w] or target[w]:cells.setdefault((pred,mask,w&mask),[]).append(w)
    counts=np.array([w.bit_count() for w in range(256)])
    totals=np.zeros((2,2))
    distinct=0
    for (pred,mask,reading),ws in cells.items():
        for invert in (0,255):
            reference=pred^invert
            errs=counts[np.arange(256)[:,None]^(np.asarray(ws)^invert)]
            feasible=np.all((errs<=2)==(errs[reference]<=2),axis=1)
            fewest=min(counts[feasible])
            options=np.flatnonzero(feasible & (counts==fewest))
            mixture=source[ws]+target[ws]
            pick=min(options,key=lambda a:(int(errs[a]@mixture),a!=reference,a))
            distinct+=int(pick!=reference)
            for w in ws:
                want=w^invert
                assert ((want^reference).bit_count()<=2)==((want^int(pick)).bit_count()<=2)
                for l,m in enumerate((source,target)):
                    totals[l]+=m[w]/(2*sum(m))*np.array([
                        (reference.bit_count()-int(pick).bit_count())/4,
                        (want^int(pick)).bit_count()-(want^reference).bit_count()])
    return dict(cells=len(cells)*2,changed=distinct,ancestral=totals[0].tolist(),deployment=totals[1].tolist())

def run():
    source=truth([170,204,136,240]);target=exact_physical_weights()
    assert np.array_equal(target,truth([240,160,192,128]))
    agent=Scientist();models={'reset':profile(agent,source,target)};costs=[]
    for phase,stage in enumerate(['parent','successor']):
        work=commission(agent,phase,17001+phase);agent,size=agent.build()
        costs.append(dict(reads=work['reads'],bytes=size));models[stage]=profile(agent,source,target)
    assert source.sum()==target.sum()
    return dict(models=models,costs=costs,union_renewal=renewal(agent,source,target),full_renewal=renewal(agent,source,target,True))
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run(),indent=2))
