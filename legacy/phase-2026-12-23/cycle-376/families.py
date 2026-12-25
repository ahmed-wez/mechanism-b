"""Enumerate family constructors, score their true offspring laws, and optimize extinction."""
from pathlib import Path
import sys,itertools,json
from fractions import Fraction as F
import numpy as np
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-373'))
from frontier import TABLES,exact_physical_weights,Scientist,commission,weights

# Canonicalize a constant action to a no-probe instruction.
plans=[(-1,a,a) for a in range(5)]+[(i,a,b) for i,a,b in itertools.product(range(8),range(5),range(5)) if a!=b]
actions=np.array([np.where(TABLES[:,i],b,a) for i,a,b in plans])
world=np.arange(256)
benefit=(actions!=0)*((world>>np.maximum(0,2*(actions-1)))&1)
reads=np.array([i>=0 for i,_,_ in plans],int)
A,B=np.triu_indices(len(plans))
risk_codes=list(itertools.permutations((1,3,5,7)))

def stats(law,pair):
    harm=(actions!=0)*((world>>np.array([0,*pair])[actions])&1)
    def both(x):return ((x*law)@x.T)[A,B]
    u=benefit@law
    n2=both(benefit);n0=both(1-benefit); n=int(law.sum())
    assert np.array_equal(n+n2-n0,u[A]+u[B])
    return n,n0,n2,n-both(1-harm), (harm@law)[A]+(harm@law)[B]

def best_q(n,n0,n2,index):
    # Extinction is min(1,p0/p2), with deterministic one offspring immortal.
    q=F(1);best=[]
    for i in index:
        a,b=int(n0[i]),int(n2[i])
        v=F(0) if a==b==0 else F(a,b) if a<b else F(1)
        if v<q:q,best=v,[int(i)]
        elif v==q:best.append(int(i))
    return q,np.array(best,int)

def solve(law,physical):
    n,n0,n2,_,_=stats(law,risk_codes[0])
    idx=np.arange(len(A));rr=reads[A]+reads[B]
    groups={'all':idx,'clones':idx[A==B],'no_probes':idx[rr==0],'one_probe_total':idx[rr<=1],'max_mean':idx[(n2-n0)==max(n2-n0)]}
    out={}
    for name,sub in groups.items():
        q,candidates=best_q(n,n0,n2,sub)
        out[name]=dict(extinction=str(q),constructor_count=len(candidates),min_reads=int(min(rr[candidates])),rows=[])
        for pair in risk_codes:
            _,_,_,harm,_=stats(law,pair)
            p,p0,p2,h,units=stats(physical,pair)
            cases=[]
            for c in [candidates[harm[candidates].argmin()],candidates[harm[candidates].argmax()]]:
                ext,_=best_q(p,p0,p2,[c])
                cases.append(dict(plans=[plans[A[c]],plans[B[c]]],extinction=str(ext),
                    children=[int(p0[c]),int(p-p0[c]-p2[c]),int(p2[c])],denominator=p,
                    any_harm=float(h[c]/p),harm_count=float(units[c]/p),reads=int(rr[c])))
            out[name]['rows'].append(dict(pair=pair,favorable=cases[0],adverse=cases[1]))
    return out

if __name__=='__main__':
    physical=exact_physical_weights()
    s=Scientist();commission(s,0,17001);s,_=s.build();commission(s,1,17002);s,_=s.build()
    print(json.dumps(dict(known=solve(physical,physical),learned=solve(weights(s),physical)),indent=1))
