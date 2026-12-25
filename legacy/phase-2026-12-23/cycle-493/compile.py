"""Compile a disclosure kernel from a finite binary-outcome calibration record."""
from fractions import Fraction as F

def compile_menu(rows,a,b):
    # rows are joint masses (negative,positive) of raw observations.
    n=sum(sum(r) for r in rows)
    w=[sum(r)/n for r in rows]
    p=[r[1]/sum(r) for r in rows]
    positive=[i for i in range(len(w)) if p[i]>a]
    low=[i for i in positive if p[i]<b]
    surplus=sum(w[i]*(p[i]-b) for i in positive)
    pool=[F(0) for _ in w]
    if surplus>=0:
        deficit=sum(w[i]*(b-p[i]) for i in low)
        for i in low:pool[i]=w[i]
        for i in sorted((i for i in positive if p[i]>b),key=p.__getitem__):
            take=min(w[i],deficit/(p[i]-b))
            pool[i]=take
            deficit-=take*(p[i]-b)
            if not deficit:break
        assert not deficit
    else:
        # All high readings and the best founder-positive readings below b
        # until compatible calibration surplus runs out.
        budget=sum(w[i]*(p[i]-b) for i in positive if p[i]>=b)
        for i in positive:
            if p[i]>=b:pool[i]=w[i]
        for i in sorted(low,key=p.__getitem__,reverse=True):
            take=min(w[i],budget/(b-p[i]))
            pool[i]=take
            budget-=take*(b-p[i])
            if not budget:break
    kernel=[pool[i]/w[i] for i in range(len(w))]
    atoms=[(w[i]-v,p[i]) for i,v in enumerate(pool) if v<w[i]]
    if sum(pool):
        pooled=sum(v*q for v,q in zip(pool,p))/sum(pool)
        assert pooled==b
        atoms.append((sum(pool),pooled))
    def summary(measure):
        tp=sum(v*q for v,q in measure if q>=b)
        fp=sum(v*(1-q) for v,q in measure if q>=b)
        return dict(tp=tp,fp=fp,private=tp-a/(1-a)*fp,
                    brier=sum(v*q*(1-q) for v,q in measure))
    raw=list(zip(w,p))
    firstbest=sum(w[i]*(p[i]-a)/(1-a) for i in positive)
    return kernel,atoms,dict(raw=summary(raw),compiled=summary(atoms),firstbest=firstbest,
                             feasible=bool(surplus>=0),pooled_mass=sum(pool))
