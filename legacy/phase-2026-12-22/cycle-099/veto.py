"""Allow either party to reject after a false report and disclosure of the other type."""
import json
from fractions import Fraction as F
from math import comb
import numpy as np
from scipy.optimize import linprog
from challenge import V,C,N,fee

def search(k):
    keys=[(i,j,h) for i in range(N) for j in range(i+1) for h in range(k+1)]
    idx={a:b for b,a in enumerate(keys)}
    size=len(keys)
    probs=[[F(comb(k,h))*F(j,7)**h*(1-F(j,7))**(k-h) for h in range(k+1)] for j in range(N)]
    def utility(agent,t,report,other):
        i,j=(report,other) if agent==0 else (other,report)
        if i<j:return [],0
        true=other if agent==0 else t
        sign=-1 if agent==0 else 1
        return [(idx[i,j,h],sign*prob) for h,prob in enumerate(probs[true])],(V[t] if agent==0 else -C[t]-fee)
    def numeric(u,x):
        return u[1]+sum(float(w)*x[z] for z,w in u[0])
    pairs=[(a,t,l) for a in (0,1) for t in range(N) for l in range(N) if l!=t]
    U={(a,t,l,o):utility(a,t,l,o) for a in (0,1) for t in range(N) for l in range(N) for o in range(N)}
    cuts=set();ar=[];br=[];exact_rows=[]
    def add(pos,neg):
        row=np.zeros(size+1);const=0;coefficients={}
        for sign,seq in ((1,pos),(-1,neg)):
            for u in seq:
                const+=sign*u[1]
                for z,w in u[0]:
                    row[z]-=sign*float(w)
                    coefficients[z]=coefficients.get(z,F(0))-sign*w
        row[-1]=1;ar.append(row);br.append(float(const));exact_rows.append((coefficients,const))
    for i in range(N):
        for j in range(i+1):add([U[1,j,j,i]],[])
    def cut(a,t,l,subset):
        key=(a,t,l,subset)
        if key in cuts:return False
        cuts.add(key)
        add([U[a,t,t,o] for o in range(N)],[U[a,t,l,o] for o in subset])
        return True
    for a,t,l in pairs:cut(a,t,l,tuple(range(N)))
    while True:
        res=linprog([0]*size+[-1],A_ub=ar,b_ub=br,
                    bounds=[(float(fee),float(V[i])) for i,j,h in keys]+[(None,None)],method='highs')
        assert res.success
        if res.x[-1]<0:
            # Any convex combination of relaxed inequalities bounds achievable margin.
            weights=[max(0,round(-w*10**8)) for w in res.ineqlin.marginals]
            total=sum(weights);combined=[F(0)]*size;upper=F(0)
            for weight,(coefs,rhs) in zip(weights,exact_rows):
                if weight:
                    u=F(weight,total);upper+=u*rhs
                    for z,a in coefs.items():combined[z]-=u*a
            upper+=sum(kappa*(V[i] if kappa>0 else fee) for kappa,(i,j,h) in zip(combined,keys))
            assert upper<0
            return dict(draws=k,certified_relaxed_margin_upper=str(upper),cuts=len(cuts))
        added=False
        for a,t,l in pairs:
            gain=[numeric(U[a,t,l,o],res.x) for o in range(N)]
            advantage=sum(numeric(U[a,t,t,o],res.x) for o in range(N))-sum(max(0,v) for v in gain)
            if advantage<res.x[-1]-1e-8:added|=cut(a,t,l,tuple(o for o,g in enumerate(gain) if g>0))
        if not added:break
    x=[F(round(z*10**8),10**8) for z in res.x[:-1]]
    assert all(fee<=z<=V[i] for z,(i,j,h) in zip(x,keys))
    def exact(a,t,l,o):
        u=U[a,t,l,o]
        return u[1]+sum(w*x[z] for z,w in u[0])
    margin=min(sum(exact(a,t,t,o)-max(0,exact(a,t,l,o)) for o in range(N))/N for a,t,l in pairs)
    assert margin>0 and min(exact(1,j,j,i) for i in range(N) for j in range(i+1))>0
    return dict(draws=k,verified_margin=str(margin),cuts=len(cuts),
                prices={','.join(map(str,p)):str(z) for p,z in zip(keys,x)})
if __name__=='__main__':print(json.dumps([search(k) for k in (2,3,4)],indent=2))
