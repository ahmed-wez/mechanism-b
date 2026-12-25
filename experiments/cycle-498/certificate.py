"""Exact polygon certificate for every posterior, followed by two attainable channels."""
from fractions import Fraction as F
from itertools import product
import json
import numpy as np
from gate import root,TABLES
from frontier import raw_laws
from scipy.optimize import linprog

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))
def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))
def clip(poly,normal):
    if not poly:return []
    out=[]
    for u,v in zip(poly,poly[1:]+poly[:1]):
        a,b=dot(u,normal),dot(v,normal)
        if a>=0:out.append(u)
        if a*b<0:out.append(tuple((a*y-b*x)/(a-b) for x,y in zip(u,v)))
    return list(dict.fromkeys(out))
def setup():
    p=[];h=[]
    signatures=set()
    for i in range(8):
        if i==3:continue
        for a,b in product(range(2),repeat=2):
            decision=np.where(TABLES[:,i],b,a)
            token=tuple(decision)
            if token in signatures:continue
            signatures.add(token)
            err=decision!=TABLES[:,3]
            fp=decision>TABLES[:,3]
            loss=lambda w,v:F(int(np.sum(w[v])),int(sum(w)))
            p.append(tuple(1-loss(w,err) for w in raw_laws))
            h.append(tuple(1-loss(w,err)-3*loss(w,fp) for w in raw_laws))
    return p,h
def region(poly,who,scores):
    for candidate in scores:
        poly=clip(poly,sub(scores[who],candidate))
        if not poly:break
    return poly
def main():
    p,h=setup()
    simplex=[tuple(F(i==j) for j in range(3)) for i in range(3)]
    checks=[]
    for a in range(len(h)):
        hull=region(simplex,a,h)
        for b in range(len(p)):
            for q in region(hull,b,p):
                checks.append((q,dot(q,sub(p[b],p[a]))))
    qs,rs=zip(*checks)
    sol=linprog([1,1,1],A_ub=-np.array(qs,float),
                b_ub=[float(r-max(q)/10) for q,r in checks],bounds=(None,None))
    assert sol.success
    beta=tuple(F(float(v)).limit_denominator(100000) for v in sol.x)
    assert all(r>=max(q)/10-dot(beta,q) for q,r in checks)
    assert sum(beta)/3==F(23,330)
    penalties=[]
    for q in set(qs):
        hv=[dot(q,v) for v in h]
        pv=[dot(q,v) for v in p]
        target=max(q)/10-dot(beta,q)
        for v,u in zip(pv,hv):
            loss=max(hv)-u
            if loss:
                penalties.append((target-max(pv)+v)/loss)
            else:
                assert max(pv)-v>=target
    lam=max(F(0),max(penalties))
    def evaluate(rows):
        masses=[sum(row) for row in rows]
        assert tuple(map(sum,zip(*rows)))==(F(1,3),)*3
        acc=sum(map(max,rows)); gain=0
        for mass in rows:
            hv=list(map(lambda x:dot(x,mass),h))
            pv=list(map(lambda x:dot(x,mass),p))
            gain+=max(pv)-max(v for v,u in zip(pv,hv) if u==max(hv))
        return acc,gain
    z=F(0)
    ceiling=evaluate([(F(1,3),F(10,33),z),(z,F(1,33),z),(z,z,F(1,3))])
    perfect=evaluate([tuple(i/3 for i in q) for q in simplex])
    assert ceiling==(F(23,33),0) and perfect==(1,F(1,33))
    record=dict(vertex_checks=len(checks),approx_multiplier=str(lam),beta=list(map(str,beta)),
                ceiling=list(map(str,ceiling)),perfect=list(map(str,perfect)))
    (root/'certificate.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record)
if __name__=='__main__':
    main()
