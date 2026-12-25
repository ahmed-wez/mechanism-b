"""Distinguish a missing scientific experiment from a missing objective."""
from pathlib import Path
import sys,json
from itertools import product
from functools import cache
import numpy as np
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-439'))
from allocation import laws,TABLES

def channel(tree):
    columns=[]
    def visit(node,mask):
        if node[0]=='act':
            columns.append(np.prod([laws[:,m].sum(axis=1) for m in mask],axis=0))
            return
        _,panel,site,*children=node
        for y,child in enumerate(children):
            m=mask.copy()
            m[panel]=m[panel] & (TABLES[:,site]==y)
            visit(child,m)
    visit(tree,[np.ones(256,dtype=bool)]*3)
    c=np.array(columns).T
    assert np.allclose(c.sum(axis=1),1)
    return c

def partitions(n,k):
    for p in product(range(k),repeat=n):
        if p[0]==0 and all(x<=1+max(p[:i]) for i,x in enumerate(p) if i):
            yield p

def witness(h,alternatives,k):
    # One reward matrix common to all rivals. Their best postprocessing is free.
    # Uniform prior and per-service payoffs in [0,1].
    best=None
    for p in partitions(h.shape[1],k):
        size=3*k+sum(c.shape[1] for c in alternatives)+1
        obj=np.zeros(size);obj[-1]=1.
        for o,a in enumerate(p):
            obj[3*a:3*a+3]-=h[:,o]/3
        rows=[];off=3*k
        for c in alternatives:
            for j in range(c.shape[1]):
                for a in range(k):
                    r=np.zeros(size);r[3*a:3*a+3]=c[:,j]/3
                    r[off+j]=-1;rows.append(r)
            r=np.zeros(size);r[off:off+c.shape[1]]=1;r[-1]=-1;rows.append(r)
            off+=c.shape[1]
        sol=linprog(obj,A_ub=rows,b_ub=np.zeros(len(rows)),bounds=(0,1),method='highs')
        assert sol.success
        if best is None or -sol.fun>best[0]+1e-10:
            best=(-sol.fun,sol.x[:3*k].reshape(k,3))
    return best

def value(c,reward):
    return float((reward@c).max(axis=0).sum()/3)

def distance(h,alts):
    # A mixture of experiments followed by a decoder, chosen before the regime.
    # Compare full observation laws by mean total variation over the three regimes.
    m=h.shape[1]; lengths=[a.shape[1]*m for a in alts]
    start=np.cumsum([0]+lengths)
    off=int(start[-1]);err=off+len(alts);n=err+3*m
    eq=[];rhs=[]
    for k,c in enumerate(alts):
        for j in range(c.shape[1]):
            r=np.zeros(n);r[start[k]+j*m:start[k]+(j+1)*m]=1;r[off+k]=-1
            eq.append(r);rhs.append(0)
    r=np.zeros(n);r[off:err]=1;eq.append(r);rhs.append(1)
    ub=[];limits=[]
    for i,j in product(range(3),range(m)):
        r=np.zeros(n)
        for k,c in enumerate(alts):r[start[k]+j:start[k+1]:m]=c[i]
        for sign in (-1,1):
            row=sign*r;row[err+i*m+j]=-1;ub.append(row);limits.append(sign*h[i,j])
    obj=np.zeros(n);obj[err:]=1/6
    sol=linprog(obj,A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=limits,bounds=(0,1),method='highs')
    assert sol.success
    return float(sol.fun)

def main():
    records=json.loads((ROOT.parent/'cycle-439/controllers.json').read_text())
    rows=[]
    for rec in records:
        if rec['training']!='child':continue
        h,p=(channel(rec['trees'][k]) for k in ('H','P'))
        d=distance(h,[p]);two,reward=witness(h,[p],2)
        full,menu=witness(h,[p],h.shape[1])
        assert abs(d-full)<1e-8 and abs(value(h,menu)-value(p,menu)-full)<1e-8
        rows.append(dict(menu=rec['menu'],site=rec['t'],restricted=d,binary=two,
                         full_menu=menu.tolist(),reverse=distance(p,[h])))
    (ROOT/'results.json').write_text(json.dumps(rows,indent=2))
    print('positive',sum(r['restricted']>1e-9 for r in rows),'binary misses',sum(r['restricted']-r['binary']>1e-9 for r in rows))
    print(sorted(rows,key=lambda r:r['restricted'],reverse=True)[:2])
if __name__=='__main__':main()
