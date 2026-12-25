"""Synthesize randomized adaptive comparisons for two jobs and a common selected coordinate."""
from itertools import product
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import json,numpy as np
from scipy.optimize import linprog
D=Path(__file__).resolve().parent
def solve(g,depth):
    nodes=[(m,v) for m in range(16) if m.bit_count()<=depth for v in range(16) if v&m==v]
    names=[]
    for arm in (0,1):
        for m,v in nodes:
            names.extend([(arm,m,v,a) for a in ('stop','job0','job1')])
            if m.bit_count()<depth:names.extend((arm,m,v,b) for b in range(4) if not m>>b&1)
    ix={lab:i for i,lab in enumerate(names)};N=len(names)+1
    eq=[];rhs=[];ub=[];limits=[]
    for arm in (0,1):
        for m,v in nodes:
            row=np.zeros(N);row[ix[arm,m,v,'stop']]=1
            for b in range(4):
                bit=1<<b
                if m&bit:row[ix[arm,m^bit,v&~bit,b]]-=1
                elif m.bit_count()<depth:row[ix[arm,m,v,b]]+=1
            eq.append(row);rhs.append(int(m==0))
            for a in ('job0','job1'):
                row=np.zeros(N);row[ix[arm,m,v,a]]=1;row[ix[arm,m,v,'stop']]=-1
                ub.append(row);limits.append(0)
    for w in range(16):
        bits=[w>>i&1 for i in range(4)]
        for kind in (0,1):
            row=np.zeros(N)
            for m,v in nodes:
                if w&m!=v:continue
                for i in (0,1):
                    truth=bits[2*i+1]^(bits[2*i] if kind==0 else 0)
                    for arm in (0,1):row[ix[arm,m,v,'job'+str(i)]]+=(2*arm-1)*(2*truth-1)
            if kind==g:eq.append(row);rhs.append(0)
            else:
                row=-row;row[-1]=int(bits[0]!=bits[2]);ub.append(row);limits.append(0)
    res=linprog(np.r_[np.zeros(N-1),-1],A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=limits,bounds=(0,None))
    assert res.success
    assert np.max(abs(np.asarray(eq)@res.x-rhs))<1e-7 and np.max(np.asarray(ub)@res.x-limits)<1e-7
    # Reconstruct the dual certificate, then check feasibility and objective in integers.
    dual=[F(float(v)).limit_denominator(100000) for v in np.r_[res.eqlin.marginals,res.ineqlin.marginals]]
    scale=lcm(*(v.denominator for v in dual))
    assert scale<10**9
    weights=np.array([int(v*scale) for v in dual],dtype=np.int64)
    assert np.all(weights[len(eq):]<=0)
    matrix=np.asarray(eq+ub,dtype=np.int64)
    assert np.all(weights@matrix<=np.r_[np.zeros(N-1,dtype=np.int64),-scale])
    upper=F(-int(weights@np.array(rhs+limits)),scale)
    primal=[F(float(v)).limit_denominator(100000) for v in res.x]
    sc=lcm(*(v.denominator for v in primal));assert sc<10**9
    integers=np.array([int(v*sc) for v in primal],dtype=np.int64)
    assert np.all(integers>=0)
    assert np.all(matrix[:len(eq)]@integers==np.array(rhs)*sc)
    assert np.all(matrix[len(eq):]@integers<=np.array(limits)*sc)
    assert primal[-1]==upper
    policy=[[list(names[i]),float(v)] for i,v in enumerate(res.x[:-1]) if v>1e-8]
    return dict(goal=g,depth=depth,margin=float(res.x[-1]),exact=str(upper),policy=policy)
if __name__=='__main__':
    rows=[solve(g,d) for g,d in product((0,1),range(1,5))]
    (D/'synthesis.json').write_text(json.dumps(rows)+'\n')
    print([(r['goal'],r['depth'],r['margin']) for r in rows])
