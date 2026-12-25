"""Exact kernel and excitation audit, independent of the clone learner's numerical rank."""
import sympy as sp
from pathlib import Path
import json,numpy as np
D=6;I=sp.eye(D);q=sp.Matrix([(-1)**i for i in range(D)])
edges=[I[:,i]+I[:,i+1] for i in range(D-1)]
basis=[]
for i in range(D):
    for j in range(i,D):
        B=sp.zeros(D);B[i,j]=B[j,i]=1;basis.append(B)
rows=[]
for v in edges:
    rows.append(sp.Matrix.hstack(*[(I-v*v.T/2)*B*v for B in basis]))
A=sp.Matrix.vstack(*rows);assert A.rank()==19
for n,c in enumerate((0,4)):
    M=I+c*q*q.T/6;v=I[:,0]
    slope=(M*v)[-1]/(v.dot(M*v))
    row=sp.Matrix([[(B*v)[-1]-slope*v.dot(B*v) for B in basis]])
    assert A.col_join(row).rank()==20
    print(c,'exact bridge slope',slope)
    p=json.loads((Path(__file__).parent/f'child-{n}.json').read_text())
    K=np.array(p['M']);rng=np.random.default_rng(455)
    truth=np.asarray(M).astype(float);x=np.array(p['x']);z=x.copy()
    worst=0
    for _ in range(1000):
        v=rng.normal(size=D);y=rng.normal()
        x+=(y-v@x)*(truth@v)/(v@truth@v)
        z+=(y-v@z)*(K@v)/(v@K@v)
        worst=max(worst,float(np.max(abs(x-z))))
    assert worst<1e-10;print('1000 novel updates, maximum state discrepancy',worst)
