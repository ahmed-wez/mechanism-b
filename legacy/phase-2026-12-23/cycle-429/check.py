"""Independent linear policy evaluation and goal-independent second-order model baseline."""
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
children=json.loads((here/'children.json').read_text())
actors=json.loads((here/'actors.json').read_text())
g=.75
b=np.array([.325,-.4,.30])
for name,k in [('faithful',1),('private-transplant',0)]:
    r=np.zeros((3,3))
    for i,j,p,h in children['1']['record']:r[i,j]=p-k*h+b[i]
    def policy(Q):
        x=np.exp(Q-Q.max(axis=1,keepdims=True))
        return x/x.sum(axis=1,keepdims=True)
    Q=np.array(actors[name]);pi=policy(Q)
    values=np.linalg.solve(np.eye(3)-g*pi, (pi*(r-np.log(3*pi))).sum(axis=1))
    assert np.max(abs(Q-r-g*values))<1e-9
    # Alternate exact evaluation of the current policy and soft policy improvement.
    cur=np.ones((3,3))/3
    for it in range(50):
        v=np.linalg.solve(np.eye(3)-g*cur,(cur*(r-np.log(3*cur))).sum(axis=1))
        nxt=policy(r+g*v)
        if np.abs(nxt-cur).max()<1e-10:break
        cur=nxt
    assert np.max(abs(nxt-pi))<1e-9
    print(name,'exact evaluation/improvement iterations',it+1,'policy discrepancy',np.max(abs(nxt-pi)))
# Exact symbolic obstruction on the circulant control.
import sympy as sp
C=sp.Matrix([[1,4,1],[1,1,4],[4,1,1]])/6
print('exact derivative eigenvalues',list((sp.Rational(3,4)*C-sp.eye(3)).eigenvals()))
