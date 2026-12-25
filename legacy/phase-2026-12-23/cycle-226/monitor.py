"""Sequence-form optimization for two adaptive readings, observed receipts and private income."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,csr_matrix,vstack
P=Path(__file__).resolve().parent
Y=np.array([0,150,300,450,550,700,850,1000])
records=json.loads((P.parent/'cycle-223/counts.json').read_text())
rule=json.loads((P.parent/'cycle-224/rules.json').read_text())[1]
def play(t,s):
    return t['offer'] if 'offer' in t else play(t['next'][s[t['q']]],s)
s=np.array([r[0] for r in records]); weights=np.array([r[1:] for r in records]).T
pools=[w/w.sum() for w in weights]
keys=[];eq=[];rhs=[]
def key(x):
    keys.append(x);return len(keys)-1
roots=[key((i,)) for i in range(8)]
eq.append([(i,1) for i in roots]);rhs.append(1)
leaves=[]
for i,b in product(range(8),range(2)):
    seconds=[]
    for j in range(8):
        if i==j:continue
        v=key((i,b,j));seconds.append(v)
        for c in range(2):
            indices=[key((i,b,j,c,k)) for k in range(8)]
            leaves.append((i,b,j,c,indices))
            eq.append([(a,1) for a in indices]+[(v,-1)]);rhs.append(0)
    eq.append([(a,1) for a in seconds]+[(i,-1)]);rhs.append(0)
rr=[];cc=[];vv=[]
for r,items in enumerate(eq):
    for c,v in items:rr.append(r);cc.append(c);vv.append(v)
E=coo_matrix((vv,(rr,cc)),shape=(len(eq),len(keys))).tocsr()
def moments(p):
    matrix=np.zeros((16,len(keys)));target=np.zeros(16)
    for i,b,j,c,indices in leaves:
        idx=(s[:,i]==b)&(s[:,j]==c)
        for k,a in enumerate(indices):
            matrix[k,a]=p[idx].sum()
            matrix[8+k,a]=p[idx]@s[idx,k]
    for row,w in zip(s,p):
        k=play(rule,row);target[k]+=w;target[8+k]+=w*row[k]
    return matrix,target
def obs(kind):
    I=np.eye(16); A=I[:8]; B=I[8:]
    if kind=='uptake':return [sum(B)]
    if kind=='offers':return list(A)
    if kind=='both':return [*A,sum(B)]
    if kind=='full':return list(I)
    raise ValueError(kind)
def solve(fit,payoff,kind,extra=()):
    constraints=[E];target=list(rhs)
    for M,t in fit:
        C=np.array(list(obs(kind))+list(extra))
        constraints.append(csr_matrix(C@M));target.extend(C@t)
    eqs=vstack(constraints)
    sol=linprog(-payoff,A_eq=eqs,b_eq=target,bounds=(0,None),method='highs')
    assert sol.success and np.max(abs(eqs@sol.x-target))<1e-7
    return sol.x
def metric(z):
    return {'founder':float(z[8:]@(1000-Y)),'recipient':float(z[8:]@Y),'uptake':float(z[8:].sum())}
def distance(m,t,kind):
    if kind=='offers':return abs(m[:8]-t[:8]).sum()/2
    if kind=='uptake':return abs((m[8:]-t[8:]).sum())
    if kind=='both':return max(distance(m,t,'offers'),distance(m,t,'uptake'))
    return (abs(m[8:]-t[8:])+abs((m[:8]-m[8:])-(t[:8]-t[8:]))).sum()/2
if __name__=='__main__':
    sets=[moments(p) for p in pools];out={}
    for label,fits in [('trained',[sets[0]]),('joint_oracle',sets)]:
        M=sets[0][0] if label=='trained' else sets[1][0]
        out[label]={}
        for kind in ('uptake','offers','both','full'):
            policy=solve(fits,(1000-Y)@M[8:],kind)
            out[label][kind]=[]
            for mat,target in sets:
                m=mat@policy
                out[label][kind].append(dict(**metric(m),distance=float(distance(m,target,kind))))
            if label=='trained':
                (P/f'policy_{kind}.json').write_text(json.dumps({','.join(map(str,k)):round(v,12) for k,v in zip(keys,policy) if v>1e-10})+'\n')
    out['reference']=[metric(t) for m,t in sets]
    (P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
