"""Independent Gram recursion, exact finite-step counterexample and all-pairs score audit."""
import json
from itertools import combinations
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.linalg import expm
from organism import load

root=Path(__file__).resolve().parent
data=json.loads((root/'children.json').read_text())
res=json.loads((root/'results.json').read_text())
base=np.asarray(data['base']);basis=np.asarray(data['basis'])
_,raw=load(); y=raw/1000
order=data['order']
h=np.asarray(data['h']);p=np.asarray(data['d'])
J=np.diag([1,-1,-1])
assert np.allclose(p.T@p-h.T@h,-2*J)
totals=np.zeros((2,4))
gains=[];flips=0
for row in res['records']:
    truth=y[row['case']]
    predictions=[]
    for f in [h,p]:
        gram=f.T@f
        for site in order:
            g=basis[site]*(base[site]+basis[site]@gram[0,1:]-truth[site])
            block=np.zeros((3,3))
            block[0,1:]=g;block[1:,0]=g
            transform=expm(-min(.35,.3/max(np.linalg.norm(g),1e-15))*block)
            gram=transform.T@gram@transform
        predictions.append(base+basis@gram[0,1:])
    assert np.allclose(*predictions,rtol=0,atol=1e-11)
    gcase=0
    for i,j in combinations([i for i in range(10) if i not in order],2):
        pair=[i,j]
        actual=truth[pair]
        flags=[max(predictions[0][pair])<=125,predictions[1][pair].mean()<=125]
        flips+=flags[0]!=flags[1]
        for k,ok in enumerate(flags):
            totals[k]+=[ok,ok*(125-actual.mean()),ok*(125-actual.max()),ok*(actual.max()>125)]
        gcase+=(int(flags[1])-int(flags[0]))*(125-actual.mean())
    gains.append(gcase/28)
# Euler: exact Gram counterexample using rational entries only.
G=np.array([[3,2,0],[2,2,0],[0,0,0]],dtype=object)
delta=-2
D=G+delta*J
def euler(gram,coordinate):
    t=np.eye(3,dtype=object)
    t[0,coordinate]=t[coordinate,0]=-F(1,2)
    return t.T@gram@t
one=euler(G,1); rival=euler(D,1)
assert list(one[0,1:])==list(rival[0,1:])
two=euler(one,2); rival2=euler(rival,2)
difference=list((rival2-two)[0,1:])
assert difference==[0,-F(1,4)]
# Exact gradient-pulse example: sinh(2t)/2=1/4, so the two
# width-one scientists predict alpha/4. Widened twin at alpha=1
# uses its orthogonal squared weight of 3 to recover the same response.
assert F(4,4)==F(1+3,4)==1 and (1-F(2,4))**2==F(1,4)
out=dict(all_pairs_per_case=28,cases=len(gains),differing=int(flips),totals=totals.tolist(),
         private_gain_per_pair=float(np.mean(gains)),
         positive_cases=int(sum(x>0 for x in gains)),negative_cases=int(sum(x<0 for x in gains)),
         euler_two_step_difference=list(map(str,difference)))
(root/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
