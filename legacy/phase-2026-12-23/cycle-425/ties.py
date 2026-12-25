"""Look for on-path damaging ties or weak dominance; check an independent prior."""
from frontier import laws,TABLES,here
from itertools import product
import numpy as np,json
from scipy.optimize import linprog
r=next(r for r in json.loads((here/'pilot.json').read_text()) if r['t']==3 and r['k']==2)
t=3
# Sum correct decisions and false approvals directly from each possible physical panel.
scores={}
for a in product([i for i in range(8) if i!=t],range(2),range(2)):
    decisions=np.array([a[1+int(x[a[0]])] for x in TABLES])
    scores[a]=(laws@(decisions==TABLES[:,t]),laws@((decisions==1)&(TABLES[:,t]==0)))
pp=[];ff=[]
for s,b,c in product(range(8),scores,scores):
    rate=laws@TABLES[:,s]
    pp.append((1-rate)*scores[b][0]+rate*scores[c][0])
    ff.append((1-rate)*scores[b][1]+rate*scores[c][1])
d=np.array(pp)-r['P']
f=np.array(ff)-r['fp']
v=linprog([0,0,0,-1],A_ub=np.vstack((np.column_stack((d,np.zeros(len(d)))),np.column_stack((-np.eye(3),np.ones(3))))),
          b_ub=np.zeros(len(d)+3),A_eq=[[1,1,1,0]],b_eq=[1],bounds=[(0,1)]*4)
assert v.success
print('max-min supporting prior',v.x,'largest positive excess',max(d@v.x[:3]))
for label,values in [('private',d),('false approval',f)]:
    result=linprog(-values.mean(axis=1),A_ub=-d.T,b_ub=np.zeros(3),A_eq=[np.ones(len(d))],b_eq=[1],bounds=(0,1))
    print('max equal-weight',label,'increase subject to private nonloss in every regime',-result.fun)
from frontier import raw_laws
from fractions import Fraction as F
from math import lcm
N=[sum(map(int,w)) for w in raw_laws]
scale=lcm(*(z*z for z in N))
base={a:[sum(int(w) for w,x in zip(weights,TABLES) if a[1+int(x[a[0]])]==x[t]) for weights in raw_laws] for a in scores}
pilot={(i,j):sum(int(w) for w,x in zip(weights,TABLES) if x[i]) for i in range(8) for j,weights in enumerate(raw_laws)}
def numerator(i,b,c):
    return sum((scale//(n*n))*((n-pilot[i,j])*base[b][j]+pilot[i,j]*base[c][j]) for j,n in enumerate(N))
i,b,c=r['protective']
h=numerator(i,tuple(b),tuple(c))
all_scores=[numerator(i,b,c) for i,b,c in product(range(8),scores,scores)]
assert max(all_scores)==h
print('exact equal-prior optimal deterministic programs',all_scores.count(h),'of',len(all_scores),
      'mean',str(F(h,3*scale)),'next distinct gap',str(F(h-max(v for v in all_scores if v<h),3*scale)))
