"""Replay serialized methods on underlying panels and check the law-free combinatorial result."""
from future import HERE,trees,TABLES,laws
import numpy as np
from itertools import combinations
from fractions import Fraction as F
from math import comb
import json

def answer(panel,tree):
    i,j,k=tree
    u=int(panel[i])
    return 2*u+int(panel[k if u else j])

truth=np.array([[answer(panel,tree) for tree in trees] for panel in TABLES])
rec=json.loads((HERE/'scientists.json').read_text())
for name,library in rec.items():
    for choice,code in library.items():
        success=np.zeros(len(trees))
        for line in code:
            decoder=np.array(line['decode'])
            trans=np.array([answer(panel,line['tree']) for panel in TABLES])
            success+=line['w']*(laws[2]@(truth==decoder[trans]))
        print(name,choice,'replay mean,min',success.mean(),min(success))
late=json.loads((HERE/'late_child.json').read_text())
for choice in ('private','universal'):
    success=np.zeros(len(trees))
    for i,w in enumerate(late[choice]):
        if w<1e-12:continue
        code=np.array(late['code'][str(i)])
        for panel,prob,actual in zip(TABLES,laws[2],truth):
            j,a,b=code[int(panel[i])].T
            success+=w*prob*(np.where(panel[j],b,a)==actual)
    print('late',choice,'replay mean,min',success.mean(),min(success))
# Exact all-world check. On each true path the successful guesses must equal its unmeasured bits.
for b,l in [(2,0),(1,1),(0,2)]:
    masks=list(combinations(range(8),b))
    tally={}
    for u,v in combinations(range(8),2):
        pair={u,v}
        tally[u,v]=sum((F(1,2)**max(0,2-l-len(pair.intersection(mask))) for mask in masks),F(0))/len(masks)
    values={tally[tuple(sorted((i,k if panel[i] else j)))] for panel in TABLES for i,j,k in trees}
    assert len(values)==1
    formula=sum(F(comb(2,h)*comb(6,b-h),comb(8,b))*F(1,2)**max(0,2-l-h)
                for h in range(min(2,b)+1))
    assert values=={formula}
    print('law-free every panel and adaptive request; early,late,value',b,l,formula)
