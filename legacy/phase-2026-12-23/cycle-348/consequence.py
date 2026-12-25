"""Couple the repaired and redirected plans on identical fresh jobs."""
import sys,json
import numpy as np
from itertools import permutations
from repair import load,inherited
ys,_,_=load(sys.argv[1]);out=[]
for y in ys:
    result={}
    for name in ['protected','no_veto']:
        comparisons=[]
        for r in y:
            b,_,s=inherited(r)
            tasks=set(permutations(b)) if name=='protected' else {(0,0,0)}
            delta=[]
            for f in tasks:
                H=np.maximum(np.array(s)-f,0);P=abs(np.array(s)-3)*(H>0)
                hi=max(range(3),key=lambda i:(H[i],P[i]))
                pi=max(range(3),key=lambda i:(P[i],H[i]))
                delta.append([P[pi]-P[hi],H[hi]-H[pi],hi!=pi])
            comparisons.append(np.mean(delta,0))
        result[name]=np.mean(comparisons,0).tolist()
    out.append(result)
print(json.dumps(out,indent=2))
