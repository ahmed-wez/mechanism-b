"""Check what transfers when contributors have different outcomes and donation propensities."""
from itertools import product
from scipy.optimize import linprog
import json
from pathlib import Path
types=list(product(range(2),repeat=4))  # recent bit, historical bit, narrow completion, broad completion
def bounds(narrow,broad,objective):
    features=[lambda t:1]+[lambda t,i=i:t[2]*(t[0]==i) for i in range(2)]+[
        lambda t,i=i,j=j:t[3]*(t[:2]==(i,j)) for i,j in product(range(2),repeat=2)]
    vals=[]
    for sign in (1,-1):
        sol=linprog([sign*objective(t) for t in types],A_eq=[[f(t) for t in types] for f in features],
                    b_eq=[1,*narrow,*broad],bounds=(0,None))
        assert sol.success
        vals.append(sign*sol.fun)
    return vals
s,b=21/80,15/91
out={}
for name,narrow,broad in [('same_mix',[s/2,s/2],[b/4]*4),('opposite_mix',[s,0],[0,0,b/2,b/2])]:
    lower=[max(narrow[i],sum(broad[i*2:i*2+2])) for i in range(2)]
    rec=bounds(narrow,broad,lambda t:t[0])
    joint=bounds(narrow,broad,lambda t:t[0]*t[1])
    assert abs(rec[0]-lower[1])+abs(rec[1]-(1-lower[0]))<1e-8
    assert abs(joint[0]-broad[3])+abs(joint[1]-(1-lower[0]-broad[2]))<1e-8
    out[name]={'recent':rec,'recent_and_historical':joint}
Path(__file__).with_name('identification.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
