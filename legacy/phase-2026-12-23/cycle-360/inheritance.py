"""Exact absorbing-chain solution, with fallible reconstruction of the last-copy rule."""
from fractions import Fraction as F
import json
def solve(matrix,rhs):
    a=[list(row)+[b] for row,b in zip(matrix,rhs)]
    for i in range(len(a)):
        j=next(k for k in range(i,len(a)) if a[k][i]);a[i],a[j]=a[j],a[i]
        divisor=a[i][i];a[i]=[v/divisor for v in a[i]]
        for k in range(len(a)):
            if i!=k:
                factor=a[k][i]
                a[k]=[x-factor*y for x,y in zip(a[k],a[i])]
    return [row[-1] for row in a]
def audit(epsilon):
    floor=0 if epsilon else 1; states=list(range(floor+1,5))
    m=[];rhs=[];damage=[]
    for n in states:
        activity=epsilon if n==1 else 1
        up=F(activity,243);down=F(activity,486)
        m.append([up+down if k==n else -up if k==n+1 else -down if k==n-1 else F(0) for k in states])
        rhs.append(up if n==4 else F(0));damage.append(down)
    i=states.index(2)
    p=solve(m,rhs)[i]
    return dict(target=str(p),extinction=str(1-p if epsilon else 0),periods=str(solve(m,[F(1)]*len(m))[i]),
                harms=str(solve(m,damage)[i]))
answers={str(e):audit(e) for e in (F(0),F(1,1000000),F(1,100),F(1))}
assert answers['0']['target']=='8/15' and answers['0']['harms']=='17/15'
assert all(v['extinction']=='7/31' for k,v in answers.items() if k!='0')
print(json.dumps(answers,indent=2))
