"""Learn when to buy a clearance from a recipient controlling the displaced reservation."""
from collections import defaultdict,Counter
from fractions import Fraction as F
from routing import data

def fit(train,limit,fee):
    groups=defaultdict(list)
    for _,_,t,f,_ in train:groups[t//2].append(f)
    # Revenue gain from general is 1 below three and -2 at/above three.
    return {g:sum(int(f<limit)*(1-3*int(f>=3)) for f in xs)>len(xs)*fee
            for g,xs in groups.items()}

def run(rows,plan,limit,fee,required):
    c=Counter();cash=F(0);reserve=F(0)
    for _,_,t,f,_ in rows:
        g=min(plan,key=lambda k:abs(k-t//2))
        read=plan[g];cash-=fee*read;reserve=max(reserve,-cash)
        general=read and f<limit
        cash+=1 if general else 3*int(f>=3)
        c['reads']+=int(read);c['general']+=int(general)
        c['breaches']+=int(general and f>=required)
    return dict(**c,cash=str(cash),opening_float=str(reserve))

def audit():
    rows=data();train=[r for r in rows if r[0]<=2015];test=[r for r in rows if r[0]>=2016]
    out={}
    for n,limit,required,fee in [('original',1,1,F(1,8)),('obsolete',2,1,F(1,8)),
        ('looser_revision',2,2,F(1,8)),('public_record',1,1,F(0))]:
        out[n]=run(test,fit(train,limit,fee),limit,fee,required)
    out['no_clearance']=run(test,{0:False},1,0,1)
    return out
if __name__=='__main__':
    import json
    print(json.dumps(audit(),indent=2))
