"""Two successive, indivisible services. Learn from the investigator's own actual receipts."""
from itertools import product
from functools import cache
import numpy as np
from ecology import LIB,laws,TABLES,COST,HERE
import json

# These matrices integrate log only after realized physical outcome, before averaging.
STAGES=[]
for t,(plans,_,_,_) in enumerate(LIB):
    rows=[]
    for i,a,b in plans:
        act=np.full(256,a) if i<0 else np.where(TABLES[:,i],b[1],a[1])
        y=TABLES[:,t];paid=COST*(i>=0)
        gain=np.log(1+(act==y).astype(float)-paid)
        fp=(act==1)&(y==0)
        loss=4*fp+((act==0)&(y==1))+paid
        rows.append(np.stack([laws@gain,-(laws@loss),laws@fp]))
    STAGES.append(np.array(rows))


def pick(scores,obj):
    ids=np.flatnonzero(scores[:,obj]>=scores[:,obj].max()-1e-12)
    return int(ids[np.argmax(scores[ids,0].round(12))])


def last(q,obj):
    all_scores=[mat@q for mat in STAGES]
    return np.mean([s[pick(s,obj)] for s in all_scores],axis=0)


def run(q,obj,feedback,transition):
    value=[];first=[];changed=0
    for t,(plans,_,_,_) in enumerate(LIB):
        now=STAGES[t]@q
        future=[]
        extra={}
        for i,a,b in plans:
            if i not in extra:
                if feedback:
                    masks=[TABLES[:,t]==y for y in (0,1)] if i<0 else [
                        (TABLES[:,t]==y)&(TABLES[:,i]==v) for y,v in product(range(2),repeat=2)]
                else:
                    masks=[np.ones(256,dtype=bool)]
                later=np.zeros(3)
                for mask in masks:
                    m=(laws@mask)*q
                    if m.sum():later+=m.sum()*last((m/m.sum())@transition,obj)
                extra[i]=later
            future.append(extra[i])
        both=now+np.array(future)
        j=pick(both,obj)
        changed+=both[j,obj]-both[pick(now,obj),obj]>1e-9
        value.append(both[j]);first.append(plans[j])
    return np.mean(value,axis=0),first,int(changed)


if __name__=='__main__':
    saved={}
    for name,A in [('fixed',np.eye(3)),('cycle',np.roll(np.eye(3),1,axis=1)),
                   ('independent',np.ones((3,3))/3)]:
        for obj,feedback in product((0,1),(False,True)):
            val,policy,changes=run(np.ones(3)/3,obj,feedback,A)
            print(name,'private' if obj==0 else 'protective','feedback',feedback,
                  'total log growth,protective loss,adverse',val*[1,-1,1],
                  'strict foresight changes',changes)
            saved[str((name,obj,feedback))]=policy
    (HERE/'renewal_plans.json').write_text(json.dumps(saved,indent=1))
