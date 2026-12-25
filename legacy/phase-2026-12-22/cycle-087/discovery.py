"""Finite-horizon decision problem under two persistent demand packagers."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from conveyance import evaluate
LOW=(1,3,0,0); HIGH=(1,0,0,3)
@lru_cache(None)
def value(h,prior,allow_register,fee):
    if not h:return F(0),None,()
    # The posterior remains the prior or becomes 0/1 after an informative active ticket.
    continuation=value(h-1,prior,allow_register,fee)[0]
    perfect=(1-prior)*value(h-1,F(0),allow_register,fee)[0]+prior*value(h-1,F(1),allow_register,fee)[0]
    options=[]
    for cap in [1,2,3]:
        by_state=[];score=F(0)
        for q,a in product(range(4),repeat=2):
            actions=[]
            for t in [0,cap]:
                if t>q:continue
                for witness in range(1+int(allow_register)):
                    learn=t>=2 or witness
                    immediate=min(a,q-t)+F(3,4)*((1-prior)*min(1,t)+prior*min(3,t))-fee*witness
                    future=(perfect*3+continuation)/4 if learn else continuation
                    actions.append((immediate+future,-witness,-t))
            best=max(actions);score+=best[0]/16
            by_state.append((-best[2],-best[1]))
        options.append((score,cap,tuple(by_state)))
    return max(options,key=lambda x:x[0])
def summary(h,w):
    v,t,actions=value(h,F(1,2),w,F(1,4))
    return dict(horizon=h,register=w,value=str(v),cap=t,
                test_states=[list(divmod(i,4)) for i,(grant,_) in enumerate(actions) if grant>=2],
                read_states=[list(divmod(i,4)) for i,(_,read) in enumerate(actions) if read])
def check():
    for h in range(1,17):
        for prior,law in [(0,LOW),(1,HIGH)]:
            best=max(evaluate((0,t),away=law)[0] for t in (1,2,3))
            assert value(h,F(prior),True,F(1,4))[0]==h*best
if __name__=='__main__':
    check()
    print(json.dumps(dict(laws={name:[str(evaluate((0,t),away=law)[0]) for t in (1,2,3)] for name,law in [('low',LOW),('high',HIGH)]},
                          decisions=[summary(h,w) for h in (1,4,8,12,16,32) for w in (False,True)]),indent=2))
