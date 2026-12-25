"""Backward induction over retirement, mixed stock, reserve, trials and production feedback."""
from itertools import product
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from interface import installed,jobs,failures
import json
method=json.loads(Path(__file__).with_name('method.json').read_text())
def make_actions():
    # Identical physical consequences and cash schedules can share one representative.
    distinct={}
    for o in product(range(1,8),repeat=3):
        margin=sum(F(1,2) for x,req in zip(o,installed) if x&req==req)
        margin-=sum(F(3,4) for x in o if x==7)
        need=tuple(failures(o,J) for J in jobs)
        for cap in range(4):
            rescued=tuple(min(cap,n) for n in need)
            missing=tuple(n-v for n,v in zip(need,rescued))
            cash=tuple(margin-F(cap,8)-F(v,4) for v in rescued)
            key=(cash,missing,need[0]!=need[1])
            distinct.setdefault(key,(o,cap))
    return [(cash,missing,learn,desc) for (cash,missing,learn),desc in distinct.items()]
actions=make_actions()
def evaluate(T,m,safe,trial=True,quote=None,automatic=False):
    @lru_cache(None)
    def solve(t,ids,testable):
        if not t:return (F(0),F(0),'done')
        plans=[]
        for cash,miss,learn,(o,cap) in actions:
            if safe and any(miss[i] for i in ids):continue
            value=loss=F(0)
            for i in ids:
                child=solve(t-1,(i,) if learn else ids,True)
                value+=cash[i]-m*miss[i]+child[0]
                loss+=miss[i]+child[1]
            plans.append((value/len(ids),-loss/len(ids),str((o,cap))))
        if testable and len(ids)==2 and (trial or quote is not None):
            for cost,name in [(F(method['mean']),'bench')]*int(trial)+([(quote,'trace')] if quote is not None else []):
                nxt=[solve(t,(i,),False) for i in ids]
                plans.append((sum(x[0] for x in nxt)/2-cost,-sum(x[1] for x in nxt)/2,name))
        # Return minimum harm on ties; exact separation below is checked independently.
        top=max(plans)
        return top[0],-top[1],top[2]
    val,miss,first=solve(T,(0,1),True)
    return dict(T=T,margin=str(m),protected=safe,bench=trial,trace=str(quote),cash=str(val),miss=str(miss),first=first)
def main():
    return [evaluate(t,m,safe,trial,quote) for t,m,safe,trial,quote in
            [(t,m,safe,True,None) for t in (1,2,4) for m in (F(0),F(1),F(3)) for safe in (False,True)]
            +[(4,F(1),True,False,None),(4,F(1),True,True,F(1,8))]]
if __name__=='__main__':print(json.dumps(main(),indent=2))
