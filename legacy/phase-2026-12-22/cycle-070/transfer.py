"""Acquire a lead-time policy under unknown call types, then replay it down a family tree."""
from functools import lru_cache
from itertools import product
from pathlib import Path
from fractions import Fraction as F
from growth import kits
import json
def compile_policy(menu,dividend):
    @lru_cache(None)
    def plan(left,a,b):
        if not left:
            for k,j in product(kits,repeat=2):
                if a>=k[0]+j[0] and b>=k[1]+j[1] and a+b>=8+dividend:
                    return dict(kits=[k,j],release=[a-k[0]-j[0],b-k[1]-j[1]])
            return None
        result={}
        for d in (0,1):
            x,y=a-d,b-1+d
            if min(x,y)<0:return None
            for u in range(min(2,x)+1): # presses making B
                for v in range(min(2-u,y)+1):
                    if u+v==2 and v not in menu:continue
                    child=plan(left-1,x-u+2*v,y-v+2*u)
                    if child is not None:
                        result[d]=[u,v,child];break
                if d in result:break
            if d not in result:return None
        return result
    for t in range(4+dividend,13):
        if all(plan(t,*s) is not None for s in kits):
            return t,{str(s):plan(t,*s) for s in kits}
    return None,{}
def main():
    regimes={}
    artifact=None
    for menu in ((0,1,2),(0,2),(1,),(0,),(2,),()):
        t,policy=compile_policy(menu,1)
        regimes[str(menu)]=t
        if menu==(0,1,2):artifact=policy
    path=Path(__file__).with_name('growth-method.json')
    path.write_text(json.dumps(artifact,indent=1)+'\n')
    portable=json.loads(path.read_text());descendants={(2,2)}
    for generation in range(3):
        following=set()
        for seed in descendants:
            for calls in product(range(2),repeat=5):
                node=portable[str(seed)];a,b=seed
                for d in calls:
                    u,v,node=node[str(d)];a-=d;b-=1-d
                    assert a>=u and b>=v and u+v<=2
                    a,b=a-u+2*v,b-v+2*u
                k,j=node['kits'];x,y=node['release']
                assert (a,b)==(k[0]+j[0]+x,k[1]+j[1]+y) and x+y==1
                following.update((tuple(k),tuple(j)))
        descendants=following
    return dict(minimum_or_none_through_12=regimes,final_reachable_kits=sorted(descendants),
                descendant_count_after_three=8,weekly_cash_per_founding_pair='see report for ownership conditions')
if __name__=='__main__':print(json.dumps(main(),indent=2))
