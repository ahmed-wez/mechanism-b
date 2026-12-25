"""Stress: the job already exists and its custodian permits selling early readings."""
from pathlib import Path
import json,runpy
from fractions import Fraction as F
from functools import lru_cache

root=Path(__file__).resolve().parent
e=runpy.run_path(str(root/'standby.py'))

def optimize(obj):
    def value(v):return v[0]-(8*v[1] if obj=='human' else 0)
    @lru_cache(None)
    def solve(states,remaining):
        on=e['policy'](True,obj,False,states,remaining)
        off=e['policy'](False,obj,False,states,remaining)
        delta=F(5,8)*(value(on)-value(off))
        wage=min(F(1),max(F(0),delta/2))
        a=F(1,4)+F(5,8)*wage
        contract=[a*x+(1-a)*y for x,y in zip(on,off)]
        contract[0]-=wage*wage
        candidates=[('contract or spot',tuple(contract))]
        for k in remaining:
            total=[-F(1,2),F(0),F(0),F(1)]
            for bit in (0,1):
                group=tuple(i for i in states if e['rows'][i][k]==bit)
                if not group:continue
                _,child=solve(group,tuple(j for j in remaining if k!=j))
                for j,x in enumerate(child):total[j]+=F(len(group),len(states))*x
            candidates.append((f'early socket {k}',tuple(total)))
        return max(candidates,key=lambda pair:(value(pair[1]),-pair[1][1],-pair[1][2]))
    action,v=solve(tuple(range(len(e['cases']))),e['backup'])
    return dict(first=action,result=[str(x) for x in v])

if __name__=='__main__':
    out={obj:optimize(obj) for obj in ('cash','human','certified')}
    (root/'early.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
