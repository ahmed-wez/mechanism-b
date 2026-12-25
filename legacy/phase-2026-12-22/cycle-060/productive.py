"""Value actual paid production, optional discovery and retention of commitments."""
from functools import lru_cache
from fractions import Fraction as F
from refill import start,apply,types
from pathlib import Path
import json

def plan(horizon,funds,know=False,open_class=False,forced=False):
    @lru_cache(None)
    def solve(days,state,B):
        if not days:return F(0),0
        options=[]
        for q in range(5):
            if 40+2*q>B:continue
            groups=apply(state,q)
            if open_class and B-12*q<40:continue
            value=F(0)
            for p,group in groups.items():
                gain=13*p-12*q
                if B+gain<40:break
                value+=F(len(group),len(state))*(gain+solve(days-1,group,B+gain)[0])
            else:
                options.append((value,q))
        return max(options)
    if forced:
        tree=json.loads(Path(__file__).with_name('refill-method.json').read_text())
        def evaluate(days,state,B,node):
            if 'quota' in node:return solve(days,state,B)[0]
            q=node['jobs']
            if not days or B<41+2*q:return None
            result=F(0)
            for paid,group in apply(state,q).items():
                gain=13*paid-12*q-1  # quarter-unit setup for a special handoff
                if B+gain<40:return None
                tail=evaluate(days-1,group,B+gain,node['net_payments'][str(paid)])
                if tail is None:return None
                result+=F(len(group),len(state))*(gain+tail)
            return result
        val=evaluate(horizon,start,funds,tree)
        return {'feasible':val is not None,'expected_net':str(val/4) if val is not None else None}
    if know:
        value=sum(solve(horizon,(s,),funds)[0] for s in start)/len(start)
        action=None
    else:
        value,action=solve(horizon,start,funds)
    return dict(expected_net=str(value/4),first_invoice_jobs=action)

if __name__=='__main__':
    rows=[]
    for B in [40,52,88]:
        for h in [1,4,12]:
            rows.append(dict(opening=B/4,horizon=h,closed=plan(h,B),open=plan(h,B,open_class=True),
                             informed=plan(h,B,know=True),frontload=plan(h,B,forced=True)))
    print(json.dumps(rows,indent=2))
