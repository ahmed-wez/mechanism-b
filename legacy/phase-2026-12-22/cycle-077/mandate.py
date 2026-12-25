"""A finite penalty that reproduces a hard mandate can change behavior after ordinary learning."""
from fractions import Fraction as F
from allocation import solve
import json
def threshold():
    safe=solve('mixture',0,hard=True)['objective']
    b=F(0);path=[]
    while True:
        policy=solve('mixture',64*b)
        path.append((b,policy['double']))
        if not policy['double']:
            assert policy['objective']==safe
            return b,path
        loss=policy['objective']-b*policy['double']
        next_b=(safe-loss)/policy['double']
        assert next_b>b
        b=next_b
def run():
    b,path=threshold()
    post=F(1,5) # both independently metered updated layouts are one in the previous wave
    updated=solve('mixture',64*b,prior_i=post)
    hard=solve('mixture',64*b,prior_i=post,hard=True)
    safe_phase=solve('mixture',4096,hard=True,transfer=True)
    c,i=safe_phase['linked']['records'],safe_phase['independent']['records']
    d=sum(p for r,p in i.items() if r not in c)
    assert d==F(1,96)
    budgets=[]
    for budget in (F(1,40),F(1,100),F(1,1000)):
        length=0
        while F(1,40)*(1-d)**length>budget:length+=1
        budgets.append(dict(budget=budget,safe_waves_before_switch=length))
    return dict(threshold=b,iterations=path,posterior_independent=post,
                strict_before=solve("mixture",64*80),strict_after=solve("mixture",64*80,prior_i=post),
                fixed_penalty_after_learning=updated,hard_after_learning=hard,
                safe_learning_detection=d,lifetime_budgets=budgets)
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
