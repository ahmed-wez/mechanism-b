"""Find the best public threshold bit without relying on seller declarations."""
import json
import numpy as np
from options import cases,solve

rows=[]
for col,name in enumerate(['cost','unadapted_value','adapted_value']):
    for k in np.unique(cases[:,col])[:-1]:
        left=cases[:,col]<=k
        plans=[solve(cases[s],'blind') for s in [left,~left]]
        rows.append(dict(field=name,threshold=int(k),margin=min(p['margin'] for p in plans),plans=plans))
best=max(rows,key=lambda r:r['margin'])
core=cases[[20,24]]
pair=solve(core,'report_fee')
assert np.isclose(pair['margin'],-1/3)
print({k:v for k,v in best.items() if k!='plans'})
print(best['plans'])
print(pair)
with open('signal.json','w') as f:
    json.dump(dict(best=best,examined=len(rows),pair=pair),f,indent=2)

# Separate the lower-bound witness using a verifiable cost bit, then audit
# every best report since indifferent suppliers can choose different menus.
groups=[cases[cases[:,0]<=7],cases[cases[:,0]>7]]
arms=[]
from options import prices
for states in groups:
    plan=solve(states,'report_fee')
    cash=np.array(plan['fees'])
    lotteries=np.array([[policy.get(str(k),0.) for k in prices] for policy in plan['policies']])
    margins=[]
    for c,l,h in states:
        def receipts(v):
            return cash+lotteries@(prices*(prices<=v))
        high=receipts(h)-c
        buyers=lotteries@np.maximum(h-prices,0)-cash-l
        best=high>=high.max()-1e-8
        margins.append([float(high.max()-max(0.,receipts(l).max())),float(min(buyers[best]))])
    arms.append(dict(plan=plan,worst_over_best_reports=np.min(margins,axis=0).tolist()))
with open('verified_bit.json','w') as f: json.dump(dict(threshold=7,arms=arms),f,indent=2)
print([a['worst_over_best_reports'] for a in arms])
