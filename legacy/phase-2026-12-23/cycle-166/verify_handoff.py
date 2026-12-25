"""Remove price ties, serialize the external policy and check all seller deviations."""
import json
from pathlib import Path
import numpy as np
import options

options.prices=np.r_[0.,np.arange(.5,options.cases[:,2].max(),1.)]
prices=options.prices
output=[]
for mask in [options.cases[:,0]<=7,options.cases[:,0]>7]:
    states=options.cases[mask]
    labels=np.unique(states[:,2])
    p=options.solve(states,'report_strict_nofee')
    p=json.loads(json.dumps(p))
    w=np.array([[policy.get(str(k),0.) for k in prices] for policy in p['policies']])
    f=np.zeros(len(labels))
    cash=[]
    margins=[]
    for cost,low,high in states:
        chosen=int(np.where(labels==high)[0][0])
        def seller(v):
            return f+w@(prices*(prices<v))
        earn=seller(high)-cost
        investor=earn[chosen]-max(0.,max(seller(low)))
        honest=earn[chosen]-np.delete(earn,chosen).max()
        founder=w[chosen]@np.maximum(high-prices,0)-f[chosen]-low
        assert min(investor,founder)>0 and honest>=.01-1e-8
        margins.append([investor,honest,founder])
        cash.append(float(max(prices[(prices<high)&(w[chosen]>0)])))
    output.append(dict(max_realized_payment=max(cash),max_investment_cost=int(states[:,0].max()),labels=labels.tolist(),plan=p,minimum_margins=np.min(margins,axis=0).tolist()))
Path('strict_bit.json').write_text(json.dumps(dict(threshold=7,arms=output),indent=2))
print([a['minimum_margins'] for a in output])

# If the certificate is wrong, an informed investor can choose any available
# declaration, invest or keep its cost, or exit. Count strict failures only.
wrong=[]
for cost,low,high in options.cases:
    arm=output[int(cost<=7)]
    w=np.array([[p.get(str(k),0.) for k in prices] for p in arm['plan']['policies']])
    net_high=w@(prices*(prices<high))-cost
    net_low=w@(prices*(prices<low))
    inc=net_high.max()-max(0.,net_low.max())
    wrong.append(float(inc))
print('wrong-bit strictly favors shirking or exit',sum(v<-1e-8 for v in wrong))
Path('misclassification.json').write_text(json.dumps(wrong))
