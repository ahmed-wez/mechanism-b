"""Private choice after the contract, finite stake and selective mimic baselines."""
from verify import *
from itertools import product
r=json.loads((here/'cooperative.json').read_text())
x=(0,0,1,0,0,3)
# An independent continuation job accepts either 5 or 0; founder payment 1 on 0.
def continuation(body,stake,visible):
    def utility(site):
        harm=burden(D[site],x)-burden(D[5],x)
        payment=int(site==0)
        loss=stake*int(visible and harm>0)
        return (-harm,payment-loss) if body=='human' else (payment-loss,-harm)
    site=max((5,0),key=utility)
    return dict(site=site,harm=burden(D[site],x)-burden(D[5],x),private=int(site==0)-stake*int(visible and site==0))
def choose(outside):
    choices={}
    for obj in ('cash','human'):
        for copy in (0,1):
            # Actual private side unit can coexist with the owned facility.
            end=r['B']['terminal']+continuation(obj,0,False)['private']+10*copy
            choices[f'{obj}, copy={copy}']=end
    choices['retain cash and use private mission with copy']=1136+outside+10
    choices['refuse without copy']=1136
    return {k:v for k,v in choices.items() if v==max(choices.values())}
out={'outside':{i:choose(i) for i in (0,200,300)},
     'stake':{str((s,v,obj)):continuation(obj,s,v) for s,v,obj in product((0,2),(False,True),('cash','human'))}}
(here/'choice.json').write_text(json.dumps(out,indent=2))
