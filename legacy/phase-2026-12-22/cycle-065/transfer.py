"""Replay the acquired policy separately under each real installation, on new jobs."""
from fractions import Fraction as F
from itertools import product
import json
from inquiry import solve,instrument,maps,cost

def deploy(mapping,history=(),left=3):
    action=solve(history,left)[3]
    if action!='stop':
        possible=range(4) if mapping is None else [mapping[action]]
        child=[deploy(mapping,tuple(sorted(history+((action,c),))),left-1) for c in possible]
        return tuple(sum(row[i] for row in child)/len(child)+(-cost,0,1)[i] for i in range(3))
    rule=instrument(history)[2]
    cash=hits=F(0)
    for h,j in product(range(4),range(2)):
        cases=range(4) if mapping is None else [mapping[h]]
        for c in cases:
            guess=rule[h,j]
            if guess is None:continue
            correct=(guess==(c>>j)&1)
            cash+=F(3 if correct else -5,8*len(cases))
            hits+=F(int(correct),2*len(cases))
    return cash,hits,F(0)
def main():
    independent=deploy(None)
    shared=tuple(sum(row)/len(maps) for row in zip(*(deploy(m) for m in maps)))
    assert tuple((a+b)/2 for a,b in zip(independent,shared))==solve((),3)[:3]
    return {k:list(map(str,v)) for k,v in [('independent',independent),('stable_mapping',shared)]}
if __name__=='__main__':print(json.dumps(main(),indent=2))
