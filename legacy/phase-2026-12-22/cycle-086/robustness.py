"""Exact tolerance for an inherited objective to acquire a preference over allocations."""
from fractions import Fraction as F
from investigation import loads,reading,run
from allocation import press_cost,missing,study
import json
def tolerance(n,meters,right):
    records=[]
    for target in loads(n):
        for actual in loads(n):
            displacement=missing(target,actual)
            if not displacement:continue
            margin=press_cost(actual,(1,2))-press_cost(target,(1,2))
            if reading(target,meters)!=reading(actual,meters):margin+=right
            records.append((F(margin,displacement),target,actual))
    radius,t,a=min(records)
    return dict(radius=str(radius),target=t,alternative=a)
def calculate():
    learned=run()['final']
    results={}
    for n in (2,3):
        base=learned[:n]; stats=study(n,base,(1,2),n)
        for name,extra in [('old',()),('gain',stats['capital_for_gains']),('all',stats['capital_all'])]:
            results[f'{n}/{name}']=tolerance(n,base+extra,2)
    return results
if __name__=='__main__':print(json.dumps(calculate(),indent=2))
