"""Compare every deterministic standing price on the modeled bid grid."""
from commitment import run
from market import F, values, names, prior, demand, types, evaluate
import json

def compare():
    case=next(row for row in run()['contracts'] if row['n']==5)
    outside=evaluate(case['outside_strategy'])
    blind=F(outside['blind_price'])
    revenue=blind*sum(prior[t]*demand(t,blind) for t in names)+F(outside['profit_gain'])
    rows=[]
    for p in values:
        sales=sum(prior[t]*demand(t,p) for t in names)
        harm=sum(prior[t]*types[t][0]*demand(t,p) for t in names)
        surplus=sum(prior[t]*sum(max(v-p,0) for v in
                    (values[4:] if t=='L' else values[:4]))/4 for t in names)
        owner_cost=5*(revenue-p*sales)
        person_gain=case['original_choice_gain']+5*(F(outside['unrepresented_loss'])-harm)
        buyers_gain=5*(surplus-F(outside['buyer_surplus']))
        rows.append(dict(price=p,owner_cost=owner_cost,person_gain=person_gain,
                         buyers_gain=buyers_gain,sales_per_outlet=sales,harm_per_outlet=harm,
                         combined_gain=person_gain+buyers_gain-owner_cost))
    feasible=[r for r in rows if min(r['person_gain'],r['buyers_gain'],r['combined_gain'])>0]
    assert [r['price'] for r in feasible]==[F(7,16)]
    r=feasible[0]
    assert r['person_gain']>F(11,100) and r['buyers_gain']>F(9,100)
    assert F(20,100)>r['owner_cost']
    return rows

if __name__=='__main__':
    print(json.dumps(compare(),default=str,indent=2))
