"""Exact checks of downstream pricing and voluntary advance sale of pricing rights."""
from itertools import product
import json
from market import F, names, choices, truth, prior, types, cancel, demand, values, score
from market import responses, expected, evaluate, deposit, hi, lo

def competing_prices(m):
    revenues = {p: p * sum(m[t]*demand(t,p) for t in names) for p in values}
    return {p for p in values if revenues[p] == max(revenues.values())}

def run():
    # Convexity extends every strict vertex comparison to mixed type strategies.
    blind = competing_prices(prior)
    assert blind == {F(9,16)}
    blind_price = next(iter(blind))
    for actions in product(choices, repeat=3):
        s = dict(zip(names,actions))
        for outcome in (0,1):
            m = {t: prior[t]*(cancel(t,s[t]) if outcome else 1-cancel(t,s[t])) for t in names}
            group = competing_prices(m)
            assert group <= ({F(9,16)} if outcome else {F(5,16),F(7,16)})
            if outcome or s['L']=='release':
                assert group == ({F(9,16)} if outcome else {F(5,16)})
            # Even if two different prices win at vertices, all upper-group
            # buyers accept any price <=9/16. Exclude higher prices for mixtures.
            for p in values[5:]:
                assert sum(m[t]*(blind_price*demand(t,blind_price)-p*demand(t,p)) for t in names)>0

    p = responses(truth)
    thresholds = {}
    for t in names:
        u = score(t,F(3,16),F(1,64),1,deposit[hi]-deposit[lo],F(3,16))
        if t=='L':
            assert u['release']>max(u['keep'],u['repair'])
            continue
        alt = truth[t]
        assert u[alt]>u[({'keep','repair'}-{alt}).pop()]
        slope = types[t][0]*(expected(t,alt,p)-expected(t,'release',p))
        thresholds[t]=(u[alt]-u['release'])/slope

    blind_harm=sum(prior[t]*types[t][0]*demand(t,blind_price) for t in names)
    blind_buyer=sum(prior[t]*sum(max(v-blind_price,0) for v in
                   (values[4:] if t=='L' else values[:4]))/4 for t in names)
    examples=[]
    for n in (1,3,5,100):
        s={t: ('release' if t=='L' or n>thresholds[t] else truth[t]) for t in names}
        outside=evaluate(s)
        owner=n*F(outside['profit_gain'])
        avoided=n*(F(outside['unrepresented_loss'])-blind_harm)
        def base(t,a):
            return score(t,F(3,16),F(1,64),1,deposit[hi]-deposit[lo],F(3,16))[a]
        diagnostic=sum(prior[t]*(base(t,truth[t])-base(t,s[t])) for t in names)
        willingness=avoided+diagnostic
        assert willingness>owner>0
        fee=(owner+willingness)/2
        examples.append(dict(n=n,outside_strategy=s,owner_minimum=owner,
                    loss_avoided=avoided,original_choice_gain=diagnostic,
                    person_maximum=willingness,advance_fee=fee,
                    later_buyer_surplus_change=n*(blind_buyer-F(outside['buyer_surplus']))))
    return dict(thresholds=thresholds,blind_harm=blind_harm,blind_buyer=blind_buyer,contracts=examples)

if __name__=='__main__':
    print(json.dumps(run(),default=str,indent=2))
