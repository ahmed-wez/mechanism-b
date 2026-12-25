"""Infer a menu qualification in a small rule language and transfer it to fresh catalogs."""
from itertools import product,combinations,permutations
import sys,json,random
from study import PAIRS,load,examples
Q=list(product(PAIRS,repeat=3))

def outcome(d,h):
    (a,b),yes,no=d
    shown=yes if h.index(a)<h.index(b) else no
    actual=next(i for i in h if i in shown)
    best=next(i for i in h if i in yes or i in no)
    return actual==best

def features(d):
    (a,b),yes,no=d
    return (yes==no, a in yes,b in no,set(yes)-set(no)=={a},set(no)-set(yes)=={b})

def run(path):
    rows=list(load(path));ids=list(range(len(rows)));random.Random(2079).shuffle(ids)
    train=[rows[i] for i in ids[:2500]];test=[rows[i] for i in ids[2500:]]
    hs={tuple(v for v in x if v<4) for _,x,_,_ in train}
    labels={d:all(outcome(d,h) for h in hs) for d in Q}
    # Search disjunction of equality and a conjunction of local membership tests.
    for n in range(1,5):
        candidates=[s for s in combinations(range(1,5),n) if all(
            (features(d)[0] or all(features(d)[i] for i in s))==v for d,v in labels.items())]
        if candidates:break
    chosen=candidates[0]
    # On equal-width two-item menus one exact set difference implies a common item.
    # The second difference must identify which alternative can be lost in the other branch.
    catalog_orders=set()
    for _,_,y,_ in test:
        options=sorted(y)[:4]
        catalog_orders.add(tuple(options.index(v) for v in y if v in options))
    assert len(catalog_orders)==24
    transferred={d:all(outcome(d,h) for h in catalog_orders) for d in Q}
    for d in Q:
        assert transferred[d]==(features(d)[0] or all(features(d)[i] for i in chosen))
        assert transferred[d]==(features(d)[0] or (features(d)[3] and features(d)[4]))
    eligible={i for i,*_ in examples(test)}
    improved=worsened=queried=0
    for i,g,m,change,w in examples(test):
        if g<=6:
            queried+=w
            if m<0:
                if change:improved+=w
                else:worsened+=w
    denom=len(eligible)
    return dict(training_orders=len(hs),catalog_B_orders=len(catalog_orders),rule_features=chosen,
                exact_minimal_candidates=candidates,universally_truthful=sum(transferred.values()),
                checked_designs=len(Q),safe_nonconstant=sum(v and d[1]!=d[2] for d,v in transferred.items()),
                later_reference_gain=dict(improved=improved/denom,worsened=worsened/denom,
                maximum_reference_error_for_positive_sign=(improved-worsened)/(2*denom)))
if __name__=='__main__': print(json.dumps(run(sys.argv[1]),indent=2))
