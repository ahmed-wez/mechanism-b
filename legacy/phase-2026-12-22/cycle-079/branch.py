"""Learn a contingent two-item offer. Contrast passive measurements and strategic answers."""
from collections import Counter
from itertools import permutations,product
import json
import random
import sys
from study import load, PAIRS

def run(path):
    rows=list(load(path));ids=list(range(len(rows)));random.Random(2079).shuffle(ids)
    def sample(keys):
        return Counter(tuple(v for v in rows[i][1] if v<4) for i in keys)
    train,test=sample(ids[:2500]),sample(ids[2500:])
    types=list(permutations(range(4)))
    assert set(types)==set(train)==set(test)
    designs=list(product(PAIRS,repeat=3))
    def outcomes(q,p,r,h):
        first=h.index(q[0])<h.index(q[1])
        shown=p if first else r
        ordinary=next(i for i in h if i in shown)
        strategic=next(i for i in h if i in p or i in r)
        return ordinary,strategic
    compiled={d:[outcomes(*d,h) for h in types] for d in designs}
    def evals(d,idx,dist,margins):
        top=cash=distance=changed=0
        for h,(a,b) in zip(types,compiled[d]):
            w=dist[h];v=(a,b)[idx]
            top+=w*(v==h[0]);cash+=w*margins[v];distance+=w*h.index(v);changed+=w*(a!=b)
        return (cash,top,distance,changed)
    cases=[];main=None
    for margins in permutations(range(4)):
        def optimum(pool,idx,objective):
            return max(pool,key=lambda d:(evals(d,idx,train,margins)[objective],tuple(-x for p in d for x in p)))
        fixed=[d for d in designs if d[1]==d[2]]
        selections={
            'fixed_cash':optimum(fixed,0,0),
            'passive_cash':optimum(designs,0,0),
            'strategic_cash':optimum(designs,1,0),
            'passive_beneficiary':optimum(designs,0,1),
            'strategic_beneficiary':optimum(designs,1,1)}
        row={}
        for label,d in selections.items():
            row[label]=dict(question=d[0],yes=d[1],no=d[2],
                            passive=evals(d,0,test,margins),strategic=evals(d,1,test,margins))
        x=row['passive_cash']['passive'];y=row['fixed_cash']['passive']
        cases.append(dict(extra_margin=x[0]-y[0],extra_top_choices=x[1]-y[1],
                          improved_by_strategic_reporting=row['passive_cash']['strategic'][1]-x[1]))
        if margins==(0,1,2,3):main=row
    return dict(test_people=2500,metric_order=['cash units','top choices','total rank loss','different deliveries under free branch selection'],
                base_margins=main,sensitivity={k:dict(min=min(r[k] for r in cases),max=max(r[k] for r in cases),
                positive=sum(r[k]>0 for r in cases),negative=sum(r[k]<0 for r in cases)) for k in cases[0]})
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
