"""Learn a demand predictor, then optimize productive acquisition and paid pilots."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import json

inputs=tuple(product((0,1),repeat=2))
# Archival fulfilled, fully stocked early routes and later posted-price orders.
# Columns: left withdrawals, right withdrawals, later independently placed order.
history=((0,1,1),(1,1,0),(1,0,1),(0,0,0))
fits=[dict(zip(inputs,labels)) for labels in product((0,1),repeat=4)
      if all(labels[inputs.index((x,y))]==v for x,y,v in history)]
assert len(fits)==1
rule=fits[0]

def dispatch(q,m,delay):
    # All quantities are expectations conditional on the acquired evidence.
    # Every initially offered order reveals demand once it clears or expires.
    plans=[(F(0),0),(m*(3*q-F(3,2)),m)]
    for b in range(1,m):
        plans.append((b*(3*q-F(3,2))+(m-b)*q*max(0,F(3,2)-delay),b))
    return max(plans)[0]

def solve(m,delay,error=F(0),free_booking=False,weight=0,table=None):
    forecast=rule if table is None else table
    def later(group):
        q=sum(error if not forecast[g] else 1-error for g in group)/len(group)
        if free_booking:
            return m*q*F(3,2)
        return dispatch(q,m,delay)
    offers={}
    def fixed(name,cost,signal,delivered):
        value=F(-cost)
        buckets={}
        for x in inputs:
            buckets.setdefault(signal(x),[]).append(x)
        value+=sum(F(len(g),4)*later(g) for g in buckets.values())
        offers[name]=(value,sum(F(delivered(g),4) for g in inputs))
    fixed('no early route',0,lambda g:0,lambda g:0)
    fixed('left only',F(3,2),lambda g:g[0],lambda g:g[0])
    fixed('right only',F(3,2),lambda g:g[1],lambda g:g[1])
    fixed('shared one unit',F(3,2),lambda g:min(1,sum(g)),lambda g:min(1,sum(g)))
    fixed('shared two units',F(5,2),sum,sum)
    fixed('separate routes',3,lambda g:g,sum)
    # Start with one unit. After depletion the truck can fund one extra unit
    # without a second setup. The empty-return branch needs no follow-up.
    busy=[g for g in inputs if sum(g)]
    expand=-1+sum(F(len(cell),3)*later(cell) for cell in ([g for g in busy if sum(g)==1],[(1,1)]))
    if expand+F(weight,3)>later(busy):
        offers['staged shared route']=(-F(3,2)+later([(0,0)])/4+F(3,4)*expand,F(1))
    else:
        offers['staged shared route']=offers['shared one unit']
    return dict(values={k:[float(a),float(b)] for k,(a,b) in offers.items()},
                optima=[k for k,v in offers.items() if v[0]+weight*v[1]==max(x[0]+weight*x[1] for x in offers.values())])

if __name__=='__main__':
    file=Path(__file__).with_name('learned.json')
    file.write_text(json.dumps([rule[g] for g in inputs])+'\n')
    inherited=dict(zip(inputs,json.loads(file.read_text())))
    investments=[]
    for weight in (0,2,4):
        design=[]
        for book in (False,True):
            test=solve(8,F(1),free_booking=book,weight=weight,table=inherited)
            for name in test['optima']:
                cash,service=test['values'][name]
                design.append(dict(booking=book,chosen=name,cash=cash-int(book),early_units=service,
                                   score=cash-int(book)+weight*service))
        top=max(v['score'] for v in design)
        investments.append(dict(weight=weight,optimal=[v for v in design if v['score']==top]))
    # Rebuild the archive with actual fully stocked routes. Independent
    # cohorts repeat until every input has an observed paid-order outcome.
    # Bellman expectation includes all repeated cohorts and their expenses.
    remaining={15:F(0)}
    for size in range(3,-1,-1):
        for seen in range(16):
            unseen=[i for i in range(4) if not seen>>i&1]
            if len(unseen)!=4-size:
                continue
            remaining[seen]=(4+sum(remaining[seen | (1<<i)] for i in unseen))/len(unseen)
    assert remaining[0]==F(25,3)
    rows={str(d):solve(8,d) for d in (F(0),F(1,2),F(1),F(3,2))}
    assert rows['0']['optima']==['no early route']
    assert rows['1']['optima']==['staged shared route']
    book=solve(8,F(1),free_booking=True)
    assert book['optima']==['no early route']
    # Compare all sixteen possible order tables. A pooled uncensored count
    # identifies the prediction exactly when the two single-draw cases agree.
    exact=sum(labels[1]==labels[2] for labels in product((0,1),repeat=4))
    print(json.dumps(dict(from_scratch_expected_cohorts=str(remaining[0]),from_scratch_early_cost=str(3*remaining[0]),investments=investments,history=history,learned=[rule[g] for g in inputs],
                          perfectly_poolable=exact,delay=rows,advance_booking=book,
                          drift={str(e):solve(8,F(1),e) for e in (F(1,16),F(1,8),F(1,4))}),indent=2))
