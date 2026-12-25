"""Strategic schedules, repair limits and production-as-experiment control."""
from field import *
worlds=[[(a,),(b,),(c,d)] for a,b,c,d in product((2,10),(2,10),(2,10),(3,9))]
def evaluate(arch,**kwargs):
    paths=[run(h,arch,**kwargs) for h in worlds]
    return dict(terminal=sum(p['terminal'] for p in paths)/16,minimum=min(p['low'] for p in paths),
        hidden_work=sum(8*s['private'] for p in paths for s in p['stages'])/16)
def production_learning():
    scores=[]
    for h in worlds:
        w=Ledger(560);regret=0
        for i,v in enumerate(h):
            lot=(1,12,12)[i];w.pay('construction and per-period program',9)
            learned={}
            for block in range(8):
                if block==0:k=0
                elif len(v)==2 and block==1 and learned[0]>6:k=1
                else:k=min([None,*learned],key=lambda j:6 if j is None else learned[j])
                actual=6 if k is None else v[k]
                charge=invoice(lot,16*actual)
                w.pay('bulk',16+charge);w.credit('receipts',16*13)
                if k is not None:
                    possibles=(2,10) if k==0 else (3,9)
                    candidates=[z for z in possibles if invoice(lot,16*z)==charge]
                    assert candidates==[v[k]]
                    learned[k]=candidates[0]
                regret+=16*(actual-min(6,*v))
        scores.append([w.cash,regret,w.minimum])
    return dict(regular_only_mean_cash=sum(v[0] for v in scores)/16,mean_excess_work=sum(v[1] for v in scores)/16,min_cash=min(v[2] for v in scores))
rows=json.loads((root/'field-results.json').read_text())
alternatives={k:evaluate(k,mutate=True) for k in ['burden','hybrid']}
schedules=[tuple(s) for s in product(('burden','cash','external','hybrid'),repeat=3)]
# Period payoffs are additive; use the already exercised scalar branches.
# Isolate shared productive/installation returns by evaluating all-cash as base.
def adjustment(g,a):
    s=parameters(g)-1
    public= s-4 if a in ('burden','cash') else s
    cost=int(a in ('external','hybrid'))
    bonus=2*int(a=='cash')
    return public-cost+bonus
def premium(seq):return sum(adjustment(g,a)-adjustment(g,'cash') for g,a in enumerate(seq,1))
best=max(map(premium,schedules))
winners=[s for s in schedules if premium(s)==best]
sample=evaluate(('external','hybrid','external'),copy=True)
assert sample['terminal']==rows['cash']['terminal']+9+best
out=dict(best_schedules=winners,selected_mixed=sample,mutation=alternatives,outage=evaluate('external',bulk_blocks=0),
         production_control=production_learning(),refusal_capital=560)
(root/'strategy.json').write_text(json.dumps(out,indent=2))
