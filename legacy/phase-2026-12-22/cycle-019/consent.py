"""Compute offers using ex-ante reservation hours, then settle before use."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
study=json.loads((ROOT.parent/'cycle-017/stopping.json').read_text())
def compute(d,liquidity,pledge=0):
    rows=study[f'{d}_False']['rows']
    gross=F(2*d)-F(sum(4*d*error for _,error,_ in rows),len(rows))
    pilot=F(sum(labor for labor,_,_ in rows),len(rows))
    # A separate supplier incurs 1 stock in setup. Researchers can contract
    # for a fixed shift before learning type; no contingent hourly reward to
    # the investigator whose choice is used as evidence.
    direct=pilot+1
    budget=min(gross,F(liquidity)+pledge)
    options={}
    for side in (False,True):
        # Builder must consent again before ANY side operation. It has no
        # private stake in future study and requires 4. Founder earns 2 later.
        builder_comp=4*side
        later_revenue=2*side
        # Founder has two stock to advance against its own side output.
        cost=direct+builder_comp-later_revenue
        options['bundle' if side else 'direct']=dict(cost=str(cost),possible=cost<=budget,
                                                    remaining=str(gross-cost),work=str(pilot+builder_comp))
    return dict(gross=str(gross),pilot=str(pilot),options=options)
def settle(side,initial,receivable=0):
    # Distinct parties pre-fund all work. The bridge is backed by a separate
    # certain receivable, due at the end, unrelated to scientific success.
    w=dict(cohort=F(initial),lender=F(receivable),debtor=F(receivable),
           founder=F(2),builder=F(0),crew=F(0),equipment=F(0),customer=F(2))
    def move(a,b,n):
        assert w[a]>=n
        w[a]-=n
        w[b]+=n
    move('lender','cohort',receivable)
    if side:
        move('founder','builder',2)
        move('cohort','builder',2)
    move('cohort','crew',F(47,6))
    move('cohort','equipment',1)
    if side:move('customer','founder',2)
    move('debtor','lender',receivable)
    return {p:str(v) for p,v in w.items()}

if __name__=='__main__':
    out={str((d,L)):compute(d,L) for d,L in product((1,8),(1,8,9,16))}
    exp=compute(8,1,F(8))
    assert exp['options']['direct']['possible'] and not exp['options']['bundle']['possible']
    for x in out.values():assert not x['options']['bundle']['possible'] or x['options']['direct']['possible']
    (ROOT/'consent.json').write_text(json.dumps(dict(offers=out,bridge_loan=exp,ledgers=[settle(False,9),settle(True,11),settle(False,1,8)]),indent=2))
    print(out[str((8,9))],exp)
