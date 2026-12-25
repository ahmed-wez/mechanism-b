"""Productive handoffs in a synthetic ledger; no production funds at risk."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

K=4
weights=(8,2,2,2,2)  # caps 0..3 and renewable, respectively

class Books:
    def __init__(self,kind,cap=0):
        self.kind=kind
        self.cap=self.remaining=cap

    def settle(self,issued,changed,entrant=0):
        # Each unit is one completed job. An entrant advance is repayable.
        if not changed or self.kind=='vested':
            earned=issued
        elif self.kind=='window':
            earned=min(issued,self.cap)
        else:
            earned=min(issued,self.remaining)
            self.remaining-=earned
        paid=earned+min(entrant,issued-earned)
        return dict(jobs=issued,gross_receipts=paid,entrant_claim=paid-earned,net=earned)

def train():
    # Identify a renewable payer against a stable cap <=3. A failing
    # response also identifies the cap. Choose tests by gross work, not P&L.
    @lru_cache(None)
    def plan(lo):
        if lo==K:return F(0),()
        options=[]
        for count in range(lo+1,K+1):
            rest,seq=plan(count)
            p=F(sum(weights[count:]),sum(weights[lo:]))
            options.append((count+F(1,4)+p*rest,(count,)+seq))
        return min(options)
    return plan(0)

def run_plan(book,plan):
    trials=[]
    for count in plan:
        r=book.settle(count,True)
        trials.append(r)
        if r['net']<count:
            return dict(renewable=False,cap=r['net'],trials=trials)
    return dict(renewable=True,cap=None,trials=trials)

def main():
    cost,seq=train()
    method=Path(__file__).with_name('method.json')
    method.write_text(json.dumps(dict(on_full=seq,stop_on_short=True,
                                validity='stable per-window cap at most three, or vested'))+'\n')
    compiled=json.loads(method.read_text())
    runs=[]
    for cap in range(5):
        b=Books('vested' if cap==4 else 'window',cap)
        r=run_plan(b,compiled['on_full'])
        assert r['renewable']==(cap==4)
        if cap<4: assert r['cap']==cap
        # A distinct successor decision: divide the next four due jobs
        # into two synchronized books, with one payer behind both books.
        quotas=(2,2) if cap==4 else (min(r['cap'],2),max(0,r['cap']-2))
        outcome=b.settle(sum(quotas),True)
        duplicated=4 if cap==4 else 2*min(r['cap'],2)
        blind=b.settle(duplicated,True)
        assert outcome['net']==sum(quotas)
        r.update(quota=quotas,protected_paid=outcome['net'],
                 copy_shortfall=duplicated-blind['net'])
        runs.append(r)
    # Admissible alternative source: stock depletes across windows.
    limited=Books('stock',3)
    bad=run_plan(limited,seq)
    next_payment=limited.settle(bad['cap'],True)['net']
    funded=Books('window',0).settle(4,True,entrant=4)
    # Any monotonically increasing passing-path schedule ending at four
    # is exhaustively comparable under uniform trial cost and this prior.
    for n in range(4):
        for prefix in combinations(range(1,4),n):
            sched=prefix+(4,)
            total=sum(w*sum(z['jobs']+F(1,4) for z in
                      run_plan(Books('vested' if c==4 else 'window',c),sched)['trials'])
                      for c,w in enumerate(weights))/sum(weights)
            assert total>=cost
    return dict(expected_gross_work=str(cost),schedule=seq,prior_counts=weights,runs=runs,
                deposit_control=funded,outside_model=dict(assay=bad,next_paid=next_payment))

if __name__=='__main__':print(json.dumps(main(),indent=2))
