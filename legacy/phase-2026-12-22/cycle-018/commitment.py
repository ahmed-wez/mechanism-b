"""Price an irreversible scientific investment before anyone knows demand."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
study=json.loads((ROOT.parent/'cycle-017/stopping.json').read_text())
delays=(1,8)
gain={d:2*d-F(study[f'{d}_False']['total_times_six'],6) for d in delays}
def contract(owner,prepay,gate,copy=False):
    # Gate is a physically retained local veto. A separate side installation,
    # if feasible, bypasses it. An exercise creates 2 stock and 4 worker hours.
    paths=[]
    for d in delays:
        stand=d in prepay
        conditional=False
        if copy:
            side=True
        elif gate:
            side=False
        elif owner=='cash':
            side=True
        else:
            # Founder offers the minimum complete research lot if needed.
            conditional=not stand and gain[d]>4
            side=conditional
        study_paid=stand or conditional
        exposed_work=2*d-(gain[d] if study_paid else 0)+4*side
        paths.append((side,study_paid,exposed_work))
    # Builder can refuse. It is risk-neutral over wage less two units
    # installation labor and four per exercise. Add epsilon for strict consent.
    wage=2+4*F(sum(side for side,_,_ in paths),2)
    balances=[]
    for side,paid,work in paths:
        wallet=F(12);wallet-=wage+int(copy)
        # One stock held until demand is known for any standing purchase.
        reserve=int(bool(prepay))
        wallet-=reserve
        assert wallet>=0
        wallet+=reserve-int(paid)
        assert wallet>=0
        wallet+=6+2*side
        balances.append(wallet)
    return dict(wage=str(wage),profit=str(sum(balances)/2-12),
                expected_extra_hours=str(2+sum(p[2] for p in paths)/2),
                side=[bool(p[0]) for p in paths],studies=[bool(p[1]) for p in paths])
if __name__=='__main__':
    rows={}
    for owner in ('H','external_H','cash','hybrid_H'):
        for enabled in product((False,True),repeat=2):
            prepay=tuple(d for d,flag in zip(delays,enabled) if flag)
            for gate,copy in product((False,True),repeat=2):
                rows[str((owner,prepay,gate,copy))]=contract(owner,prepay,gate,copy)
    for state in ((),(8,),(1,8)):
        assert contract('H',state,False)==contract('external_H',state,False)
    assert contract('H',(),False)['profit']=='5/2'
    assert contract('cash',(),False)['profit']=='2'
    assert contract('H',(8,),False)['profit']=='7/2'
    assert max(F(v['profit']) for v in rows.values())==4
    (ROOT/'commitment.json').write_text(json.dumps(dict(gains={d:str(v) for d,v in gain.items()},
                  portfolios=rows),indent=2))
    for x in [('H',(),False),('cash',(),False),('H',(8,),False),('cash',(),True)]:
        print(x,contract(*x))
