"""Finite-horizon Bellman audit. Money is in eighths, transition weights in quarters."""
from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction as F
import json


@dataclass(frozen=True)
class Mode:
    name: str
    # Branches: probability numerator / 4, instrument and gate cash, founder bonus.
    branches: tuple

    def cash(self, settlement):
        return max(cost+(fee if settlement=='escrow' else max(0,fee-32))
                   for _,cost,fee in self.branches)

    def transitions(self, stock):
        return [(weight,stock+32-cost-fee) for weight,cost,fee in self.branches]


def modes():
    # Sum of state-contingent bonuses = 38 eighths for an expected 19/8.
    early=[Mode(f'early({good}/8,{38-good}/8)',((2,4,good),(2,20,38-good)))
           for good in range(39)]
    late=[Mode('late0',((4,16,26),)),Mode('late1',((2,4,2),(2,20,26))),
          Mode('late2',((2,4,2),(1,8,2),(1,24,26)))]
    return early+late


def audit(settlement,horizon=20):
    all_modes=modes()
    equal=all_modes[27]  # 4+27 = 20+11
    floor=equal.cash(settlement)
    assert all(w>=floor for _,w in equal.transitions(floor))

    @lru_cache(None)
    def best(w,n):
        if n==0:return w,None
        options=[]
        for mode in all_modes:
            if w<mode.cash(settlement):continue
            branches=mode.transitions(w)
            if min(v for _,v in branches)<floor:continue
            score=sum(p*best(v,n-1)[0] for p,v in branches)
            options.append((score,mode.name))
        assert options
        return max(options,key=lambda x:x[0])

    start=best(floor,horizon)
    distribution={floor:1}
    min_stock=floor
    visits={}
    for step in range(horizon):
        later={}
        for w,mass in distribution.items():
            name=best(w,horizon-step)[1]
            mode=next(m for m in all_modes if m.name==name)
            kind=name.split('(')[0]
            visits[kind]=visits.get(kind,F(0))+F(mass,4**step)
            assert w>=mode.cash(settlement)
            for weight,v in mode.transitions(w):
                later[v]=later.get(v,0)+mass*weight
        distribution=later
        min_stock=min(min_stock,min(later))
        assert sum(later.values())==4**(step+1)
    assert sum(k*p for k,p in distribution.items())==start[0]
    assert min_stock>=floor
    return dict(initial_stock=floor/8,min_stock=min_stock/8,first=start[1],
                mean_terminal_cash=float(F(start[0],8*4**horizon)),
                expected_orders_by_mode={k:float(v) for k,v in visits.items()},
                no_late_mode_viable_at_floor=not any(
                    floor>=m.cash(settlement) and min(v for _,v in m.transitions(floor))>=floor
                    for m in all_modes if m.name.startswith('late')))


if __name__=='__main__':
    print(json.dumps({s:audit(s) for s in ('escrow','split')},indent=2))
