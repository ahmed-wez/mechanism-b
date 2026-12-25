"""Independent cost and liquidity checks for one allocated order per epoch."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json


def hidden_installation(m,k,g,denominator):
    if m==1:return k
    best=None
    for numerators in product(range(denominator+1),repeat=m-1):
        probs=[F(i,denominator) for i in numerators]
        bonus=max(g*(1-p) for p in probs)
        total=k*(1+sum(probs))+bonus
        best=total if best is None else min(best,total)
    return best


def outcomes(tests, safe, test_cost, tip, fallback):
    survive=F(1)
    law={}
    for j in range(1,tests+1):
        law[j*test_cost+tip]=survive*safe
        survive*=1-safe
    cost=tests*test_cost+fallback
    law[cost]=law.get(cost,0)+survive
    assert sum(law.values())==1
    return law


def underwriting(reserve, dividend, law, epochs):
    # Cash pledged after the first completed order cannot prepay that order.
    # Require enough reserve for the worst outcome before starting each case.
    active={reserve:F(1)}
    stopped=F(0)
    completed=F(0)
    for _ in range(epochs):
        fresh={}
        for stock,prob in active.items():
            if stock<max(law):
                stopped+=prob
                continue
            completed+=prob
            for cost,mass in law.items():
                after=stock-cost+dividend
                fresh[after]=fresh.get(after,0)+prob*mass
        active=fresh
    assert sum(active.values())+stopped==1
    return dict(probability_could_not_start=float(stopped),expected_orders=float(completed))


if __name__=='__main__':
    grid={}
    for m in range(1,6):
        for g in (F(1),F(3),F(6)):
            k=F(2)
            best=hidden_installation(m,k,g,6)
            assert best==min(m*k,k+g)
            grid[f'{m}/{g}']=str(best)
    # Executable strict contracts use a quarter-unit tip at tied destinations.
    law=outcomes(2,F(1,2),F(1,2),F(1,4),F(21,4))
    expected=sum(c*p for c,p in law.items())
    records={str(stock):underwriting(stock,F(4),law,20) for stock in (F(25,4),F(10),F(16))}
    print(json.dumps(dict(grid=grid,cost_probabilities={str(c):str(p) for c,p in law.items()},
                          expected_cost=str(expected),cash_to_start=str(max(law)),twenty_orders=records),indent=2))
