"""Exact interim utility allowing refusal after observing the offered payment."""
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import json

root = Path(__file__).resolve().parent


def utility(n, a, cost, report):
    # T is the sum of n-1 other independent U[0,1] costs. For T <= a
    # its density is T**(n-2)/(n-2)!, as a <= 1.
    intercept = (n-1)*report + 2*a - (n+1)*cost
    cutoff = max(F(0), min(a-report, intercept))
    return (intercept*cutoff**(n-1)/(n-1) - cutoff**n/n)/((n+1)*factorial(n-2))


def check(n, a):
    values = [F(i,32) for i in range(33)]
    for cost in values:
        truthful = utility(n,a,cost,cost)
        assert truthful == max(F(0),a-cost)**n/factorial(n)
        for report in values:
            assert utility(n,a,cost,report) <= truthful
    # Exact deterministic profiles, including nearly binding consent.
    for total in values:
        if total > a:
            continue
        for costs in ([total]+[F(0)]*(n-1), [total/n]*n):
            payments = [(n*c+2*a-total)/(n+1) for c in costs]
            assert all(p>=c for p,c in zip(payments,costs))
            assert sum(payments)==2*n*a/(n+1)
    return {"interim_comparisons":len(values)**2,
            "completion_probability":str(a**n/factorial(n)),
            "dominant_strategy_reserve":str(n*a),
            "independent_private_cost_reserve":str(2*n*a/(n+1))}


if __name__ == "__main__":
    result = {f"{n}:{a}":check(n,a) for n in (2,3,6,10) for a in (F(1,2),F(1))}
    (root/"custody.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["6:1"])
