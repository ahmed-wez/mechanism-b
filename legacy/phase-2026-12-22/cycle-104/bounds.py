"""Pairwise certificate valid for lotteries as well as deterministic allocations."""
import json
from design import types,truth,F,lo,hi,gap,deposit,interval
from elicitation import policy,mean,values
def run():
    rows={}
    for spot in (None,F(3,16),lo):
        def losses(t):
            h,g=types[t]
            bare=h if spot is None else h-max(0,g-spot)
            return (bare,h-g,F(0))
        separation=[]
        for t in ('F','I'):
            spread=[u-v for u,v in zip(losses(t),losses('L'))]
            separation.append(max(spread)-min(spread))
        wedge=min(separation)
        rows[str(spot)]=dict(available_wedge=str(wedge),
          necessary_cases_per_job=str(gap()/wedge) if wedge else None,
          largest_strict_integer_horizon=max(0,(wedge.numerator*gap().denominator-1)//(wedge.denominator*gap().numerator)))
    high_only=mean([policy(v,lo)[0]-(policy(v,hi)[0]+(hi-lo)*policy(v,hi)[1]) for v in values[4:]])
    low_only=mean([policy(v,hi)[0]-(policy(v,lo)[0]+(lo-hi)*policy(v,lo)[1]) for v in values[:4]])
    return dict(bounds=rows,always_high_low_group_regret=str(high_only),always_low_high_group_regret=str(low_only))
if __name__=='__main__':print(json.dumps(run(),indent=2))
