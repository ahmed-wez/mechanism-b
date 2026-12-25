"""Compare mandatory decoding, economic deviations, order-specific tests and recipient control."""
from collections import Counter
from itertools import combinations
from fractions import Fraction as F
import json
from investigation import loads, reading, choose_meter, differences, run
def missing(target,actual):
    return sum((Counter(target)-Counter(actual)).values())
def press_cost(actual,pair):
    return len(actual)-int(not (Counter(pair)-Counter(actual)))
def study(n,old,shape,cap):
    requests=loads(n); candidates=tuple((m,cap) for m in range(1,16))
    coll=differences(requests,old)
    gain=[];ties=[];choice=[];private_harm=0
    for x in requests:
        alternatives=[y for y in requests if y!=x and reading(x,old)==reading(y,old)]
        gain.extend((x,y) for y in alternatives if press_cost(y,shape)<press_cost(x,shape))
        ties.extend((x,y) for y in alternatives if press_cost(y,shape)==press_cost(x,shape))
        fav=min([x]+alternatives,key=lambda y:(press_cost(y,shape),-missing(x,y)))
        private_harm+=missing(x,fav)
        choice.append(choose_meter([(x,y) for y in alternatives],candidates))
    all_outputs=[y for k in range(n+1) for y in loads(k)]
    gate=max(F(press_cost(x,shape)-press_cost(y,shape),missing(x,y))
             for x in requests for y in all_outputs if missing(x,y))
    return dict(requests=len(requests),profitable=gain,indifferent=len(ties),
        capital_for_gains=choose_meter(gain,candidates),capital_all=choose_meter(coll,candidates),
        live_checks_hist=dict(Counter(map(len,choice))),lost_or_excess_on_old=str(F(private_harm,len(requests))),
        recipient_unit_price_threshold=str(gate),fresh_design=choose_meter(list(combinations(requests,2)),candidates))
if __name__=='__main__':
    qualified=run()['final']
    print(json.dumps({n:study(n,qualified[:n],(1,2),n) for n in [2,3]},indent=2))
