"""Apply the saved rule to a different production decision after one advance order."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
from diagnostic import test
from founder import probs

def run():
    rule=json.loads(Path(__file__).with_name('validation.json').read_text())['minimum_restricted_readout'][0]['table']
    rows=[]
    for demand in (1,2):
        residual=demand-1
        _,_,_,near=test(121,residual)
        # Initial capital 20. Pay for base plant and advance production before settlement.
        low=high=F(0)
        for state,p in probs.items():
            receipts=[]
            for extra,upgrade,_,jobs,_,_ in near[state]:
                forecast=rule[str((extra,upgrade,jobs))]
                assert forecast==state[0]
                offers=8*(1-forecast)
                cash=F(20)-2-3
                cash+=F(7,2)
                cash-=extra
                assert cash>=0
                cash+=F(121,64)*extra+F(jobs,2)
                cash-=F(3,2)*offers
                assert cash>=0
                cash+=3*offers*(1-state[0])
                receipts.append(cash-20+2) # incremental relative to the common two-slot cost
            low+=p*min(receipts)
            high+=p*max(receipts)
        rows.append(dict(initial_orders=demand,private_increment_range=[str(low),str(high)],
                         expected_filled_followup_orders='2',expected_missed_urgent='0'))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2))
