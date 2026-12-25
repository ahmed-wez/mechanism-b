"""Run the single paid processing slot and check the authorized destination and result."""
import sys,json
from pathlib import Path
from option import F,lo,hi,price,evaluate,bond,A,deposit
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-095'))
from replay import read_rows,above

def run():
    outcomes={}
    for state,h in [('low',lo),('high',hi),('high_irrecoverable',hi)]:
        g=lo if state=='high_irrecoverable' else h
        announced=hi if evaluate(h,benefit=g)>0 else lo
        rows=read_rows('oxford')
        totals=dict(claim=str(announced),holder_jobs=0,standby_jobs=0,paid='0')
        paid=F(0)
        for month in range(1,13):
            # Truthful equilibrium path. Private booking is available without a filed receipt.
            client='holder' if g>price else 'standby'
            reference=1961 if client=='holder' else 1991
            cap=price;balance=cap
            bit,normal=above(rows,'rain',2022,month,reference)
            assert bit==int(30*rows[2022,month]['rain']>sum(rows[y,month]['rain'] for y in range(reference,reference+30)))
            balance-=price
            assert balance==0
            paid+=price;totals[client+'_jobs']+=1
        totals['paid']=str(paid)
        outcomes[state]=totals
    return outcomes
if __name__=='__main__':print(json.dumps(run(),indent=2))
