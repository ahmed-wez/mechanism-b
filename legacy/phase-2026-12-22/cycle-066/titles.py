"""Exact dispatch and investment with reservation rights traveling to the final user."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-065'))
from inquiry import instrument
loss=(F(1,4),F(2))
trial=F(1,8)
contact=F(1,16)
setup=F(1,8)
# A physical release on surrender expires before the final holder is replaced.
# Research probes are nondestructive. Neither leaves a signal at the real site.
def actions(mode,p):
    yield 'skip',(0,0,0,0)
    # Expected private cash, final-holder net, uncompensated worse-off cases, completed sales.
    odds=(p,1-p)
    if mode in ('open','unpriced inquiry'):
        for q in odds:
            yield 'produce',(2*q-F(5,4),-q*sum(loss)/2,q,q)
    if mode in ('standing','fresh'):
        # Holder-set limit or fresh tender, payable on completed sale.
        for offer in loss:
            accept=F(sum(x<=offer for x in loss),2)
            for q in odds:
                if mode=='fresh':
                    # Addressed inspection before production: valid physical tender
                    # identifies location and authorizes sale. Silence includes refusal.
                    completed=q*accept
                    cash=completed*(F(3,4)-offer)-contact
                else:
                    # Preloaded release is redeemed only after production is sunk.
                    completed=q*accept
                    cash=(2-offer)*completed-F(5,4)
                net=sum((offer-x) for x in loss if x<=offer)*q/2
                harmed=0
                yield 'offer '+str(offer),(cash,net,harmed,completed)
    if mode in ('unpriced inquiry','fresh'):
        # Inert site survey available to all at the same price, truthful location
        # returned even if the current beneficiary refuses to surrender. No private value report.
        # A correct yes/no on either of two destinations identifies the destination.
        if mode=='unpriced inquiry':
            yield 'locate and dispatch',(F(3,4)-contact,-sum(loss)/2,1,1)
        else:
            # After location known, current-holder surrender can be requested once.
            yield 'locate then negotiate',((F(3,4)-loss[0])/2-2*contact,0,0,F(1,2))
    if mode=='fresh':
        # Query second destination if first is silent. Only one valid tender exists;
        # silence can also mean a high-value holder. Do not pay if first tendered.
        for q in odds:
            yield 'seek both',((F(3,4)-loss[0])/2-contact*(2-q/2),0,0,F(1,2))

def policies(mode):
    @lru_cache(None)
    def solve(history,left):
        _,_,_,laws=instrument(history)
        cash=net=harm=sales=F(0)
        for h,j in product(range(4),range(2)):
            p=sum(z for c,z in enumerate(laws[h]) if c&(1<<j))
            opts=list(actions(mode,p))
            _,row=max(opts,key=lambda opt:(opt[1][0],-opt[1][2],opt[1][0]))
            a,b,c,d=row
            cash+=F(a)/2;net+=F(b)/2;harm+=F(c)/2;sales+=F(d)/2
        best=(cash,net,harm,sales,F(0))
        for h in range(4) if left else ():
            vals=[-trial,F(0),F(0),F(0),F(1)]
            for c,p in enumerate(laws[h]):
                child=solve(tuple(sorted(history+((h,c),))),left-1)
                for i,val in enumerate(child):vals[i]+=p*val
            if vals[0]>best[0]:best=tuple(vals)
        return best
    return solve((),3)

def main():
    rows=[]
    for mode in ('open','standing','unpriced inquiry','fresh'):
        cash,net,harm,sales,n=policies(mode)
        overhead=setup if mode in ('fresh','standing') else 0
        rows.append(dict(mode=mode,operation=str(cash-overhead),recipient=str(net),worse=str(harm),sales=str(sales),trials=str(n)))
    return rows
if __name__=='__main__': print(json.dumps(main(),indent=2))
