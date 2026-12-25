"""Value a truthful witness against direct reservation alternatives, not just abstention."""
import json
from fractions import Fraction as F
from stock import outcomes
fees=(F(59,100),F(3,5))
def options(limit):
    arms={'decline':(F(0),F(0))}
    for r in range(limit+1):
        vs=[outcomes(r,'high_evidence',f) for f in fees]
        # A public premium usable without type information; both sellers can refuse.
        fee=max([F(0)]+[outcomes(0,'fixed',f)['rent']-v['rent'] for f,v in zip(fees,vs)])
        arms[f'reserve_{r}']=tuple(F(15,32)-v['loss']-fee for v in vs)
    return arms
def study(limit):
    arms=options(limit)
    best=max(arms,key=lambda a:sum(arms[a]))
    known=[max(arms,key=lambda a:arms[a][i]) for i in range(2)]
    worth=(sum(arms[a][i] for i,a in enumerate(known))-sum(arms[best]))/2
    return dict(limit=limit,best_blind=best,best_known=known,maximum_witness_price=str(worth),
                blind_value=str(sum(arms[best])/2))
if __name__=='__main__':print(json.dumps([study(i) for i in (0,1,5,15)],indent=2))
