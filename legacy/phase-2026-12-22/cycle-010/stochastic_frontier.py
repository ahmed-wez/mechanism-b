"""Check monotone cash preferences over a two-trial production lottery."""
from itertools import product
from fractions import Fraction as F
from frontier import game, root
import json

def tails(production):
    totals=[production(x,y) for x,y in product((0,1),repeat=2)]
    return [sum(F(n>=threshold,4) for n in totals) for threshold in (1,2)]

if __name__=='__main__':
    h, concentrated, fixed = map(tails,[lambda x,y:x+y,lambda x,y:2*x,lambda x,y:1])
    assert all(any(a>b for a,b in zip(h,other)) for other in [concentrated,fixed])
    assert all((a+b)/2==c for a,b,c in zip(concentrated,fixed,h))
    result=game(list(map(float,h)),[list(map(float,v)) for v in (concentrated,fixed)])
    assert abs(result['margin'])<1e-10
    (root/'stochastic_frontier.json').write_text(json.dumps(result,indent=2))
