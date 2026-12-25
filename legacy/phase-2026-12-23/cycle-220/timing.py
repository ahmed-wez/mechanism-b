"""Two investigators, one research opportunity each. All calculations rational."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
GRID=[F(i,20) for i in range(21)]
TREAT={'PLOW':(20,35),'LOW':(20,20),'HIGH':(35,35),'PHIGH':(35,20)}
def best(rows):
    val=max(v for _,v in rows)
    return [x for x,v in rows if v==val]

def compute(b,c,first,owner):
    other=1-first
    prizes=((40,c),(b,40))
    # After a credible outside recommendation, the second researcher can discover
    # its favorite and implement it or recommend it to the uninformed first.
    # After a credible tip the second researcher's option depends on its authority.
    base=prizes[first] 
    def incentives(tip):
        fallback=base[other] if tip else 10
        improved=tip==0 or owner==other
        return best([(s,s*(40-fallback)*improved-25*s*s) for s in GRID])
    out=[]
    for miss,tip in product(incentives(0),incentives(1)):
        def branch(found,s):
            default=base if found else (10,10)
            decision=prizes[other] if not found or owner==other else base
            return tuple((1-s)*default[i]+s*decision[i]-(25*s*s if i==other else 0) for i in (0,1))
        good=branch(True,tip)
        bad=branch(False,miss)
        efforts=best([(x,x*good[first]+(1-x)*bad[first]-25*x*x) for x in GRID])
        for x in efforts:
            pay=[x*good[i]+(1-x)*bad[i]-(25*x*x if i==first else 0) for i in (0,1)]
            # If uninformed, deviating to a fabricated tip is evaluated against
            # second's equilibrium reply; if first holds authority it can ignore its
            # own bluff at the end, taking outside or the informed second's advice.
            random=(40+prizes[other][first])/35
            bluff=(tip*prizes[other][first]+(1-tip)*random if owner==other
                   else tip*max(prizes[other][first],10)+(1-tip)*10)
            # If first retains authority and conceals a real tip, it can still
            # privately implement its favorite regardless of the later recommendation.
            hide=40 if owner==first else bad[first]
            assert bad[first]>=bluff and good[first]>=hide
            out.append(dict(effort=x,after_failure=miss,after_tip=tip,
                    principal=pay[0],agent=pay[1],searches=x*tip+(1-x)*miss,
                    both=x*tip,any_information=x+(1-x)*miss))
    return out

def funded_copy():
    # Both instruments use the same payoff and are financed by the principal.
    # A failed first investigation alone justifies the second. One terminal choice.
    cost=F(25)
    y=F(3,5)
    rows=[(x,10+30*(x+(1-x)*y)-cost*x*x-(1-x)*cost*y*y) for x in GRID]
    return max(v for _,v in rows), best(rows)
if __name__=='__main__':
    output={n:{f'{i}/{j}':compute(*p,i,j) for i,j in product((0,1),repeat=2)} for n,p in TREAT.items()}
    output['copy']=funded_copy()
    Path(__file__).with_name('results.json').write_text(json.dumps(output,default=str,indent=2)+'\n')
    for n in TREAT:
        print(n,[(k,[(str(q['principal']),str(q['agent']),str(q['effort']),str(q['after_tip'])) for q in rows]) for k,rows in output[n].items()])
    print(output['copy'])
