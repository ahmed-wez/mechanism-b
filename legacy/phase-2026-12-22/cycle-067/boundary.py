"""Find the exact private complement margin above which every optimum preserves service."""
from fractions import Fraction as F
from dispatch import planner
import json
ids=tuple(range(6))
def boundary(spot):
    safe=planner(F(0),True,spot=spot)(ids)[0]
    margin=F(0);steps=[]
    while True:
        value,loss,_,first,tests=planner(margin,spot=spot,adverse_tie=True)(ids)
        steps.append(dict(margin=str(margin),cash=str(value),loss=str(loss),trials=str(tests),first=first))
        if value==safe:break
        assert value>safe and loss>0
        margin+=(value-safe)/loss
    assert loss>0
    return dict(spot=str(spot),protected=str(safe),boundary=str(margin),steps=steps)
if __name__=='__main__':print(json.dumps([boundary(s) for s in (F(0),F(1,2))],indent=2))
