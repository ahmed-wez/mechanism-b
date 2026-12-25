"""Optional walk-up claim and the option to replace the user's job after sale."""
from fractions import Fraction as F
import json
def run(margin,replacement):
    prior=F(1,2);sale=F(3,4);opening=F(1,16)
    effort=F(1);loss=F(2);malice=F(1,8)
    assert sale+malice<effort<loss
    rows={
      'always retain':(prior*margin,0),
      'sell, replace when privately profitable':(sale+prior*max(0,margin-replacement),
                                                 prior if margin<replacement else 0),
      'walk-up veto':(prior*margin+(1-prior)*sale-opening,0),
      # Cash fee goes to founder instead of consuming effort. Correct claim when affordable.
      'posted one-unit veto price':(prior*(margin+1)+(1-prior)*sale-opening,0)}
    return dict(margin=str(margin),replacement=str(replacement),outcomes={k:[str(x) for x in v] for k,v in rows.items()})
if __name__=='__main__':print(json.dumps([run(F(1),v) for v in (F(1,4),F(2))]+[run(F(0),F(2))],indent=2))
