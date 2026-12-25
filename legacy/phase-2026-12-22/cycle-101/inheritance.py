"""An identifying paired observation expires when successor dependencies can change."""
from fractions import Fraction as F
import json
from renewal import benefit,setup,learn
def run():
    p=F(1)
    rows=[]
    for generation in range(13):
        gain=p*benefit-setup
        best,act,windows,adopt=learn(6,p)
        rows.append(dict(age=generation,probability_independent=str(p),immediate_install_net=str(gain),
                         optimal_act=act,adaptive_net=str(best)))
        p=p*F(7,8)+(1-p)*F(1,8)
    return dict(first_unprofitable_age=next(r['age'] for r in rows if F(r['immediate_install_net'])<0),
                first_refresh_age=next(r['age'] for r in rows if r['optimal_act'] not in ('install','defer')),
                rows=rows)
if __name__=='__main__': print(json.dumps(run(),indent=2))
