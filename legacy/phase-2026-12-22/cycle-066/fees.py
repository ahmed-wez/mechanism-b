"""Allow the current user to buy standstill or tender a sale, with an open fallback."""
from fractions import Fraction as F
from itertools import product
import json
from resale import optimum,install
visit=F(1,16)
def menus():
    for pay,buy in product([None]+[F(i,16) for i in range(33)],repeat=2):
        if pay is None and buy is None:continue
        rows=[]
        for v in (F(1,4),F(2)):
            options=[(-v,F(11,16),1,'silent')]
            if pay is not None:options.append((pay-v-visit,F(3,4)-pay,1,'sell'))
            if buy is not None:options.append((-buy-visit,buy,0,'keep'))
            # Exact indifference: grant the founder its most favorable best response.
            rows.append(max(options))
        n=sum(x[0] for x in rows)*2
        cash=sum(x[1] for x in rows)*2-install
        yield n,cash,pay,buy,rows
def main():
    result=[]
    for cap in (F(15,8),F(2),F(5,2),F(3)):
        top=None
        for n,cash,pay,buy,rows in menus():
            value=4*min(cap,3+n/4)+cash
            if top is None or value>top[0]:top=(value,pay,buy,rows)
        v,p,b,rs=top
        result.append(dict(cap=str(cap),previous_best=optimum(cap)['founder'],cash=str(v),
                           tender=str(p),standstill=str(b),choices=[r[3] for r in rs],
                           service_losses=2*sum(x[2] for x in rs),
                           worse_than_secure=2*sum(x[0]<0 for x in rs)))
    return result
if __name__=='__main__':print(json.dumps(main(),indent=2))
