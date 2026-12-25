"""Optimal adaptive experimentation on previously unknown kinship routing."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import json
root=Path(__file__).resolve().parent
def planner(h,can_probe=True,horizon=64):
    @lru_cache(None)
    def best(t,S,j):
        if t==0:return (F(0),F(0),F(0))
        def future(next_s):
            return tuple(sum(best(t-1,next_s,k)[i] for k in range(4))/4 for i in range(3))
        # tuple: incremental reward, downstream excess, trials. Tie to less harm.
        choices=[future(S)]
        p=F(int(j in S),len(S))
        yes=(j,);no=tuple(i for i in S if i!=j)
        after=[(p,yes),(1-p,no)]
        value=tuple(sum(q*future(s)[i] for q,s in after if q) for i in range(3))
        choices.append((2-(1-p)*h+value[0],h-2+value[1],value[2]))
        # Paid inert tracer at any mapped port; recurse at same date after it
        # splits hypotheses. A probe with no possible information is excluded.
        if can_probe and len(S)>1:
            for k in S:
                split=[(F(1,len(S)),(k,)),(1-F(1,len(S)),tuple(i for i in S if i!=k))]
                vs=tuple(sum(q*best(t,s,j)[i] for q,s in split) for i in range(3))
                choices.append((vs[0]-2,vs[1],vs[2]+1))
        return max(choices,key=lambda z:(z[0],-z[1],-z[2]))
    return [sum(best(horizon,tuple(range(4)),k)[i] for k in range(4))/4 for i in range(3)]
def claim_game(h,late):
    # Initially owns 3 of 4 fixed-capacity cells, 12 gross units/cell.
    # Competitive marginal buyer values a sold share at actual anticipated
    # output. Fourth owner will sell at its no-trade expected output.
    data=[]
    no_trade_omit=2>F(3,4)*h if late else True
    ask=12-F(int(no_trade_omit)*h,4)
    for k in range(5):
        if late:
            omitted=F(int(2>F(k,4)*h)); own_loss=omitted*F(k*h,4);sold_loss=omitted*F(h,4)
        else:
            omitted=F(4-k,4);own_loss=0;sold_loss=F(h,4)
        sale=(3-k)*(12-sold_loss) if k<=3 else -ask
        payoff=12*k-own_loss+sale+2*omitted
        data.append(dict(hold=k,value=str(payoff),excess=str(omitted*(h-2))))
    return data
if __name__=='__main__':
    out={}
    for h in (5,6,10):
        with_probe=planner(h);without=planner(h,False)
        out[h]=dict(optimal=[str(x) for x in with_probe], decimals=list(map(float,with_probe)),
                    field_only=list(map(float,without)),early_claims=claim_game(h,False),late_claims=claim_game(h,True))
    (root/'assortment.json').write_text(json.dumps(out,indent=2))
    for h,v in out.items():print(h,v['decimals'],v['field_only'],v['early_claims'],v['late_claims'])
