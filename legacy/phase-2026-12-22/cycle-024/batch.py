"""Price the discovered workshop procedures and the worst payable branch."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
training=json.loads((ROOT.parent/'cycle-021/acquisition.json').read_text())
batch=32
q=F(1,16)
V,g,c,k,L=24,2,1,40,1
wages=(27,6)
facility=1
cost=k+sum(wages)
n=batch*len(training)
learned=sum(x['warm']['effort'] for x in training)
rebuilt=sum(x['cold']['effort'] for x in training)
def upper(n):
    slope=F(V,2)+g-F(k*L,4)
    return max(F(V*c,2*g),slope*F(c,g)-c,slope*n-c)
def closed(n,acquisition):
    return n*(F(V,2)-facility-q*cost)-acquisition
def liquidity():
    # Prepay every possible liability. All receipts withheld until all
    # institutions have finished research and chambers have been assigned.
    initial=learned+n*(facility+cost)
    for realized in (0,n//2,n):
        stock=initial
        for stage in training:
            stock-=stage['warm']['effort']
            assert stock>=0
        stock-=facility*n
        stock-=cost*realized
        assert stock>=0
        buyer=V*n
        stock+=buyer
        yield dict(realized=realized,minimum=stock-buyer,closing=stock,buyer_closing=0)
def check_consent():
    # Verify the report's value after actual personal costs and nuisance;
    # remuneration is fixed conditional on the draw, regardless of the report.
    minimum=100
    for s,kappa,b,u0,u1 in product(range(2),(-8,8),(-8,8),(-4,4),(-4,4)):
        utilities=[]
        for msg in (0,1):
            net=F(0)
            for route in (0,1):
                physical=1+4*(route!=s)
                disutility=kappa+b*(route==0)+(u0,u1)[route]+physical*(msg==route)
                assert wages[0]>disutility
                net+=q*F(wages[0]-disutility,2)
            utilities.append(net)
        assert utilities[s]-utilities[1-s]==2*q
        minimum=min(minimum,utilities[s])
    return minimum
if __name__=='__main__':
    result=dict(sources=n,setup_warm=learned,setup_reset=rebuilt,
                open_increment_upper=str(upper(n)),closed_increment=str(closed(n,learned)),
                reconstructed_increment=str(closed(n,rebuilt)),minimum_lead=str(closed(n,learned)-upper(n)),
                initial=learned+n*(facility+cost),worst_paths=list(liquidity()),
                minimum_source_surplus=str(check_consent()),pilot_labor=str(3*n*q),
                setup_break_even_sources=next(j for j in range(1,500) if closed(j,learned)>upper(j)))
    assert result['minimum_lead']=='65' and result['setup_break_even_sources']==70
    (ROOT/'batch.json').write_text(json.dumps(result,indent=2))
    print(result)
