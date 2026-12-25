"""Protection with an opt-out route. Compute the least truthful utilities and required subsidy."""
from pathlib import Path
import sys,json
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-100'))
from menu import technology
from commission import values,cost,H

def mean(a):return sum(a,F(0))/len(a)
def table(m):
    base=[technology(v,H,cost) for v in values]
    adjust=[technology(v-m,H,cost) for v in values]
    outside=[p[0] for p in base]
    q=[p[1] for p in adjust]
    upper=[p[0]+m*b[1] for p,b in zip(adjust,base)]
    # Longest path on report deviations: U_i >= U_j + (v_i - v_j) q_j.
    u=outside[:]
    for _ in values:
        u=[max([u[i]]+[u[j]+(v-values[j])*q[j] for j in range(len(values))]) for i,v in enumerate(values)]
    assert all(u[i]>=u[j]+(v-values[j])*q[j] for i,v in enumerate(values) for j in range(len(values)))
    gaps=[a-b for a,b in zip(u,upper)]
    assert all(a>=b for a,b in zip(upper,outside))
    endpoint=outside[-1]-sum((values[i]-values[i-1])*q[i] for i in range(1,len(values)))-upper[0]
    return dict(loss=str(m),public_type_gains=str(mean([a-b for a,b in zip(upper,outside)])),
                endpoint_shortfall=str(endpoint),largest_required_subsidy=str(max(map(lambda z:max(0,z),gaps))),
                average_if_no_crossfunding=str(mean([max(F(0),z) for z in gaps])),
                average_signed_deficit=str(mean(gaps)),quantities=list(map(str,q)))
if __name__=='__main__':print(json.dumps([table(x) for x in (F(0),F(1,32),F(1,16),F(1,8),F(1,4))],indent=2))
