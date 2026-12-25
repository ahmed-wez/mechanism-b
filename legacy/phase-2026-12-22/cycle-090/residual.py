"""Stress reservations against any additional information reaching the remaining stock owner."""
from fractions import Fraction as F
import json
from stock import N,binomial,outcomes

def residual_groups(r,rule):
    if rule=='fixed':
        for k,p in binomial(N-r,F(3,8)):
            yield p,[(k+j,w) for j,w in binomial(N-r-k,F(1,5))]
        return
    for k,p in binomial(N,F(3,8)):
        if rule=='binding_orders':
            mass={}
            for j,w in binomial(N-k,F(1,5)):
                residual=max(0,k+j-r)
                mass[residual]=mass.get(residual,0)+w
            yield p,list(mass.items())
            continue
        h=min(r,k) if rule=='high_evidence' else max(0,r-(N-k))
        yield p,[(k-h+j,w) for j,w in binomial(N-k-(r-h),F(1,5))]
def worst(dist,remaining,fee):
    # Pool high counts with just enough lower counts for the seller to raise the uniform price.
    if not any(3*j>2*remaining+fee and p for j,p in dist):return F(0)
    slack=loss=F(0)
    for j,p in sorted(dist,reverse=True):
        diff=3*j-2*remaining-fee
        assigned=p if diff>=0 else min(p,slack/-diff)
        slack+=assigned*diff; loss+=j*assigned
    assert slack>=0
    return loss
def analyze(fee):
    outside=sum(p*max(0,3*j-2*N-fee) for j,p in binomial(N,F(1,2)))
    rows=[]
    for rule in ['fixed','high_evidence','low_evidence','binding_orders']:
        for r in range(N+1):
            baseline=outcomes(r,rule,fee)
            oracle=sup=F(0)
            for p,dist in residual_groups(r,rule):
                sup+=p*worst(dist,N-r,fee)
                oracle+=p*sum(w*j for j,w in dist if 3*j>2*(N-r)+fee)
            premium=max(F(0),outside-baseline['rent'])
            assert sup>=oracle and sup>=baseline['loss']
            rows.append(dict(rule=rule,r=r,cap_loss=str(baseline['loss']),oracle_loss=str(oracle),
                             supremum_loss=str(sup),premium=str(premium),robust_net=str(F(15,32)-premium-sup)))
    return rows
if __name__=='__main__':print(json.dumps(analyze(F(0)),indent=2))
