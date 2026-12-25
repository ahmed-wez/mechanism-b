"""Exact finite-horizon pricing of learning from faults and from competing live jobs."""
from fractions import Fraction as F
import json

def later(n):
    # Values in each known world, the two-world prior, and misses under the
    # profit optimum (choose guaranteed delivery on cash ties).
    low=high=unknown=F(0)
    missed=F(0)
    log=[]
    for stage in range(1,n+1):
        separate=F(1)+(low+high)/2
        pool=2+unknown
        if separate>pool: unknown,missed=separate,F(1,2)
        else: unknown=pool
        low+=2
        high+=3
        log.append(str((low+high)/2-unknown))
    return (low+high)/2,unknown,missed,log

def trial(guarded,n,sites=0,fee=F(1,4),contact=F(1,128)):
    informed,blind,unknown_loss,_=later(n)
    information=informed-blind
    rate=F(1,16)
    # A lookup may be declined or stopped at any unopened source.
    extra=F(0)
    tries=0
    for _ in range(sites):
        updated=rate*(information-fee)+(1-rate)*extra-contact
        if updated<=extra:break
        extra=updated
        tries+=1
    failure=F(1,8) if guarded else F(1,2)
    available=failure/2
    # After a timely fault, offering one guarantees immediate recovery but
    # yields no type evidence. Offering zero lets only the high type help.
    pool=blind+extra            # response earns 1, costs 1
    diagnose=F(1,2)+informed
    assert diagnose>pool
    total=(1-failure)+blind+extra+available*(diagnose-(blind+extra))
    if guarded:total-=F(3,16)
    miss0=failure*F(3,4)
    remaining=(1-available)*(1-rate)**tries
    return dict(net=total,initial_misses=miss0,downstream_misses=remaining*unknown_loss,
                searches_allowed=tries,info_when_local_absent=information-extra)

if __name__=='__main__':
    rows={}
    for n,k in ((0,0),(1,0),(2,0),(6,0),(6,25),(6,34),(6,35)):
        cases=[trial(g,n,k) for g in (False,True)]
        rows[f'{n} downstream / {k} sources']={
            'guard_minus_ordinary':str(cases[1]['net']-cases[0]['net']),
            'actions':[dict(net=float(r['net']),initial_misses=float(r['initial_misses']),
                            downstream_misses=float(r['downstream_misses']),
                            lookup_cap=r['searches_allowed']) for r in cases]}
    assert trial(True,6)['net']-trial(False,6)['net']==-F(3,16)
    assert trial(True,6,34)['net']<trial(False,6,34)['net']
    assert trial(True,6,35)['net']>trial(False,6,35)['net']
    print(json.dumps(dict(information_by_horizon=later(6)[3],comparisons=rows),indent=2))
