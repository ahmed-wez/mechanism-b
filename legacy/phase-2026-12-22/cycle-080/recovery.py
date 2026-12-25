"""An inherited diagnostic qualification and a matched monetary-return experiment."""
from fractions import Fraction as F
from itertools import product
import json

def read(sensor,good,fault,phase,loaded):
    return bool(loaded) ^ (sensor!=good and phase==fault)

def qualify(good,fault):
    # Balanced routine orders yield equal marginal counts. On commissioning
    # scraps, the researcher can take a second reading before opening the packet.
    probes=opens=0
    for phase in range(4):
        loaded=(phase+1)%2
        observations=[read(i,good,fault,phase,loaded) for i in range(2)]
        probes+=2
        if observations[0]!=observations[1]:
            opens+=1
            return observations.index(bool(loaded)),probes,opens
    raise AssertionError('candidate family refuted')

def orders(good,fault,sensor,remaining,refund,rule='positive'):
    extra=family=buyer=returns=F(0);alpha=F(1,2);attempt_cost=F(1,2)
    for phase,loaded in product(range(4),(0,1)):
        signal=read(sensor,good,fault,phase,loaded)
        attempt={'positive':signal,'all':True,'none':False,'negative':not signal}[rule]
        if not attempt:continue
        keep=(remaining*loaded>alpha) if refund else True
        service=(1 if keep else 1-remaining)*loaded
        price=alpha*keep
        extra+=(service-attempt_cost)/8
        family+=(price-alpha*attempt_cost)/8
        buyer+=(service-price-(1-alpha)*attempt_cost)/8
        returns+=F(not keep,8)
    assert family+buyer==extra
    return (extra,family,buyer,returns)
def run():
    physical=0;read_total=0;results={}
    for good,fault in product(range(2),range(4)):
        found,probes,n=qualify(good,fault)
        assert found==good and n==1
        physical+=n;read_total+=probes
        for name,remaining,refund in [('ordinary',F(3,4),False),('returnable',F(3,4),True),
                                      ('mostly_consumed',F(1,4),True)]:
            old=orders(good,fault,1-good,remaining,refund)
            new=orders(good,fault,found,remaining,refund)
            direct=[orders(good,fault,found,remaining,refund,rule) for rule in ('none','all')]
            row=dict(old=list(map(str,old)),qualified=list(map(str,new)),
                     no_trial=list(map(str,direct[0])),try_all=list(map(str,direct[1])))
            if name in results:assert results[name]==row
            results[name]=row
    return dict(worlds=8,mean_probe_count=str(F(read_total,8)),mean_openings=str(F(physical,8)),results=results)
if __name__=='__main__':print(json.dumps(run(),indent=2))
