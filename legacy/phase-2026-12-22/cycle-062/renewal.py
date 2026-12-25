"""Contact availability, authorized handoffs, and expiry of the last usable record."""
from fractions import Fraction as F
from pathlib import Path
import json
from audit import ledgers

def fixed(L,a,expiry):
    if expiry==0:return F(L,a)
    reset=(1-a)*expiry
    ratio=a/(a+reset)
    return (ratio**(-L)-1)/reset

def verify(L,a,expiry):
    # Independent first-step solution of E_i = 1 + a E_(i+1) +
    # (1-a)[expiry E_0 + (1-expiry) E_i]. Express each E_i as u_i+v_i E_0.
    u=v=F(0)
    for _ in range(L):
        u=(1+a*u)/(a+(1-a)*expiry)
        v=(a*v+(1-a)*expiry)/(a+(1-a)*expiry)
    assert u/(1-v)==fixed(L,a,expiry)

def calendar(h,a,expiry):
    gap=a*h-(1-h)*(1-a)*expiry
    return str(1/gap) if gap>0 else 'infinite'

def spaced(h,a,b,write):
    # Retry each segment from its last durable pointer. Another segment
    # exists with probability (1-h)^b. Only a nonterminal boundary is saved.
    tail=(1-h)**b
    first=sum(h*(1-h)**(j-1)*fixed(j,a,1) for j in range(1,b+1))+tail*fixed(b,a,1)
    return (first+tail*write)/(1-tail)

def handoff():
    before,after=ledgers(12,True)
    previous={p:s for s,p in before.items()}
    first=previous[after['primary']]
    # A fresh process-equivalent worker takes over after every busy response.
    # The controlled fixture makes every fourth scheduled contact unavailable.
    # Both campaigns see the same actual calendar and ledger.
    def run(block):
        saved=first;node=first;offset=0;stores=0
        for t in range(1,121):
            if t%4==0:
                node=saved;offset=0
                continue
            holder=after.get(node)
            if holder is None or holder not in previous:
                return dict(completed=True,calls=t,writes=stores,additional=int(holder is not None))
            node=previous[holder];offset+=1
            if block and offset==block:
                msg=json.dumps(dict(event='cohort-1',next_provider=node))
                saved=json.loads(msg)['next_provider']
                offset=0;stores+=1
        return dict(completed=False,calls=120,writes=stores)
    return {str(b):run(b) for b in (0,1,2,3,4)}

def main():
    h,a=F(1,4),F(1,2)
    values={}
    for e in (F(0),F(1,8),F(1,3),F(1)):
        for L in range(1,15):verify(L,a,e)
        values[str(e)]=calendar(h,a,e)
    # Beyond b=20, a chain surviving the first b links already gives a
    # work lower bound (1-h)^b T_b, increasing for these parameters.
    choices={}
    for write in (0,2,8,32):
        b=min(range(1,21),key=lambda j:spaced(h,a,j,write))
        assert (1-h)**21*fixed(21,a,1)>spaced(h,a,b,write)
        choices[str(write)]=dict(spacing=b,expected_work=str(spaced(h,a,b,write)))
    return dict(mean_calls=values,spacing=choices,replay=handoff())
if __name__=='__main__':print(json.dumps(main(),indent=2))
