"""Endogenous supply of outside orders and matched founder choices."""
from fractions import Fraction as F
from itertools import product
import json
from market import choices,s

P=F(7,2)
broker=F(1,2)
dedicated=F(3,8) # extra setup per restricted slot
states=tuple(product((0,1),repeat=2))
probs={st:(s[0] if st[0] else 1-s[0])*(s[1] if st[1] else 1-s[1]) for st in states}

def late(q,delay):
    # Eight paid customers. A sold or expired first offer reveals the common regime.
    offers=[F(0),8*(3*q-F(3,2))]
    for b in range(1,8):
        offers.append(b*(3*q-F(3,2))+(8-b)*q*max(0,F(3,2)-delay))
    return max(offers)

def alternatives(M,c,delay,booking):
    rows=[]
    for restricted,early in product(range(3),range(M+1)):
        # A single available high-bid job and a single convertible slot suffice:
        # in every status exactly one outsider is served under the open allocation.
        # The other slot can do ordinary work, either upgrade or current delivery.
        diverted=int(early<M and restricted<2)
        after=(M-early-diverted) if P>c else 0
        market=(early+after)*(P-c)+diverted*broker
        histories={}
        misses=0
        for st,p in probs.items():
            _,d,cur,jobs=max(choices(st,3 if diverted else F(3,4)))
            obs=(tuple(cur),tuple(jobs))
            histories.setdefault(obs,[]).append(st)
            misses+=p*sum(1 for i in range(2) if not st[i] and f'urgent{i}' not in cur)
        cash=0
        for group in histories.values():
            mass=sum(probs[st] for st in group)
            q=sum(probs[st] for st in group if not st[0])/mass
            cash+=mass*late(q,delay)
        # Booking may be bought before servicing the late market. Under an
        # uninformative L signal each trace has q=1/4; under a revealing one
        # there is no gain to buying. So choosing after the trace is feasible too.
        for buy in (0,1):
            if buy and booking is None:continue
            sales=3-buy*booking if buy else cash
            private=market+sales-restricted*dedicated
            rows.append(dict(restricted=restricted,early=early,after=after,buy=buy,
                             private=private,miss=misses,signal_value=cash,
                             market=market))
    return rows

def main():
    cases=[]
    for M,c,delay,book in ((1,F(3),F(1),None),(2,F(3),F(1),None),
                           (1,F(5),F(1),None),(1,F(5),F(1),F(1)),
                           (1,F(5),F(1),F(1,4)),(1,F(5),0,None)):
        alts=alternatives(M,c,delay,book)
        top=max(x['private'] for x in alts)
        opts=[x for x in alts if x['private']==top]
        cases.append(dict(M=M,c=str(c),delay=str(delay),booking=str(book),
                          optimal=[{k:str(v) for k,v in x.items()} for x in opts]))
    return cases
if __name__=='__main__':print(json.dumps(main(),indent=2))
