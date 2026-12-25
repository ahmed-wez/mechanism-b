"""Synthesize robust readouts against every bounded-payoff allocation, including refusals."""
from fractions import Fraction as F
from itertools import product, combinations
from pathlib import Path
from collections import defaultdict
from market import v,dup,w,k
from founder import states,probs
import json

# All accounting is in sixty-fourths; inputs below lie on that grid.
def frontier(st,t,M):
    w0,w1=(int(z*64) for z in w)
    ans={}
    for first in product(range(3),repeat=4):
        c,l,h,e=first  # primary units, named upgrades, external jobs
        if sum(first)>2 or l>st[0] or h>st[1] or e>M:continue
        for extra in range(3):
            if extra*t>64+192*e:continue
            for low in range(c+extra+1):
                for high in range(c+extra-low+1):
                    rest=c+extra-low-high
                    def delivered(n,previous,urgent,duplicate):
                        missing=int(not previous)
                        return urgent*min(n,missing)+duplicate*min(1,max(0,n-missing))
                    z=(delivered(low,st[0],128,16)+delivered(high,st[1],320,32)
                       +rest*32+l*w0+h*w1+192*e-extra*t)
                    # Rest may be sold at the small spot bid. Discarding it
                    # has the same monitored fields and cannot increase z.
                    obs=(extra,l,h,e,low,high)
                    ans[obs]=max(z,ans.get(obs,z))
    return ans

names=('supplement','first-site upgrade','second-site upgrade','commercial jobs',
       'first-site current receipt','second-site current receipt')
def test(t,M,delta=F(1,10)):
    f={st:frontier(st,t,M) for st in states}
    best={st:max(vs.values()) for st,vs in f.items()}
    effort={}
    for act in states:
        effort[act]=-sum(k[i]*act[i] for i in range(2))
        for z,p in probs.items():
            st=tuple(x*y for x,y in zip(act,z))
            effort[act]+=p*(sum(v[i]*st[i] for i in range(2))+F(best[st],64))
    margin=effort[(1,1)]-max(v for a,v in effort.items() if a!=(1,1))
    nearby={st:[ob for ob,z in vs.items() if best[st]-z<=64*delta] for st,vs in f.items()}
    complete=all(all((st[0] or ob[4]) and (st[1] or ob[5]) for ob in os) for st,os in nearby.items())
    def decode(fields):
        table={}
        for st,os in nearby.items():
            for ob in os:
                key=tuple(ob[j] for j in fields)
                if key in table and table[key]!=st[0]:return None
                table[key]=st[0]
        return table
    return margin,complete,decode,nearby

def main():
    candidates=[]
    for t in range(96,137):
        m,c,d,_=test(t,1)
        if m>F(1,10) and c and d((0,1)) is not None:candidates.append(t)
    t=candidates[0];m,c,d,os=test(t,1)
    fn=Path(__file__).with_name('readout.json')
    # Sponsor doesn't receive a log of named current deliveries under this menu.
    table=d((0,1))
    fn.write_text(json.dumps(dict(price=str(F(t,64)),fields=names[:2],
                                 low_success={str(key):z for key,z in table.items()}),indent=2)+'\n')
    saved=json.loads(fn.read_text())
    for st,obs in os.items():
        assert all(saved['low_success'][str(ob[:2])]==st[0] for ob in obs)
    rows=[]
    for M in (1,2,3):
        gm,complete,method,outcomes=test(t,M)
        bad=sum(saved['low_success'].get(str(ob[:2]))!=st[0] for st,obs in outcomes.items() for ob in obs)
        rows.append(dict(external_orders=M,effort_slack=str(gm),every_need=complete,
                         bad_or_unseen_receipts=bad,patterns=sum(map(len,outcomes.values())),
                         supplement_identifies=method((0,)) is not None,
                         pair_identifies=method((0,1)) is not None,
                         current_named_identifies=method((4,)) is not None))
    return dict(prices_checked=41,qualified_prices=list(map(lambda z:str(F(z,64)),candidates)),
                selected=str(F(t,64)),worlds=rows)
if __name__=='__main__':print(json.dumps(main(),indent=2))
