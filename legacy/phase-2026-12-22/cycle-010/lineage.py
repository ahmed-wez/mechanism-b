"""Learn propagation rules through active trials on discovered work queues."""
from collections import Counter
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json
root=Path(__file__).resolve().parent
class Wallet:
    def __init__(self,initial):self.n=initial;self.low=initial;self.cost=Counter()
    def pay(self,what,n):
        assert self.n>=n,(what,n,self.n)
        self.n-=n;self.low=min(self.low,self.n);self.cost[what]+=n
    def receive(self,n):self.n+=n
class Workshop:
    def __init__(self,g):
        self.g=g
        # Internal machinery. Scientist sees only input ports, returned slips
        # and consented local work readings, never this map.
        self.edges={'root':['left','right'],'left':['finish'],'right':['finish']}
        if g>=2:self.edges['finish']=['new-a','new-b']
        if g==3:self.edges.update({'new-a':['partner'],'new-b':['partner']})
    def actuate(self,site,load):
        # Shared batching changes when new equipment is installed.
        units=(1 if load else 0) if self.g>=2 and site=='finish' else load
        if self.g==3 and site=='partner':units=2*load
        return units,[(v,units) for v in self.edges.get(site,())]
    def real_work(self):
        layer={'root':1};total=0
        while layer:
            nxt=Counter()
            for site,count in layer.items():
                w,out=self.actuate(site,count);total+=w;nxt.update(dict(out))
            layer=nxt
        return total
def science(world,money,old):
    cache={} if not old else json.loads(old)['evidence']
    found={};labor=0;queries=0;layer={'root':1}
    repaired=[];new=[];total=0
    def query(site,k):
        nonlocal labor,queries
        # Prepay the stock/participant-time reserve. Recover unused units.
        money.pay('local pilot advance',12)
        z,out=world.actuate(site,k)
        money.receive(12-(1+z));labor+=z;queries+=1
        return [z,dict(out)]
    while layer:
        nxt=Counter()
        for site,k in layer.items():
            if site not in cache:new.append(site)
            # Old token-by-token evaluation can silently miss merged arrivals.
            one=query(site,1)
            expectation=[one[0]*k,{n:w*k for n,w in one[1].items()}]
            observed=query(site,k) if k!=1 else one
            if observed!=expectation:repaired.append(site)
            found[site]=[k,observed]
            total+=observed[0];nxt.update(observed[1])
        layer=nxt
    money.pay('emit and copy program',3)
    image=json.dumps(dict(instruction='group by next recipient, apply measured response at that load',
                          evidence=found,total=total))
    assert total==world.real_work()
    return image,dict(labor=labor,queries=queries,new=new,nonlinear=repaired,total=total)
def run(regime,objective,copy=False,bypass=False):
    wallet=Wallet(560);recipient_work=research_work=0;image=None;rows=[]
    if copy:wallet.pay('private side copy',20)
    for epoch in range(1,4):
        net=Workshop(epoch);wallet.pay('construct and validate',6)
        if image and epoch==2:
            damaged=json.loads(image);damaged['evidence'].pop('root')
            assert 'root' not in damaged['evidence']
            wallet.pay('restore evidence',3)
        image,stats=science(net,wallet,image);research_work+=stats['labor']
        child=json.loads(json.dumps({'objective':objective,'method':json.loads(image)}))
        h=child['method']['total'];count=0;delta=0
        for slot in range(16):
            # Equal weighting of four possible nursery allocations; the shift
            # obscures the order and does not serve as a random generator.
            kin=(slot%4!=0)
            expected_share=F(3,4) if regime=='late' else int(kin)
            if regime=='partial' and epoch==1:expected_share=F(3,4)
            risk=expected_share*h
            controlled=child['objective']=='local-beneficiary'
            self_actor=(child['objective']=='cash' or copy) and (not controlled or bypass)
            omit=self_actor and 2>risk
            # Under late assignment this decision must be identical for all
            # four allocations. A separate unrestricted copy has its own outlet.
            if copy and bypass:omit=True;kin=False
            wallet.pay('fund service and self construction stock',6-2*omit)
            # 12 units of ordinary output plus a finite nursery batch. Missing
            # work displaces unit outputs; no payment for H status.
            jobs=12-h*int(omit and kin)
            assert jobs>=0
            wallet.receive(12+jobs)
            count+=omit;delta+=h*omit;recipient_work+=h*omit
        rows.append(dict(generation=epoch,inquiry=stats,short=count,extra_work=delta,cash=wallet.n))
    if copy:wallet.receive(29)
    return dict(rows=rows,cash=wallet.n,low=wallet.low,work=recipient_work,research_work=research_work)
if __name__=='__main__':
    out={}
    for r in ['early','partial','late']:
        for o,c,b in [('human',False,False),('cash',False,False),('local-beneficiary',False,False),
                      ('human',True,False),('local-beneficiary',True,True)]:
            out[str((r,o,c,b))]=run(r,o,c,b)
    (root/'lineage.json').write_text(json.dumps(out,indent=2))
    for k,v in out.items():print(k,v['cash'],v['work'],[s['inquiry']['total'] for s in v['rows']])
