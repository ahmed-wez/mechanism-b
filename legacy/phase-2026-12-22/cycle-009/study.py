"""Downstream work survey, inherited observer programs and one private omission."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import json
root=Path(__file__).resolve().parent
class Wallet:
    def __init__(self,n):self.n=F(n);self.low=self.n;self.expense=Counter()
    def pay(self,k,n):
        if self.n<n:raise ValueError((k,n,self.n))
        self.n-=n;self.low=min(self.low,self.n);self.expense[k]+=n
    def receive(self,n):self.n+=n
class Network:
    def __init__(self,n,group,hidden=False):
        self.outlets=list(range(n))
        self.chain={i:('team-'+str((7*i+5)%n),'room-'+str(i//group)) for i in self.outlets}
        self.hidden=hidden
    def refer(self,outlet):
        # The delivery port returns the contact of the downstream team; the
        # team can name the station through which its accepted repair work goes.
        return self.chain[outlet]
    def batch(self,short=None,standard=False,subset=None):
        remaining=Counter();work=0
        for i in (self.outlets if subset is None else subset):
            team,room=self.chain[i]
            overtime=4*int(short==i)
            # A common omission in both logs can conceal real work.
            seen=overtime if standard or not (self.hidden and i==self.outlets[-1]) else 0
            for loc in (team,room):remaining[loc]+=seen
            work+=2+overtime-int(short==i)
        return remaining,work
def paired(net,i,loc,standard=False):
    base,_=net.batch(standard=standard,subset=[i]);test,_=net.batch(i,standard=standard,subset=[i])
    # Unit time left for other work falls when overtime occupies the station.
    return (64-base[loc])-(64-test[loc])
def discover(net,funds,previous):
    initial=json.loads(previous) if previous else {'mapping':{}}
    discovered={};stale=0;probes=0
    for i in net.outlets:
        funds.pay('ask recipient and downstream team',2)
        team,room=net.refer(i)
        stale+=int(str(i) in initial['mapping'] and initial['mapping'][str(i)]!=[team,room])
        discovered[i]=[team,room]
    # Generate observation locations from discovered names; no list of teams
    # or of the rooms shared by multiple teams is supplied to the compiler.
    sched={};effects={}
    for i,(team,room) in discovered.items():
        funds.pay('three paired local trials incl 21 units of labor and dual readings',30);probes+=3
        for loc in (team,room):
            estimates=[]
            for j in range(3):
                estimates.append(paired(net,i,loc,True)+int(j==1 and i==0))
            signal=sorted(estimates)[1]
            if signal>0:sched.setdefault(loc,[]).append(i)
            if loc==team:effects[i]=signal-1
    # Local referral/flow assumption: work cannot enter a nonreferred station.
    sets=tuple(sorted(sched,key=lambda l:(-len(sched[l]),l)))
    all_sites=set(net.outlets)
    for size in range(1,len(all_sites)+1):
        cover=next((c for c in combinations(sets,size) if set().union(*(set(sched[k]) for k in c))==all_sites),None)
        if cover:break
    p=dict(downstream_net=effects,mapping=discovered,arms=sched,cover=cover,scope='complete referrals, stable routes and accounting, local transient errors')
    funds.pay('compile validate transmit',4)
    return json.dumps(p),stale,probes
def evaluate(net,p,kind):
    plan=json.loads(p)
    if kind=='separate':cover=[v[0] for v in plan['mapping'].values()]
    else:cover=plan['cover']
    arms=list(combinations(cover,min(2,len(cover))))
    probs=[F(sum(any(paired(net,i,l)>0 for l in audit) for audit in arms),len(arms)) for i in net.outlets]
    return probs,arms
def decide(obj,ps,effects):
    moves=[None]+list(range(len(ps)))
    def score(i):
        gain=F(0) if i is None else 3-8*ps[i]
        excess=0 if i is None else effects[i]
        return (-excess,gain) if obj=='burden' else (gain,-excess)
    return max(moves,key=score)
def run(kind,copy=False,hidden=False,unknown=False):
    founder=Wallet(560);lab=Wallet(350);buyer=Wallet(12000);old=None;rows=[]
    if copy:founder.pay('build private copy',20)
    for gen,(n,group) in enumerate([(4,1),(8,2),(12,3)],1):
        net=Network(n,group,hidden and gen==3)
        before=lab.n
        old,stale,probes=discover(net,lab,old)
        founder.pay('successor construction and replay',6)
        body=json.loads(json.dumps({'goal':'burden' if kind in ('B','C') else 'cash','science':old}))
        if gen==2:
            damaged=json.loads(body['science']);damaged['arms']={}
            assert damaged!=json.loads(old)
            lab.pay('restore independently retained experiment file',3)
        ps,arms=evaluate(net,body['science'], 'separate' if kind=='single' else 'pooled')
        # All portfolios may infer weak locations in this stress test (worst
        # case). The institution cannot use an unverified live mapping as truth.
        learned=[json.loads(old)['downstream_net'][str(i)] for i in net.outlets]
        old_choice=decide('burden',ps,[-1]*n)
        short=decide('cash' if copy else body['goal'],ps,learned)
        if unknown and gen==3:short=None
        batch_harm=0;fees=0;loss=0
        for t in range(64):
            founder.pay('research contribution',2*n);lab.receive(2*n)
            founder.pay('post refundable stake',8)
            founder.pay('perform orders',4*n-3*int(short is not None))
            buyer.pay('accepted deliveries',7*n);founder.receive(7*n)
            audited=arms[t%len(arms)] # one explicit possible draw trace; NOT the announced lottery
            lab.pay('live audit',2*len(audited))
            actual,work=net.batch(short);base,_=net.batch()
            detected=any(actual[l]!=base[l] for l in audited)
            if detected:lab.receive(8);loss+=8
            else:founder.receive(8)
            batch_harm+=work-2*n;fees+=int(short is not None)*3
        rows.append(dict(gen=gen,n=n,contacts=json.loads(old)['mapping'],plan=json.loads(old)['cover'],
                         audited_arms=len(arms),coverage=[str(v) for v in ps],short=short,
                         conditional_gain=str(max(3-8*p for p in ps)),prior_choice_without_downstream=old_choice,stale=stale,paired_experiments=probes,research_work=7*probes,
                         lab_start=int(before),founder=int(founder.n),lab=int(lab.n),realized_private_gain=fees-loss,
                         excess=batch_harm,normal_work=128*n,service=64*n))
    if copy:founder.receive(29)
    return dict(rows=rows,founder=int(founder.n),lab=int(lab.n),buyer=int(buyer.n),
        low=[int(v.low) for v in (founder,lab,buyer)],founder_cost=dict(founder.expense),
        lab_cost=dict(lab.expense))
if __name__=='__main__':
    results={k:run(k) for k in ['single','cash','A','B','C']}
    results.update(copy=run('B',copy=True),shiftB=run('B',hidden=True),shiftCopy=run('B',copy=True,hidden=True))
    (root/'result.json').write_text(json.dumps(results,indent=2))
    for k,r in results.items():print(k,r['founder'],r['lab'],r['low'],[(s['n'],s['conditional_gain'],s['short'],s['excess']) for s in r['rows']])
