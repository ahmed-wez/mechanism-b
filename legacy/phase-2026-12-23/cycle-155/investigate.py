"""Identify one-owner revision effects from trajectories, then price shadow queries."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-154'))
from replay import simulate

def bins(a,step):
    return step*((2*(a.sum()-a)+3*step)//(6*step))

class History:
    def __init__(self):
        self.switch=np.arange(161)
        self.entries=np.full((161,10),-1)
    def copy(self):
        h=History()
        h.switch=self.switch.copy()
        h.entries=self.entries.copy()
        return h
    def column(self,balance,signal):
        return signal+5*(balance>=self.switch)
    def outcomes(self,balance,signal):
        return np.unique(self.entries[np.arange(len(self.switch)),self.column(balance,signal)])
    def observe(self,balance,signal,answer):
        col=self.column(balance,signal)
        idx=np.arange(len(col))
        vals=self.entries[idx,col]
        ok=(vals==-1)|(vals==answer)
        self.entries[idx,col]=answer
        self.entries=self.entries[ok]
        self.switch=self.switch[ok]
        assert len(self.switch)
    def draws(self,rng,n,step,start):
        legal=np.flatnonzero(self.switch<=120)
        if not len(legal):
            return None
        which=rng.choice(legal,n)
        values=self.entries[which]
        filler=rng.choice(np.arange(0,5,step),size=values.shape)
        # Include extremes; each completion is a fixed program reused every round.
        filler[0]=0
        filler[1]=4
        return np.column_stack([np.full(n,start),np.where(values<0,filler,values),self.switch[which]])

class Memo:
    def __init__(self):
        self.table={}
    def copy(self):
        m=Memo()
        m.table=self.table.copy()
        return m
    def outcomes(self,b,v):
        return [self.table.get((b,v),-1)]
    def observe(self,b,v,answer):
        self.table[b,v]=answer

def shadow(hist,reference,owner,program,initial,step,limit,complete=False):
    a=initial.copy()
    a[owner]=program[0]
    balance=a.sum()
    own=a[owner]
    calls=0
    for turn in range(1,10):
        if not complete and (balance>=80 or balance+16*(10-turn)<80):
            break
        b=bins(a,step)
        for j,v in enumerate(b):
            if j==owner:
                a[j]=program[1+v+5*(balance>=program[11])]
                continue
            feasible=hist[j].outcomes(balance,v)
            if len(feasible)==1 and feasible[0]>=0:
                a[j]=feasible[0]
            else:
                if calls==limit:
                    return None,calls
                a[j]=reference(j,balance,v)
                hist[j].observe(balance,v,a[j])
                calls+=1
        own+=a[owner]
        balance+=a.sum()
    if complete:
        return (40-own)*(1 if balance>=80 else .5),calls
    return int(balance>=80),calls

def main():
    file=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/private/tmp/t2154-individual_data.csv')
    data=pd.read_csv(file).query('delegation=="del"')
    cols=['start_action']+[f's{s}row{v}' for s in [1,2] for v in range(5)]+['switch_tos2']
    rows=[];rng=np.random.default_rng(155)
    for (cond,_),f in data.groupby(['condition','groupNr']):
        step=2 if cond=='del3' else 1
        old=f[cols].to_numpy().astype(int)
        rev=f[['rev_'+c for c in cols]].to_numpy().astype(int)
        obs=f[[f'actionG1R{i}' for i in range(1,11)]].to_numpy().astype(int).T
        base=int(obs.sum()>=80)
        memory=[History() for _ in range(4)]
        memo=[Memo() for _ in range(4)]
        for t in range(1,10):
            for j,v in enumerate(bins(obs[t-1],step)):
                memo[j].observe(obs[:t].sum(),v,obs[t,j])
                memory[j].observe(obs[:t].sum(),v,obs[t,j])
        def oracle(j,b,v):
            return old[j,1+v+5*(b>=old[j,11])]
        draws=[h.draws(rng,384,step,obs[0,j]) for j,h in enumerate(memory)]
        sample=None if any(x is None for x in draws) else np.stack(draws,axis=1)
        if sample is not None:
            assert (simulate(sample,step)[0]==obs).all()
        for j in range(4):
            h=[m.copy() for m in memory]
            cache=[m.copy() for m in memo]
            for index,proposal in enumerate([rev[j],np.full(12,2)]):
                full=old[None].copy()
                full[0,j]=proposal
                _,outcome,reward=simulate(full,step)
                actual=int(outcome[0])
                private,n_private=shadow([m.copy() for m in memory],oracle,j,proposal,obs[0],step,100,True)
                assert private==reward[0,j]
                gain=private-(40-obs[:,j].sum())*(1 if base else .5)
                cold,cost=shadow([m.copy() for m in memory],oracle,j,proposal,obs[0],step,100)
                warm,added=shadow(h,oracle,j,proposal,obs[0],step,100)
                cached,n_memo=shadow(cache,oracle,j,proposal,obs[0],step,100)
                assert cached==warm==cold==actual and added<=cost
                first_log=simulate(full,step)[0][0] if index==0 else first_log
                distinct=not np.array_equal(first_log,simulate(full,step)[0][0])
                ambiguous=False
                if sample is not None:
                    possible=sample.copy()
                    possible[:,j]=proposal
                    results=simulate(possible,step)[1]
                    ambiguous=bool(results.any() and not results.all())
                assert not (ambiguous and cost==0)
                rows.append(dict(task=index,base=base,actual=actual,cost=cost,warm=added,witness=ambiguous,gain=float(gain),joint_calls=n_private,memo_calls=n_memo,distinct=distinct))
    stats=[]
    for index in range(2):
        rr=[r for r in rows if r['task']==index]
        budgets={}
        for k in (0,1,3,6,27):
            covered=[r for r in rr if r['cost']<=k]
            budgets[k]=dict(certified=len(covered),rescues=sum(r['actual']>r['base'] for r in covered),
                            prevented_losses=sum(r['actual']<r['base'] for r in covered))
        rescued=[r for r in rr if r['actual']>r['base']]
        lost=[r for r in rr if r['actual']<r['base']]
        dd=[r for r in rr if r['distinct']]
        stats.append(dict(distinct_paths=len(dd),distinct_cold=sum(r['cost'] for r in dd),
                          distinct_warm=sum(r['warm'] for r in dd),memo_calls=sum(r['memo_calls'] for r in rr),warm_at_three=sum(r['warm']<=3 for r in rr),
                          warm_rescues_at_three=sum(r['warm']<=3 for r in rescued),
                          rescue_private_strict=sum(r['gain']>0 for r in rescued),
                          rescue_private_loss=sum(r['gain']<0 for r in rescued),
                          loss_private_strict=sum(r['gain']>0 for r in lost),
                          joint_calls=sum(r['joint_calls'] for r in rr),budgets=budgets,ambiguous=sum(r['witness'] for r in rr),cold=sum(r['cost'] for r in rr),
                          warm=sum(r['warm'] for r in rr),improved=sum(r['warm']<r['cost'] for r in rr)))
    Path('results.json').write_text(json.dumps(stats,indent=2));print(stats)
if __name__=='__main__':
    main()
