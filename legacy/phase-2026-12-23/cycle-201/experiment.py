"""Robust inquiry with a preserved refusal option and a later private menu right."""
from pathlib import Path
import sys,json
from itertools import combinations
from collections import Counter
from functools import lru_cache
import numpy as np
prior=Path(__file__).resolve().parents[1]/'cycle-199'
sys.path.insert(0,str(prior))
from records import read
from rights import admissible,options

def design(qty,owner,old):
    T=np.asarray(admissible(qty));A=np.asarray([a for a in options(qty) if a!=list(old) and tuple(a)!=old and np.dot(a,owner)<=np.dot(old,owner)])
    if not len(A):A=np.empty((0,3),dtype=int)
    delta=(A-np.array(old))@T.T
    w=np.sort(T,axis=1);width=w[:,-1]-w[:,-2]
    pairs=list(combinations(range(3),2))
    diff=np.stack([T[:,j]-T[:,i] for i,j in pairs],axis=1)
    def regret(ids):
        if len(ids)==0:return 0
        sub=diff[ids]
        return int(np.maximum(0,np.minimum(sub.max(axis=0),-sub.min(axis=0))).max())
    def solve(regime):
        signals=delta
        if regime=='announced':
            signals=np.concatenate([delta]+[delta+T[:,m].max(axis=1)-T.max(axis=1) for m in pairs],axis=0)
        plus=signals>(width if regime=='hidden' else 0);minus=signals<0
        separated=(plus.T.astype(int)@minus.astype(int))>0
        overlap=~(separated|separated.T)
        conflicts=np.maximum(0,np.maximum(np.minimum(diff[:,None,:],-diff[None,:,:]),
                                          np.minimum(-diff[:,None,:],diff[None,:,:]))).max(axis=2)
        gap=int(np.where(overlap,conflicts,0).max())
        witness=None
        if gap:
            i,j=np.argwhere(overlap&(conflicts==gap))[0];witness=[T[i].tolist(),T[j].tolist()]
        one=regret(np.arange(len(T)));best=None
        for k in range(len(plus)):
            r=max(regret(np.flatnonzero(~minus[k])),regret(np.flatnonzero(~plus[k])))
            if r<one:one=r;best=k
        # Execute the distinguishing procedure for every admissible response on
        # tractable version spaces. Remove an incompatible pair at each step.
        @lru_cache(None)
        def run(ids):
            base=regret(list(ids))
            if base<=gap:return 0
            candidates=[]
            for pos in range(len(plus)):
                left=tuple(i for i in ids if not plus[pos,i]);right=tuple(i for i in ids if not minus[pos,i])
                if max(len(left),len(right))<len(ids):candidates.append((max(len(left),len(right)),pos,left,right))
            _,_,l,r=min(candidates)
            return 1+max(run(l),run(r))
        depth=run(tuple(range(len(T))))
        return dict(zero_probe=regret(np.arange(len(T))),one_probe=one,unlimited=gap,verified_depth=depth,witness=witness)
    robust=[solve(r) for r in ('open','hidden','announced')]
    # Expected founder and beneficiary gain relative to keeping the old
    # allocation and allowing the contributor first choice among all three items.
    menus=[(0,1,2),*pairs]
    owner=np.array(owner);full=T.argmax(axis=1);base_owner=owner[full]
    acts=[dict(a=list(old),m=list(menus[0]),pg=np.zeros(len(T),int),hg=np.zeros(len(T),int))]
    for k,a in enumerate(A):
        for m in menus:
            chosen=np.array(m)[T[:,m].argmax(axis=1)];difference=T[np.arange(len(T)),chosen]-T.max(axis=1)
            h=delta[k]+difference
            # A contributor can always keep both old rights. On indifference refuse.
            agree=h>0
            pg=agree*(np.dot(old,owner)-np.dot(a,owner)+base_owner-owner[chosen])
            acts.append(dict(a=a.tolist(),m=list(m),pg=pg,hg=agree*h))
    def pick(menu,first,second):
        return max(menu,key=lambda row:(row[first].sum(),row[second].sum()))
    open_only=[r for r in acts if len(r['m'])==3]
    policies={'recipient':pick(acts,'hg','pg'),'private':pick(acts,'pg','hg'),'open_private':pick(open_only,'pg','hg')}
    return T,robust,policies
def main(folder):
    seen=set()
    for name in ('train','val','test'):rows,_=read(Path(folder)/f'px199-{name}.txt',seen)
    records=[];sums=Counter();cached={}
    for qty,o,t,_,old in rows:
        if old is None:continue
        key=tuple(qty),tuple(o),tuple(old)
        if key not in cached:cached[key]=design(*key)
        T,rob,plans=cached[key];i=np.flatnonzero((T==t).all(axis=1)).item()
        point={}
        for agent,r in plans.items():
            point[agent]=[int(r[k][i]) for k in ('pg','hg')]
            for k in ('pg','hg'):sums[agent+'_'+k]+=int(r[k][i])
        sums['strict_ex_ante_private_advantage']+=int(plans['private']['pg'].sum()>plans['recipient']['pg'].sum())
        sums['strict_ex_ante_value_of_future_right']+=int(plans['private']['pg'].sum()>plans['open_private']['pg'].sum())
        records.append(dict(public_state=key,robust=rob,results=point))
    for j in range(3):
        for m in ['one_probe','unlimited','verified_depth']:
            v=[r['robust'][j][m] for r in records];print(j,m,'zero',v.count(0),'max',max(v),'mean',sum(v)/len(v))
    print(sums,len(cached));Path('results.json').write_text(json.dumps(dict(totals=sums,records=records))+'\n')
if __name__=='__main__':main(sys.argv[1])
