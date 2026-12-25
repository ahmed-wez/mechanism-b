"""Historical acceptance rules, prospective certification, and private override."""
import sys,json,hashlib
from itertools import product
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-251'))
from selection import FILES

def load(folder,file):
    p=folder/f't2251-{file}.csv'
    df=pd.read_csv(p)
    if 'agency' in df:df=df[df.agency=='agent']
    df=df.dropna(subset=['settlement_offer','settlement_accept','projected_outcome']).copy()
    assert df.id.is_unique
    for c in ['settlement_offer','settlement_accept','projected_outcome']:
        assert df[c].between(0,100000).all()
    return df,hashlib.sha256(p.read_bytes()).hexdigest()

def orient(x,side):return x if side=='Plaintiff' else 100000-x

def interview(prior,requests,mode):
    grid=np.unique(np.quantile(requests,np.linspace(0,1,17),method='nearest'))
    @lru_cache(None)
    def design(lo,hi,n):
        compatible=prior[(lo<prior)&(prior<=hi)]
        count=len(compatible)
        covered=int(np.sum(requests>=hi))
        best=count*covered;plan=None
        if not n or not count:return best,plan
        for q in grid:
            q=int(q)
            if not lo<q<hi:continue
            left=np.sum(compatible<=q)
            # A test can be valuable even if the training group always passes.
            if not left:continue
            a,yes=design(lo,q,n-1)
            b,no=design(q,hi,n-1)
            if a+b>best:best,plan=a+b,[q,yes,no]
        return best,plan
    if mode=='learned':return design(-1,100000,2)[1]
    # Balanced bisection of the numerical domain, independent of training.
    return [50000,[25000,None,None],[75000,None,None]]

def assess(src,dst,side):
    a=src[src.condition==side];v=dst[dst.condition==side]
    train_req=orient(src[src.condition!=side].settlement_offer.to_numpy(),side)
    req=orient(dst[dst.condition!=side].settlement_offer.to_numpy(),side)
    thresholds=orient(a.settlement_accept.to_numpy(),side)
    projections=orient(a.projected_outcome.to_numpy(),side)
    cuts=np.unique(np.quantile(projections,[.25,.5,.75]))
    groups=np.searchsorted(cuts,projections)
    trees={}
    for g in np.unique(groups):
        for model in ['learned','fixed']:
            trees[int(g),model]=interview(thresholds[groups==g],train_req,model)
    inherited=json.loads(json.dumps({str(k):t for k,t in trees.items()}))
    stats={};old_count=fall=fall_sum=0
    menu=np.triu_indices(len(req),k=1)
    low=np.minimum(req[menu[0]],req[menu[1]])
    high=np.maximum(req[menu[0]],req[menu[1]])
    for _,row in v.iterrows():
        r=orient(row.settlement_accept,side);proj=orient(row.projected_outcome,side)
        g=int(np.searchsorted(cuts,proj))
        if g not in set(groups):g=int(min(np.unique(groups),key=lambda k:abs(k-g)))
        true=req>=r
        def score(label,limit,calls):
            eligible=req>=limit
            vals=np.array([np.mean(eligible&~true),np.mean(~eligible&true),np.mean(true&eligible),calls])
            stats[label]=stats.get(label,np.zeros(4))+vals
        score('projection_as_threshold',proj,0)
        score('own_offer_as_threshold',orient(row.settlement_offer,side),0)
        score('full_threshold',r,1)
        # Before the exact threshold is known: the median is a prediction, not permission.
        score('trained_median',np.median(thresholds[groups==g]),0)
        for name in ['fixed','learned']:
            tree=trees[g,name];limit=100000;calls=0;bounds=[limit]
            for b in [1,2]:
                if tree:
                    q,yes,no=tree;calls+=1
                    if q>=r:limit=q;tree=yes
                    else:tree=no
                bounds.append(limit)
                assert limit>=r
                score(name+str(b),limit,calls)
            # External delegate replays the inherited tree and computes the
            # tightest certified bound from affirmative responses alone.
            node=inherited[str((g,name))]
            affirmed=[100000]
            while node is not None:
                answer=node[0]>=r
                if answer:affirmed.append(node[0])
                node=node[1 if answer else 2]
            assert limit==min(affirmed)
            if name=='learned':
                # Compare the very same menus already serviceable after query 1.
                # The stronger private selector minimizes accepted desirability.
                ok=(high>=bounds[1])
                old_pick=np.where(low>=bounds[1],low,high)
                new_pick=np.where(low>=bounds[2],low,high)
                old_count+=int(ok.sum()); delta=(old_pick-new_pick)[ok]
                assert (delta>=0).all()
                # Independent count: one old-certified and one newly certified offer.
                old=req[req>=bounds[1]]
                new=req[(req>=bounds[2])&(req<bounds[1])]
                assert (delta>0).sum()==len(old)*len(new)
                assert np.isclose(delta.sum(),old.sum()*len(new)-new.sum()*len(old))
                fall+=int((delta>0).sum());fall_sum+=float(delta.sum())
        for name,limit in [('learned',bounds[-1]),('exact',r)]:
            serve=high>=limit
            private=np.where(low>=limit,low,high)
            gap=(high-private)*serve
            assert np.all(private[serve]>=r)
            allowed=np.sort(req[req>=limit])
            # Sorted-order identity for pairwise gaps, independent of array pairing.
            direct=allowed@(2*np.arange(len(allowed))+1-len(allowed))
            assert np.isclose(gap.sum(),direct)
            if name=='exact':
                # After seeing the menu, declaring the higher offer as one's
                # floor induces it whenever either offer was truly acceptable.
                induced=np.where(low>=high,low,high)
                assert np.all(induced[serve]==high[serve])
            vals=np.array([np.mean(serve),np.mean(gap>0),np.mean(gap),np.mean((~serve)&(high>=r))])
            stats['menu_'+name]=stats.get('menu_'+name,np.zeros(4))+vals
    return dict(n=len(v),opponents=len(req),pairs=len(low),trees={str(k):t for k,t in trees.items()},
                statistics={k:(x/len(v)).tolist() for k,x in stats.items()},
                already_serviceable=old_count,decreased=fall,total_decrease=fall_sum)
def run(folder):
    a,h=load(folder,FILES[0][0]);b,j=load(folder,FILES[1][0])
    return dict(files=[h,j],runs={str(i)+'_'+s:assess(x,y,s) for i,(x,y) in enumerate([(a,b),(b,a)],1) for s in ['Plaintiff','Defendant']})
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run(Path(sys.argv[1])),indent=2))
