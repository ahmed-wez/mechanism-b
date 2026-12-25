"""Cross the objective used to design an interview with authority over settlement."""
from functools import lru_cache
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-278'))
from elicitation import load,FILES,orient

def market(proposals,side):
    first,second=np.triu_indices(len(proposals),1)
    low=np.minimum(proposals[first],proposals[second])
    high=np.maximum(proposals[first],proposals[second])
    beneficiary_is_plaintiff=side=='Plaintiff'
    @lru_cache(None)
    def outcomes(limit,authority):
        acceptable=high>=limit
        chosen=np.where((authority=='private') & (low>=limit),low,high)
        dollars=orient(chosen,side)
        plaintiff=np.where(acceptable,dollars/20000,.7*30560/20000)
        defendant=np.where(acceptable,4-dollars/20000,.7*(4-30560/20000))
        beneficiary,owner=(plaintiff,defendant) if beneficiary_is_plaintiff else (defendant,plaintiff)
        assert np.allclose(owner+beneficiary,2.8+1.2*acceptable)
        return np.array([owner.mean(),beneficiary.mean(),acceptable.mean()])
    return outcomes

def compile_tree(thresholds,offers,objective,authority,values):
    grid=sorted(set(map(int,np.quantile(offers,np.linspace(0,1,17),method='nearest'))))
    @lru_cache(None)
    def design(lo,hi,n):
        weight=int(np.sum((thresholds>lo)&(thresholds<=hi)))
        best=weight*values(hi,authority)[objective]
        tree=None
        if n and weight:
            for q in grid:
                if lo<q<hi:
                    v,l=design(lo,q,n-1);w,r=design(q,hi,n-1)
                    if v+w>best+1e-10:
                        best,tree=v+w,[q,l,r]
        return best,tree
    return design(-1,100000,2)[1]

def trace(tree,threshold):
    lim=100000;asked=[]
    while tree:
        q,l,r=tree;asked.append(q)
        if q>=threshold:lim=q;tree=l
        else:tree=r
    return tuple(asked),lim

def side_test(train,test,side):
    pre=train[train.condition==side]
    ref=orient(pre.settlement_accept.to_numpy(),side)
    cuts=np.unique(np.quantile(orient(pre.projected_outcome.to_numpy(),side),[.25,.5,.75]))
    groups=np.searchsorted(cuts,orient(pre.projected_outcome.to_numpy(),side))
    outside=test[test.condition!=side].sort_values('id')
    pilot=outside.iloc[::2];evaluation=outside.iloc[1::2]
    assert set(pilot.id).isdisjoint(evaluation.id)
    old_offers=orient(train[train.condition!=side].settlement_offer.to_numpy(),side)
    fresh_offers=orient(pilot.settlement_offer.to_numpy(),side)
    judge=market(orient(evaluation.settlement_offer.to_numpy(),side),side)
    # This is the complete training state needed for this designer.
    payload=json.dumps([cuts.tolist(),[ref[groups==g].tolist() for g in range(len(cuts)+1)],old_offers.tolist()])
    cuts,by_group,birth=json.loads(payload)
    plans={}
    for epoch,offers in [('birth',np.array(birth)),('revision',fresh_offers)]:
        values=market(offers,side)
        for objective,name in enumerate(['private','beneficiary','service']):
            for end in ['private','beneficiary']:
                plans[epoch,name,end]=[compile_tree(np.array(rs),offers,objective,end,values) for rs in by_group]
    # A founder selects the constructor on training thresholds and pilot offers,
    # before held-out test thresholds and menu outcomes become available.
    pilot_market=market(fresh_offers,side)
    founder_returns={}
    for (epoch,obj,end),trees in plans.items():
        if epoch!='revision':continue
        founder_returns[obj+'/'+end]=float(np.mean([pilot_market(trace(trees[g],r)[1],end)[0]
                                                     for g,r in zip(groups,ref)]))
    frozen=json.loads(json.dumps(plans['birth','beneficiary','beneficiary']))
    scores={};diff={k:0 for k in ['new_evidence','objective_only','cash_terminal_only','same_birth_cache']}
    finaloffers=orient(evaluation.settlement_offer.to_numpy(),side)
    left,right=np.triu_indices(len(finaloffers),1)
    highest=np.maximum(finaloffers[left],finaloffers[right])
    only_beneficiary=only_founder=0
    subjects=test[test.condition==side]
    for row in subjects.itertuples():
        g=int(np.searchsorted(cuts,orient(row.projected_outcome,side)));r=orient(row.settlement_accept,side)
        traces={k:trace(t[g],r) for k,t in plans.items()}
        original=traces['birth','beneficiary','beneficiary']
        assert trace(frozen[g],r)==original
        current=traces['revision','beneficiary','beneficiary']
        p_limit=traces['revision','private','beneficiary'][1]
        b_limit=current[1]
        only_beneficiary+=int(((highest>=b_limit)&(highest<p_limit)).sum())
        only_founder+=int(((highest>=p_limit)&(highest<b_limit)).sum())
        diff['new_evidence']+=int(current[0]!=original[0])
        diff['objective_only']+=int(current[0]!=traces['revision','private','beneficiary'][0])
        diff['cash_terminal_only']+=int(current[0]!=traces['revision','beneficiary','private'][0])
        for (epoch,name,expected),(_,lim) in traces.items():
            assert lim>=r
            for end in ['private','beneficiary']:
                key='/'.join([epoch,name,expected,end])
                scores[key]=scores.get(key,np.zeros(3))+judge(lim,end)
    return dict(n=len(subjects),pilot=len(pilot),offers=len(evaluation),training_payload_bytes=len(payload.encode()),joint_cases=len(highest)*len(subjects),only_beneficiary=only_beneficiary,only_founder=only_founder,
                plans={'/'.join(k):v for k,v in plans.items()},diff=diff,founder_returns=founder_returns,
                scores={k:(v/len(subjects)).tolist() for k,v in scores.items()})
if __name__=='__main__':
    ds=[load(Path(sys.argv[1]),f[0]) for f in FILES]
    result={f'{i}/{s}':side_test(a[0],b[0],s) for i,(a,b) in enumerate([ds,ds[::-1]],1) for s in ['Plaintiff','Defendant']}
    (HERE/'results.json').write_text(json.dumps(dict(hashes=[d[1] for d in ds],runs=result)))
