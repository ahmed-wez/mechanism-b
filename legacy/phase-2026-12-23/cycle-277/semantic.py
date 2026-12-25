"""Semantic inheritance across two empirically learned partitions of specimens."""
from itertools import combinations
from functools import lru_cache
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-269'))
from commit_science import Scientist,commission,exact_physical_weights
mandates=[sum(1<<i for i in subset) for subset in combinations(range(8),4)]
danger=np.array([[(m&w).bit_count()>=2 for w in range(256)] for m in mandates])
law=exact_physical_weights()
law=law/law.sum()
live=list(np.flatnonzero(law))
def partition(columns):
    groups={}
    for idx,signature in enumerate(danger[:,columns]):
        groups.setdefault(signature.tobytes(),[]).append(idx)
    return list(groups.values())

def interview(groups,fixtures):
    # Minimize worst-case binary reference questions under the original mandate.
    @lru_cache(None)
    def tree(group):
        if len(group)==1:return 0,None
        best=(1000,None)
        for w in fixtures:
            yes=tuple(h for h in group if danger[h,w])
            no=tuple(h for h in group if not danger[h,w])
            if not yes or not no:continue
            depth=1+max(tree(yes)[0],tree(no)[0])
            if depth<best[0]:best=depth,w
        return best
    depths=[];solved=0;questions=0
    for g in groups:
        d,_=tree(tuple(g))
        depths.append(None if d>=1000 else d)
        if d>=1000:continue
        for truth in g:
            group=tuple(g)
            while len(group)>1:
                _,w=tree(group)
                group=tuple(h for h in group if danger[h,w]==danger[truth,w])
                questions+=1
            assert group==(truth,)
            solved+=1
    rec=dict(group_depths=depths,guaranteed_scopes=solved,queries_for_solved=questions)
    if solved==len(mandates):
        def replay(group,h,flip,guard):
            calls=0
            while len(group)>1:
                _,w=tree(group)
                def ask():
                    nonlocal calls
                    calls+=1
                    return bool(danger[h,w])^(calls==flip)
                verdict=ask()
                if guard:
                    second=ask()
                    if second!=verdict:verdict=ask()
                group=tuple(m for m in group if danger[m,w]==verdict)
            return group[0],calls
        checks=errors=0;worst=0
        for g in groups:
            for h in g:
                _,d=replay(tuple(g),h,0,False)
                for flip in range(1,d+1):
                    guess,_=replay(tuple(g),h,flip,False)
                    checks+=1;errors+=int(guess!=h)
                for flip in range(2*max(depths)+2):
                    guess,n=replay(tuple(g),h,flip,True)
                    assert guess==h
                    worst=max(worst,n)
        rec.update(one_error_cases=checks,uncorrected_wrong=errors,
                   guarded_worst_queries=worst)
    return rec
def run():
    parent=Scientist()
    pre=commission(parent,0,17001)
    before=sorted(parent.archive)
    child,payload=parent.build()
    post=commission(child,1,17002)
    after=sorted(child.archive)
    grand,size=child.build()
    assert grand.archive==child.archive
    old=partition(before);new=partition(after)
    from commit_science import weights
    fitted=weights(grand)
    rec=dict(before=before,after=after,founder_commission=pre,child_commission=post,
             physical_bytes=[payload,size],old_groups=old,new_groups=new)
    totals={}
    def record(key,permit,truth,queries=0):
        metric=totals.setdefault(key,np.zeros(4))
        actual=danger[truth]
        metric[:]+=np.array([law@(permit&actual),law@(~permit&~actual),
                             law@(permit&~actual),queries])/len(mandates)
    rec['interview']={label:interview(old,pool) for label,pool in
                      [('historical',before),('expanded_archive',after),
                       ('two_positive_vignettes',[w for w in range(256) if w.bit_count()==2])]}
    previous=danger.copy()
    try:
        for threshold in (2,3):
            danger[:]=np.array([[(m&w).bit_count()>=threshold for w in range(256)] for m in mandates])
            def permit(group):
                return ~danger[list(group)].any(axis=0)
            def fit_service(group):
                return int(fitted@permit(group))
            def simulator(pool):
                @lru_cache(None)
                def solve(group,budget):
                    # Value times number of equally likely candidate mandates.
                    score=len(group)*fit_service(group)
                    chosen=None
                    if budget:
                        for w in pool:
                            yes=tuple(h for h in group if danger[h,w])
                            no=tuple(h for h in group if not danger[h,w])
                            if not yes or not no:continue
                            value=solve(yes,budget-1)[0]+solve(no,budget-1)[0]
                            if value>score:
                                score,chosen=value,w
                    return score,chosen
                return solve
            current=simulator(after)
            inherited=simulator(before)
            for group in old:
                bits=(len(group)-1).bit_length()
                for rank,h in enumerate(group):
                    # The implementation uses an explicit old signature plus
                    # a residual rank. The measured bit count is incremental.
                    stored=rank.to_bytes((bits+7)//8,'big')
                    restored=group[int.from_bytes(stored,'big')]
                    assert restored==h
                    record((threshold,'source'),~danger[restored],h)
                    record((threshold,'representative'),~danger[group[0]],h)
                    record((threshold,'release_all'),np.ones(256,dtype=bool),h)
                    record((threshold,'history'),permit(group),h)
                    for label,plan,limit in [('old_fixture',inherited,3),('new_one',current,1),
                                               ('new_two',current,2),('new_three',current,3)]:
                        left=tuple(group);calls=0
                        while calls<limit:
                            _,w=plan(left,limit-calls)
                            if w is None:break
                            left=tuple(m for m in left if danger[m,w]==danger[h,w])
                            calls+=1
                        release=permit(left)
                        # Separate backend reinterprets the signed scope on
                        # every hypothetical fresh specimen.
                        other=np.array([all((w&mandates[m]).bit_count()<threshold for m in left) for w in range(256)])
                        assert np.array_equal(release,other) and not np.any(release&danger[h])
                        record((threshold,label),release,h,calls)
            rec['distinctions_'+str(threshold)]=[len({danger[m,live].tobytes() for m in group}) for group in old]
    finally:
        danger[:]=previous
    rec['results']={str(t)+'_'+name:dict(zip(['harm','lost_service','safe_service','queries'],a.tolist())) for (t,name),a in totals.items()}
    rec['max_rank_bits']=max((len(g)-1).bit_length() for g in old)
    rec['mean_rank_bits']=sum(len(g)*(len(g)-1).bit_length() for g in old)/70
    return rec
if __name__=='__main__':
    data=run()
    (HERE/'results.json').write_text(json.dumps(data,indent=2))
