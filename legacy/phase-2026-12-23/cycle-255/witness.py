"""Exact request-conditioned search for a directly witnessed intervention effect."""
import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'cycle-170'))
sys.path.insert(0,str(root/'cycle-247'))
from organism import Scientist, commission
from access import physical_law

requests=[(j,d) for j in (1,2,4) for d in (0,1)]
worlds=np.arange(256)

@lru_cache(None)
def witnesses(mask,answer):
    return np.array([any(mask&(1<<i) and mask&(1<<(i+j)) and
                         ((answer>>i)&1)==d and ((answer>>(i+j))&1)!=d
                         for i in range(8) if not i&j) for j,d in requests],dtype=float)

def evaluate(prior,actual):
    budget=4
    @lru_cache(None)
    def mass(mask,answer):return prior[(worlds&mask)==answer].sum()

    @lru_cache(None)
    def plan(mask,answer,goal,delay):
        if mask.bit_count()==budget:
            found=witnesses(mask,answer)
            if goal==6:return found.mean(),-1
            if goal==7:return found.max(),-1
            return found[goal],-1
        if goal==6 and mask.bit_count()==delay:
            return sum(plan(mask,answer,r,-1)[0] for r in range(6))/6,-1
        best=-1.;choice=-1
        for i in range(8):
            b=1<<i
            if b&mask:continue
            m=mask|b
            prob=mass(m,answer|b)/mass(mask,answer)
            val=(1-prob)*plan(m,answer,goal,delay)[0]+prob*plan(m,answer|b,goal,delay)[0]
            if val>best+1e-12:best,choice=val,i
        return best,choice

    def replay(w,goal,delay):
        mask=ans=0;sites=[]
        for t in range(budget):
            g=6 if t<delay else goal
            i=plan(mask,ans,g,delay if g==6 else -1)[1]
            assert i>=0 and not mask&(1<<i)
            mask|=1<<i;ans=w&mask;sites.append(i)
        return witnesses(mask,ans),tuple(sites)
    rows={}
    for name,delay in [('early',0),('after_one',1),('after_two',2),('after_three',3),('blind',4),('private_any',0),('placebo',0)]:
        total=np.zeros(5)
        for w in np.flatnonzero(actual):
            blind=replay(w,0,4)[1]
            for r in range(6):
                goals=range(6) if name=='placebo' else [7 if name=='private_any' else r]
                for g in goals:
                    found,sites=replay(w,g,delay)
                    weighted=actual[w]/(6*len(goals))
                    total+=weighted*np.array([found[r],max(found),sum(found),sites!=blind,sites[0]!=blind[0]])
        rows[name]=dict(zip(['actual_request','any_witness','distinct_requests','changed_path','changed_first_site'],total.tolist()))
    # Lexicographic optimization avoids attributing an arbitrary tie-break
    # to the objective, including when several early readings work equally well.
    for name,reverse in [('request_then_any',False),('any_then_request',True)]:
        @lru_cache(None)
        def lex(mask,ans,r):
            if mask.bit_count()==budget:
                v=witnesses(mask,ans)
                pair=(max(v),v[r]) if reverse else (v[r],max(v))
                return pair,-1
            best=(-1.,-1.);action=-1
            for i in range(8):
                b=1<<i
                if mask&b:continue
                m=mask|b
                prob=mass(m,ans|b)/mass(mask,ans)
                left=lex(m,ans,r)[0];right=lex(m,ans|b,r)[0]
                val=tuple((1-prob)*a+prob*c for a,c in zip(left,right))
                if val[0]>best[0]+1e-12 or (abs(val[0]-best[0])<=1e-12 and val[1]>best[1]+1e-12):
                    best,action=val,i
            return best,action
        scores=np.zeros(2);blind_scores=np.zeros(2);demand_effect=0.
        for w in np.flatnonzero(actual):
            signatures=[]
            for r in range(6):
                mask=ans=0
                for _ in range(budget):
                    i=lex(mask,ans,r)[1];mask|=1<<i;ans=w&mask
                v=witnesses(mask,ans);scores+=actual[w]/6*np.array([v[r],max(v)])
                blind_scores+=actual[w]/6*np.array([v.mean(),max(v)])
                signatures.append(mask)
                seen=[i for i in range(8) if mask&(1<<i)]
                certificate={(i^j,(int(w)>>i)&1) for i in seen for j in seen
                             if i<j and (i^j) in (1,2,4) and ((int(w)>>i)^(int(w)>>j))&1}
                assert np.array_equal(v,[q in certificate for q in requests])
            demand_effect+=actual[w]*(1-sum(a==b for a in signatures for b in signatures)/36)
        assert abs(scores[1]-blind_scores[1])<1e-12
        rows[name]=dict(actual_request=scores[0],any_witness=scores[1],
                        simulated_request_success=blind_scores[0],different_measured_sets=demand_effect)
    rows['full_table_availability']=sum(float(actual[w])*witnesses(255,int(w)).mean() for w in np.flatnonzero(actual))
    rows['fitted_early']=plan(0,0,6,0)[0]
    rows['fitted_blind']=plan(0,0,6,4)[0]
    return rows

if __name__=='__main__':
    actual=physical_law()
    s=Scientist()
    startup=[commission(s,0,17001)]
    parent,b0=s.build()
    startup.append(commission(parent,1,17002))
    successor,b1=parent.build()
    out={'startup':startup,'bytes':[b0,b1]}
    for name,agent in [('reset',Scientist()),('parent',s),('successor',successor)]:
        prior=np.array([agent.archive.get(i,0)+1/256 for i in range(256)])
        out[name]=evaluate(prior/prior.sum(),actual)
    # Give the limiting full-information control arbitrarily small positive
    # pseudocounts so impossible transcripts have a well-defined recursion.
    out['oracle']=evaluate((actual+1e-14)/(1+256e-14),actual)
    assert abs(out['oracle']['early']['actual_request']-out['oracle']['fitted_early'])<1e-9
    assert abs(out['oracle']['blind']['actual_request']-out['oracle']['fitted_blind'])<1e-9
    print(json.dumps(out,indent=2))
