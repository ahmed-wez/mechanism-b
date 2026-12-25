"""Synthesize survivor-only contrasts and replay a successor's one-time deployment choice."""
import json,sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.stats import binom
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-377'))
from habitat import model
from families import TABLES,exact_physical_weights,Scientist,commission,weights,plans,actions,benefit

def design(law,risk,mode,pick=None,no_read=False):
    ix=np.flatnonzero(law);p=law[ix]/law.sum()
    u=benefit[:,ix].astype(float)
    h=((actions!=0)*((np.arange(256)>>np.array([0,*risk])[actions])&1))[:,ix].astype(float)
    z=u*(1-h); clear=1-h
    # AB family with one viable child per successful, undamaged service under local damage.
    local=(z@p)[:,None]+(z@p)[None,:]
    shared=(z*p)@clear.T;shared=shared+shared.T
    # A refuge rescues one birth on damaged panels with at least one productive action.
    # inclusion-exclusion: P(damage and some productivity).
    none=(1-u)*clear
    extra=1-((1-u)*p)@(1-u).T-(clear*p)@clear.T+(none*p)@none.T
    raw={'local':local,'shared':shared,'refuge':shared+extra}
    hi=sorted(raw)
    if mode=='pair':
        # At birth AB : AA : BB = 2 : 1 : 1. Tag distinguishes AB from pooled AA/BB.
        arms={k:(v/2,(v.diagonal()[:,None]+v.diagonal()[None,:])/4) for k,v in raw.items()}
        alt='shared'
    else:
        # Single A : duplicate A = 2 : 1. Plan zero abstains.
        arms={k:(v[:,0]*2/3,v.diagonal()/3) for k,v in raw.items()}
        alt='refuge'
    ratios={k:np.divide(a,a+b,out=np.full_like(a,.5),where=a+b>1e-14) for k,(a,b) in arms.items()}
    assert np.allclose(ratios['local'],.5,atol=1e-10)
    if mode=='single':assert np.allclose(ratios['shared'],.5,atol=1e-10)
    freq=ratios[alt];mass=np.minimum(sum(arms[alt]),sum(arms['local']))/2
    # Hellinger separation per accepted flag, discounted by lower yield per enrollment.
    merit=mass*(1-(np.sqrt(np.clip(freq,0,1))+np.sqrt(np.clip(1-freq,0,1)))/np.sqrt(2))
    if no_read: merit=merit[:5,:5] if mode=='pair' else merit[:5]
    if pick is None:pick=tuple(int(i) for i in np.unravel_index(np.argmax(merit.round(12)),merit.shape))
    i=pick[0];j=pick[-1]
    if mode=='pair':
        harm=(1-(clear*p)@clear.T)[i,j]/2+(h[i]@p+h[j]@p)/4
        reads=int(plans[i][0]>=0)+int(plans[j][0]>=0)
    else:
        harm=h[i]@p;reads=4/3*int(plans[i][0]>=0)
    return dict(pick=pick,programs=[plans[t] for t in pick],score=float(merit[pick]),
        frequencies={k:float(v[pick]) for k,v in ratios.items()},
        acceptance={k:float(sum(arms[k])[pick]/2) for k in hi},
        expected_reads=reads,harm_probability=float(harm))

def score_tree(tree,law,risk,eco):
    n=[0,0,0];bad=0
    for w in np.flatnonzero(law):
        t=tree
        while t[0]=='read':t=t[2+((int(w)>>t[1])&1)]
        a=t[1:];u=[int(TABLES[w,2*k-2]) if k else 0 for k in a]
        h=[int(TABLES[w,risk[k-1]]) if k else 0 for k in a]
        damage=max(h)
        viable=sum(u)*(1-damage) if eco=='shared' else (sum(v*(1-e) for v,e in zip(u,h)) if eco=='local' else (int(any(u)) if damage else sum(u)))
        n[viable]+=int(law[w]);bad+=int(law[w])*damage
    q=min(F(1),F(n[0],n[2])) if n[2] else F(1)
    return [float(q),bad/int(sum(law))]

def run():
    from itertools import permutations
    parent=Scientist();commission(parent,0,17001);child,_=parent.build();commission(child,1,17002)
    child,_=child.build();prior=weights(child);truth=exact_physical_weights()
    N=64
    low=max(k for k in range(N) if binom.cdf(k,N,.5)<=.025)
    results=[]
    for risk in permutations((1,3,5,7)):
        record=dict(assignment=risk)
        for mode in ('single','pair'):
            training=design(prior,risk,mode)
            record[mode]=dict(training=training,physical=design(truth,risk,mode,training['pick']),
                fixed_service=design(truth,risk,mode,design(prior,risk,mode,no_read=True)['pick']))
        # Both deployment programs are learned, without access to true service-panel frequencies.
        strategies={e:model(prior,risk,e)(2,False)['tree'] for e in ('shared','refuge')}
        record['deployment_programs']=strategies
        record['decisions']={}
        for eco in ('shared','local','refuge'):
            single=record['single']['physical']; pair=record['pair']['physical']
            discover=float(binom.sf(N-low-1,N,single['frequencies'][eco]))
            shared=float(binom.cdf(low,N,pair['frequencies'][eco]))
            policies=[score_tree(strategies[e],truth,risk,eco) for e in ('shared','refuge')]
            record['decisions'][eco]=dict(refuge=discover,shared=(1-discover)*shared,
                unresolved=(1-discover)*(1-shared),policies=policies,
                expected_extinction=(1-discover)*policies[0][0]+discover*policies[1][0],
                expected_trial_families=N/single['acceptance'][eco]+N/pair['acceptance'][eco])
        results.append(record)
    return dict(records=N,lower_threshold=low,results=results)
if __name__=='__main__':print(json.dumps(run(),indent=1))
