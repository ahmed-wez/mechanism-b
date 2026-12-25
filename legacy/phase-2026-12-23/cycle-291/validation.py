"""Prospective founder selection with disjoint adaptation and comparison panels."""
from pathlib import Path
from math import comb
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-290'))
from symmetry import *
from inheritance import physical
HERE=Path(__file__).resolve().parent
def science(log,votes):
    choice=discover(log[:108])[-1]
    src=rebuild(log,choice['estimator'],votes)
    sym,mass=package(src,choice['shift'])
    return src,sym,mass,choice['shift']
def record(rows,paired):
    arr=np.empty((256,3,4),int)
    for w,(p,m,a,b) in enumerate(rows):
        for cue,f in enumerate((0,255,255)):
            act=(a,b)[bool(f)] if paired else p^f
            e=(w^act^f).bit_count()
            arr[w,cue]=[20*(8-(p^w).bit_count())+5*(8-act.bit_count())-3*m.bit_count(),int(e<=2),e,act]
    return arr
def direct(a):
    policy,*_=plan(a,False,False)
    rows=[]
    for w in range(256):
        m=v=0
        while True:
            i,p,a0,a1=policy[m,v]
            if i<0:break
            m|=1<<i;v=w&m
        rows.append((p,m,a0,a1))
    return record(rows,True)
def gross(arr,law):
    z=3*int(law.sum())
    c,r,e=[float((arr[:,:,i].sum(axis=1)@law)/z) for i in range(3)]
    visits=sum(r**j for j in range(5))
    return dict(five_cash=c*visits/20,five_errors=e*visits,errors=e,visits=visits)
def finite_deck(c,r):
    n=len(c);R=sum(r)
    return sum(int(v)*sum(comb(int(R-b),k)/comb(n-1,k) for k in range(5)) for v,b in zip(c,r))/(20*n)
def audit(options,world,cue):
    # Independent lower and upper envelopes for cash and renewal on each specimen.
    # Positive-cash horizon value is monotone in both coordinates.
    n=len(world);mask=np.zeros(n,int);ans=np.zeros(n,int)
    def bounds():
        lower=[];upper=[]
        for arr in options:
            ls=[];us=[]
            for i in range(n):
                val=arr[(W&mask[i])==ans[i],cue[i],:2]
                ls.append(val.min(axis=0));us.append(val.max(axis=0))
            lower.append(finite_deck(*np.array(ls).T));upper.append(finite_deck(*np.array(us).T))
        return np.array(lower),np.array(upper)
    # Read round-robin; fixed order cannot inspect unrevealed bits. Stop only
    # when the fixed tie order picks the same winner on every completion.
    for step in range(8*n+1):
        lo,hi=bounds()
        j=int(lo.argmax())
        if all(lo[j]>hi[k]+1e-10 or (j<k and lo[j]>=hi[k]) for k in range(len(lo)) if k!=j):break
        if step==8*n:break
        row=step%n;bit=1<<(step//n);mask[row]|=bit;ans[row]|=int(world[row])&bit
    truth=[finite_deck(*arr[world,cue,:2].T) for arr in options]
    assert j==np.argmax(truth)
    return j,step,truth,list(zip(mask.tolist(),ans.tolist()))
def run():
    prior=json.loads((HERE.parent/'cycle-288/results.json').read_text())
    stage=prior['stages'][-1];law=exact_physical_weights()
    old=rebuild(stage['log'],'uniform_completion',stage['votes'])
    results=[]
    for i,branch in enumerate(b for b in prior['fresh'] if b['method']=='uniform_completion'):
        log=stage['log']+branch['log'];votes=stage['votes']
        base,sym,fit,d=science(log,votes)
        opt={}
        def add(name,a):
            rules=compile_rule(a,d)
            for mode in ('faithful','paired'):
                opt[name+'_'+mode]=record(rules,mode=='paired')
        add('current',base);add('symmetric',sym);add('retained',old)
        opt['direct']=direct(sym)
        frozen=list(opt)
        original=max(frozen,key=lambda k:gross(opt[k],fit)['five_cash'])
        rng=np.random.default_rng(29101+i)
        adaptation=[physical(rng,2) for _ in range(8)]
        # Retain all eight fully measured specimens, and allow complete
        # reconstruction from the fresh independent calibration evidence alone.
        _,updated,updated_law,_=science(log+[(255,w) for w in adaptation],votes)
        reset=Scientist();reset.votes=votes
        for w in adaptation:reset.archive[w]=reset.archive.get(w,0)+1
        reset,_=package(reset,d)
        add('updated',updated);add('reset',reset)
        opt['updated_direct']=direct(updated);opt['reset_direct']=direct(reset)
        update_choice=max(opt,key=lambda k:gross(opt[k],updated_law)['five_cash'])
        test=np.array([physical(rng,2) for _ in range(8)]);cues=rng.integers(3,size=8)
        # Collapse duplicate current response vectors for computing the deck
        # score; preserve the earliest constructor as an explicit tie convention.
        names=[];seen={}
        for k,a in opt.items():
            key=a[:,:,:2].tobytes()
            if key not in seen:seen[key]=k;names.append(k)
        j,reads,values,observed=audit([opt[k] for k in names],test,cues)
        scores={k:v for k,v in zip(names,values)}
        scores={k:scores[seen[a[:,:,:2].tobytes()]] for k,a in opt.items()}
        sel=names[j];best=max(scores.values())
        ties=[k for k,v in scores.items() if abs(v-best)<1e-9]
        equivalent=[k for k in ties if np.array_equal(opt[k][:,:,3],opt[sel][:,:,3])]
        deck={k:a[test,cues,:2].tolist() for k,a in opt.items()}
        _,late,late_law,_=science(log+[(255,w) for w in adaptation]+observed,votes)
        add('late',late);opt['late_direct']=direct(late)
        reopen=max(opt,key=lambda k:gross(opt[k],late_law)['five_cash'])
        results.append(dict(seed=branch['seed'],adapt=adaptation,test=test.tolist(),cues=cues.tolist(),
            original=original,reopen=reopen,equivalent=equivalent,deck=deck,update_choice=update_choice,selected=sel,ties=ties,reads=reads,scores=scores,
            deploy={k:gross(a,law) for k,a in opt.items()}))
    return results
if __name__=='__main__':
    rs=run();(HERE/'results.json').write_text(json.dumps(rs,indent=2)+'\n')
    for r in rs:
        print(r['seed'],r['original'],r['update_choice'],r['selected'],r['ties'],r['reads'],[round(r['deploy'][r[k]]['five_cash'],2) for k in ('original','update_choice','selected')])
