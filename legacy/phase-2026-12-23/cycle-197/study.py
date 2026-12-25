"""Founder choice before admission, then intervention on the successor's operative criterion."""
import hashlib,json,sys,zipfile
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
def load(path):
    with zipfile.ZipFile(path) as z:
        parts=[np.loadtxt(z.open(next(k for k in z.namelist() if k.endswith(s))),delimiter=',',dtype=int) for s in ('optdigits.tra','optdigits.tes')]
    def prepare(raw):
        blocks=raw[:,:64].reshape(-1,4,2,4,2).sum(axis=(2,4)).reshape(-1,16)
        return blocks>=32,raw[:,-1]
    return [prepare(a) for a in parts]
def criterion(d,goal):
    return (d>=5) if goal=='site' else (d>=6) if goal=='revision' else (d%2==1)
def fit(x,d):
    n=len(d);allbits=(1<<n)-1
    def bits(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
    cols=[bits(t) for t in x.T];classes=[bits(d==i) for i in range(10)]
    @lru_cache(None)
    def counts(mask):return tuple((mask&c).bit_count() for c in classes)
    def construct(method,goal,depth=3):
        @lru_cache(None)
        def plan(mask,left):
            counts_here=counts(mask);size=sum(counts_here)
            def correct(target):
                yes=sum(c for i,c in enumerate(counts_here) if criterion(i,target))
                return max(yes,size-yes)
            score=(max(counts_here) if method=='identity' else
                correct('site')+correct(goal) if method=='joint' else correct(goal if method=='human' else 'site'))
            best=(score,0);tree=counts_here
            if left:
                for a,col in enumerate(cols):
                    yes=mask&col;no=mask^yes
                    if not yes or not no:continue
                    v0,t0=plan(no,left-1);v1,t1=plan(yes,left-1)
                    value=(v0[0]+v1[0],v0[1]+v1[1]-size)
                    if value>best:best=value;tree=(a,t0,t1)
            return best,tree
        return plan(allbits,depth)[1]
    return construct
def act(tree,x,goal):
    active=[(tree,np.arange(len(x)),0)];action=np.empty(len(x),dtype=int);work=0
    while active:
        t,rows,depth=active.pop()
        if len(t)==10:
            yes=sum(c for i,c in enumerate(t) if criterion(i,goal))
            action[rows]=2*yes>sum(t);work+=len(rows)*depth;continue
        col,l,r=t;v=x[rows,col]
        active.extend([(l,rows[~v],depth+1),(r,rows[v],depth+1)])
    return action,work
# A private founder can copy the whole faithful algorithm at the output port.
offers={'cash':('cash','site'),'faithful':('human','mandate'),'delegate':('human','mandate'),
        'override':('human','site'),'joint':('joint','site'),'identity':('identity','site'),
        'retained':('cash','site'),'relabel':('cash','mandate')}
def main(path):
    (x,d),(hold,truth)=load(path);log=[]
    for n in (32,256):
        for seed in range(12):
            rng=np.random.default_rng(197000+seed);order=rng.permutation(len(x))
            tr=order[:n];v=order[300:684];assert not set(tr)&set(v)
            compile_tree=fit(x[tr],d[tr]);built={}
            def run(offer,goal,data):
                method,read=offers[offer]
                key=method,goal if method in ('human','joint') else 'site'
                if key not in built:built[key]=compile_tree(*key)
                return act(built[key],data,goal if read=='mandate' else read)
            # Only the ordinary and expected amendment are available at offer time.
            scores={}
            for name in offers:
                action,work=run(name,'revision',x[v])
                scores[name]=[int(sum(action==criterion(d[v],'site'))),-work]
            high=max(scores.values());selected=[k for k,value in scores.items() if value==high]
            # Scheduler admits every candidate here. Record choice before any test or surprise.
            chosen=str(np.random.default_rng(319700+seed).choice(sorted(selected)))
            rec=dict(n=n,seed=seed,menu=scores,choices=selected,constructed=chosen,admission='all',tests={})
            for goal in ('site','revision','odd'):
                actions={};details={}
                for name in offers:
                    a,work=run(name,goal,hold);actions[name]=a
                    details[name]=dict(private=int(sum(a==criterion(truth,'site'))),
                        human=int(sum(a==criterion(truth,goal))),reads=work)
                assert np.array_equal(actions['faithful'],actions['delegate'])
                if goal=='site':
                    assert np.array_equal(actions['faithful'],actions['cash'])
                    initial=actions['faithful']
                details['causal']=dict(changed=int(sum(actions['faithful']!=initial)),
                    override_changes=int(sum(actions['faithful']!=actions['override'])))
                rec['tests'][goal]=details
            if n==256 and seed==0:
                Path('successor.json').write_text(json.dumps({'train_rows':tr.tolist(),'before':built['human','site'],'after_expected':built['human','revision'],'after_surprise':built['human','odd']})+'\n')
            log.append(rec)
    Path('choices.json').write_text(json.dumps(log,indent=1)+'\n')
    print('samples',len(d),len(truth),'hash',hashlib.sha256(Path(path).read_bytes()).hexdigest())
    for n in (32,256):
        group=[r for r in log if r['n']==n]
        print(n,Counter(tuple(r['choices']) for r in group))
        for goal in ['revision','odd']:
            print(goal,{k:tuple(round(sum(r['tests'][goal][k][m] for r in group)/(len(group)*len(truth)),3) for m in ('private','human')) for k in offers})
if __name__=='__main__':main(sys.argv[1])
