"""Independent endpoint check, then a donor-policy shift at a fixed disclosure rate."""
from itertools import product
from scipy.optimize import linprog
from silence import F,Path,json,np,worlds,withheld

def main():
    p=float(F(681,845))
    m=worlds(1)[1]/64
    b=list(map(tuple,zip(np.zeros(m.size),m.ravel())))
    best=1
    for actions in product(range(2),repeat=len(m)):
        cost=(np.arange(2)!=np.array(actions)[:,None]).astype(float)
        lp=linprog(cost.ravel(),A_eq=[np.ones(m.size)],b_eq=[1-p],bounds=b)
        assert lp.success
        best=min(best,lp.fun)
    n=len(m)
    a=np.zeros((2*n,3*n))
    for k in range(2*n):
        a[k,k]=-1
        a[k,2*n+k//2]=1
    lp=linprog([0]*(2*n)+[-1]*n,A_ub=a,b_ub=np.zeros(2*n),A_eq=[[1]*(2*n)+[0]*n],b_eq=[1-p],bounds=b+[(0,None)]*n)
    assert lp.success and abs(best)<1e-12 and abs(-lp.fun-min(m.min(axis=1).sum(),(1-p)/2))<1e-12
    counts=worlds(4)[1];m=counts/counts.sum()
    rare=m.argmin(axis=1);idx=np.arange(len(m))
    old=withheld(m,p,'informative')
    new=np.zeros_like(m);new[idx,rare]=m[idx,rare]*(1-p)/m.min(axis=1).sum()
    assert np.all(new<=m) and abs(new.sum()-old.sum())<1e-12
    # Both populations sometimes speak. The technical result on silence reverses in every history.
    old_rule=old.argmax(axis=1)
    before=old[idx,1-old_rule].sum();after=new[idx,1-old_rule].sum()
    runs=[]
    for seed in range(16):
        rng=np.random.default_rng(seed)
        law=np.stack([new,m-new]);draw=rng.multinomial(256,law.ravel()/law.sum()).reshape(law.shape)
        t=draw[0]
        repaired=np.where(t[:,0]==t[:,1],old_rule,t.argmax(axis=1))
        # Competing structural update: select keep or invert globally based on newly verified silences.
        votes=t[idx,1-old_rule].sum()-t[idx,old_rule].sum()
        global_rule=1-old_rule if votes>0 else old_rule
        runs.append(dict(local=float(new[idx,1-repaired].sum()),global_error=float(new[idx,1-global_rule].sum()),labels=int(t.sum())))
    out=dict(exhaustive_low=best,LP_high=-lp.fun,old_error=before,shift_error=after,repairs=runs)
    # Stress the two-model repair with a context-dependent change. Stronger parent learns
    # whether inversion applies after either value of any of eight observed history bits.
    mix=np.where((idx%2==1)[:,None],new,old)
    mix*=old.sum()/mix.sum()
    assert np.all(mix<=m+1e-14)
    mixed=[]
    for seed in range(16):
        rng=np.random.default_rng(seed)
        law=np.stack([mix,m-mix]);draw=rng.multinomial(256,law.ravel()/law.sum()).reshape(law.shape)
        t=draw[0]
        local=np.where(t[:,0]==t[:,1],old_rule,t.argmax(axis=1))
        options=[old_rule,1-old_rule]
        for bit in range(8):
            mask=idx>>bit&1
            options.extend([old_rule^mask,old_rule^(1-mask)])
        correct=[t[idx,act].sum() for act in options]
        global_rule=options[int(np.argmax(correct[:2]))]
        learned=options[int(np.argmax(correct))]
        mixed.append(dict(local=float(mix[idx,1-local].sum()),global_error=float(mix[idx,1-global_rule].sum()),
                          learned=float(mix[idx,1-learned].sum()),selected=int(np.argmax(correct))))
    out['mixed_shift']=mixed
    print('mixed',*[np.mean([v[k] for v in mixed]) for k in ['local','global_error','learned']])
    Path('drift.json').write_text(json.dumps(out,indent=2)+'\n')
    print(before,after,np.mean([x['local'] for x in runs]),max(x['global_error'] for x in runs))
if __name__=='__main__':main()
