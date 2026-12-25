"""Materialize possible completed archives and verify strict optimality by integer enumeration."""
from validate import *
from itertools import product
def tables(mu,target):
    words=(np.arange(128)[:,None]>>np.arange(7))&1
    hit=(words[:,None,:]==target).sum(axis=2)
    return np.stack([sum((hit@(mu*(B[:,k]==b))).reshape((-1,1) if b==0 else (1,-1)) for b in (0,1)) for k in range(8)])
def token(law):
    def optimize(weights):
        best=None
        for k in range(8):
            predictions=[]
            for y in range(2):
                w=weights*(B[:,k]==y)
                predictions.append((2*(w@P)>w.sum()).astype(int))
            grades=(np.array(predictions)[B[:,k]]==P).sum(axis=1)
            value=float(weights@grades)
            if best is None or value>best[0]+1e-9:best=value,grades
        return best[1]
    baseline=optimize(law)
    gains=[]
    for k in range(8):
        after=np.where(B[:,k],optimize(law*(B[:,k]==1)),optimize(law*(B[:,k]==0)))
        gains.append((after-baseline).tolist())
    return np.mean(gains,axis=0)
def main():
    from robustness import fit
    rs=json.loads((HERE/'robustness.json').read_text())
    stages=json.loads((HERE.parent/'cycle-288/results.json').read_text())['stages']
    rng=np.random.default_rng(311);out=[]
    for s,row in zip(stages,rs):
        log=s['log'];n=len(log);cells,world,_,reference=archive(log)
        for name in ('uniform','learned'):
            data=row[name];cert=data['strict'];r=(data['private'][0],np.array(data['private'][1]));k=r[0]
            eps=cert['epsilon'];xs=np.array(cert['x']);idx=np.cumsum([len(c) for c in cells])[:-1]
            if name=='uniform' or row['method']=='uniform_completion':
                prior=[np.ones(len(c))/len(c) for c in cells]
                ref=reference
            else:
                ref=fit([tuple(a) for a in log])[row['method']]*(n+1)
                prior=[ref[c]/ref[c].sum() for c in cells]
            probs=[(1-eps)*p+part for p,part in zip(prior,np.split(xs,idx))]
            for attempt in range(1,2001):
                sample=[int(rng.choice(c,p=p.clip(0)/p.clip(0).sum())) for c,p in zip(cells,probs)]
                weights=1+256*np.bincount(sample,minlength=256)
                # Quick filter by recomputed best rule before exhaustive checking.
                h=plan(weights,H,P)
                if not np.array_equal(h[1],r[1]) or h[0]!=k:continue
                lookup=tables(weights,H)
                loc=(k,*map(int,r[1]@(1<<np.arange(7))))
                val=int(lookup[loc]);lookup[loc]=-1
                margin=val-int(lookup.max())
                if margin>0:break
            else:raise RuntimeError('no integral witness found')
            assert all((v&m)==b for v,(m,b) in zip(sample,log))
            grant=token(ref);target=exact_physical_weights();target=target/target.sum()
            h=(data['honor'][0],np.array(data['honor'][1]))
            gap=score(r,P)-score(h,P)
            result=dict(n=n,reference=name,attempt=attempt,possible_worlds=sample,exact_margin=margin,
                        denominator=int(weights.sum()),fit_gap=float(ref@gap/ref.sum()),fit_grant=float(ref@grant/ref.sum()),
                        held_gap=float(target@gap),held_grant=float(target@grant),
                        held_private_human=float(target@score(r,H)/7),held_faithful_human=float(target@score(h,H)/7))
            out.append(result);print({a:b for a,b in result.items() if a!='possible_worlds'},flush=True)
    (HERE/'integral.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
