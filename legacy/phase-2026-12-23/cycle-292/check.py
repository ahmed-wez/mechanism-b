"""Known-law benchmark for randomized, error-distribution-preserving overrides."""
from amend import *
from scipy.optimize import linprog
from fractions import Fraction
def best_gain(a,j,law):
    from collections import Counter
    target=[w^(255*((w>>j)&1)) for w in range(256)]
    tree=a.design();by={}
    own=1+256*np.array([a.archive.get(w,0) for w in range(256)])
    for w in range(256):
        p,m=assay(tree,w);by.setdefault((m,w&m,p),[]).append(w)
    total=0.
    for f,k in [(0,1),(255,2)]:
        groups=[];support=set()
        for (m,v,p),ws in by.items():
            if not sum(law[w] for w in ws):continue
            z=sum(int(own[w]) for w in ws);ref=0
            for i in range(8):
                n=sum(int(own[w]) for w in ws if target[w]>>i&1)
                tie=(p^(255*((p>>j)&1)))>>i&1
                ref|=int(2*n>z or 2*n==z and tie)<<i
            ref^=f
            q=Counter()
            for w in ws:
                if law[w]:q[target[w]^f]+=int(law[w])
            support.update(w^ref for w in q)
            groups.append((ref,q))
        weights=[];vectors=[];baseline=np.zeros(256+len(groups))
        for i,(ref,q) in enumerate(groups):
            z=sum(q.values())
            for act in range(256):
                if any(t^act not in support for t in q):continue
                col=np.zeros(len(baseline))
                for t,n in q.items():col[t^act]=n/sum(law)
                col[256+i]=1
                vectors.append(col);weights.append((ref.bit_count()-act.bit_count())*z/(4*sum(law)))
                if act==ref:baseline+=col
        mat=np.stack(vectors,axis=1)
        res=linprog(-np.array(weights),A_eq=mat,b_eq=baseline,bounds=(0,None),method='highs')
        assert res.success and max(abs(mat@res.x-baseline))<1e-8
        # Remove normalization from LP rows. Reconstruct and check an exact
        # rational upper certificate, independent of solver status/tolerance.
        N=sum(law)
        dual=[Fraction(float(-u)*(1 if i<256 else N)).limit_denominator(10**6)
              for i,u in enumerate(res.eqlin.marginals)]
        from sympy import Matrix
        active=[];indices=sorted(support)
        for ref,q in groups:
            for act in range(256):
                if act==ref or any(t^act not in support for t in q):continue
                row=[4*(q.get(e^act,0)-q.get(e^ref,0)) for e in indices]
                rhs=(ref.bit_count()-act.bit_count())*sum(q.values())
                if abs(sum(x*-res.eqlin.marginals[e] for x,e in zip(row,indices))-rhs)<1e-7*sum(q.values()):
                    active.append(row+[rhs])
        if active:
            matrix,pivots=Matrix(active).rref()
            for n,col in enumerate(pivots):
                assert col<len(indices)
                dual[indices[col]]=Fraction(matrix[n,-1])-sum(Fraction(matrix[n,k])*dual[indices[k]]
                        for k in range(len(indices)) if k not in pivots)
        # Set each leaf multiplier from the faithful (feasible) column.
        for i,(ref,q) in enumerate(groups):
            dual[256+i]=-sum(n*dual[t^ref] for t,n in q.items())
        for i,(ref,q) in enumerate(groups):
            for act in range(256):
                if any(t^act not in support for t in q):continue
                bound=dual[256+i]+sum(n*dual[t^act] for t,n in q.items())
                assert bound>=Fraction((ref.bit_count()-act.bit_count())*sum(q.values()),4), (bound,ref,act)
        total-=k*res.fun/3
    return total
if __name__=='__main__':
    blocks=json.loads((HERE/'results.json').read_text())
    prior=json.loads((HERE.parent/'cycle-288/results.json').read_text());old=prior['stages'][-1]
    prev=json.loads((HERE.parent/'cycle-291/results.json').read_text())
    vals=[]
    for b in blocks:
        r=next(x for x in prev if x['seed']==b['seed'])
        br=next(x for x in prior['fresh'] if x['seed']==b['seed'] and x['method']=='uniform_completion')
        log=old['log']+br['log'];name=r['selected'].split('_')[0]
        if name=='reset':
            agent=Scientist()
            for w in r['adapt']:agent.archive[w]=agent.archive.get(w,0)+1
            a,_=package(agent,255)
        else:
            _,a,_,_=science(log+([(255,w) for w in r['adapt']] if name=='updated' else []),old['votes'])
        gains=[best_gain(a,j,exact_physical_weights().tolist()) for j in range(8)]
        vals.append(dict(seed=r['seed'],gains=gains))
    (HERE/'known-law.json').write_text(json.dumps(vals,indent=2)+'\n')
    from validation import rebuild
    retained=rebuild(old['log'],'uniform_completion',old['votes'])
    retained_gains=[best_gain(retained,j,exact_physical_weights().tolist()) for j in range(8)]
    base,paths,target,fit=prepare(retained,-1)
    opts=constructors(base,paths,-1)
    law=exact_physical_weights()
    for cue,f in enumerate((0,255)):
        def hist(name):return np.bincount(W^opts[name][:,cue]^f,weights=law,minlength=256)
        assert np.array_equal(hist('paired'),hist('faithful'))
    gain=sum(k*int((pop[opts['faithful'][:,i]]-pop[opts['paired'][:,i]])@law)
             for i,k in [(0,1),(1,2)])
    assert F(gain,12*int(sum(law)))==F(1,6)
    (HERE/'control.json').write_text(json.dumps(dict(original='1/6',anchored=retained_gains)))
    for r in vals:print(r)
