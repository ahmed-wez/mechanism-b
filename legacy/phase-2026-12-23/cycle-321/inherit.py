"""Infer the required earnings transform, serialize it, and execute it in an unseen layout."""
from discovery import *
from fractions import Fraction as F
def synthesize():
    R=2*masks[:,B[:,0]==0]-7
    intended=np.stack([rworld[B[:,0]==0][:,c].prod(1) for c in indices[3]])
    ranks=[];coverage=[]
    for d in range(4):
        matrix=np.vstack([R.astype(float)**j for j in range(d+1)])
        rank=np.linalg.matrix_rank(matrix)
        ranks.append(int(rank));coverage.append(int(35+rank-np.linalg.matrix_rank(np.vstack([matrix,intended]))))
    assert coverage==[0,0,0,35]
    # Compile payoff transforms by interpolation on a fully known response grammar, not a world law.
    rr=rworld[B[:,0]==0];a=words[0]
    evaluation=rr@a;transform=[]
    for d in (1,2,3):
        wanted=sum((rr[:,c]*a[list(c)]).prod(1) for c in indices[d])
        coeff=np.linalg.lstsq(np.stack([evaluation**j for j in range(d+1)],axis=1),wanted,rcond=None)[0]
        frac=[F(float(v)).limit_denominator(100) for v in coeff]
        assert all(sum(x**j*v for j,v in enumerate(frac))==int(y) for x,y in zip(evaluation.tolist(),wanted))
        transform.append([(v.numerator,v.denominator) for v in frac])
    blob=json.dumps(dict(powers=transform,settings=list(range(64))),separators=(',',':')).encode()
    (D/'method.json').write_bytes(blob)
    return ranks,coverage
def main():
    ranks,cov=synthesize();method=json.loads((D/'method.json').read_bytes())
    # Exchange physical sites one and six after method compilation.
    w=laws()['majority_anchor'];indices0=np.arange(256);diff=(B[:,1]^B[:,6])
    w=w[indices0^(diff<<1)^(diff<<6)];q=w/w.sum();rows=[]
    for seed in range(24):
        inds=np.array(method['settings']);rng=np.random.default_rng(32199+seed)
        obs=masks[inds[:,None],rng.choice(256,size=(64,35),p=q)]
        h=np.array([(obs==a).sum(1) for a in range(8)]).T
        est={}
        for d,coef in enumerate(method['powers'],1):
            r=2*obs-7;values=sum(n/den*r**j for j,(n,den) in enumerate(coef))
            est[d]=design[d].T@values.mean(1)/64
        baseline,_=em(h,inds)
        l,k,a=plan(est);m=T[:,l]==-1;H=-T[:,:1]*T[:,1:]
        outside=np.where(-est[1]>1e-10,1,-1)
        # Rejecting jobs use an independent specimen with the same physical law.
        jointP=(q*m)@(a==T[:,1:]).mean(1)
        estimated_pairs=np.eye(8);estimated_pairs[0,1:]=est[1];estimated_pairs[1:,0]=est[1]
        for val,(i,j) in zip(est[2],indices[2]):estimated_pairs[i+1,j+1]=estimated_pairs[j+1,i+1]=val
        site=int(np.argmax(np.round(abs(estimated_pairs[:,1:]).sum(1),10)))
        outsideP=T[:,site,None]*np.where(estimated_pairs[site,1:]>=0,1,-1)
        rows.append(dict(learned=grade(w,est),old=grade(w,est,True),direct=grade(w,baseline),
                    full_founder=jointP+.5*(q@(outside==T[:,1:]).mean(1)),
                    outside_copy=jointP+.5*(q@(outsideP==T[:,1:]).mean(1))))
    out=dict(ranks=ranks,target_dimensions=cov,oracle=grade(w,marginal(w)),experiments=rows)
    (D/'inheritance.json').write_text(json.dumps(out,indent=2)+'\n')
    print(ranks,cov,out['oracle'],[np.mean([r[k][0] for r in rows]) for k in ('learned','old','direct')],
          [np.mean([r[k] for r in rows]) for k in ('full_founder','outside_copy')])
if __name__=='__main__':main()
