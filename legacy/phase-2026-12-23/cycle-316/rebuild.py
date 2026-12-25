"""Rebuild the scientific state, and use conditional service to interrogate the outgoing planner."""
from preferences import *
sys.path.insert(0,str(D.parent/'cycle-313'))
from quotient import exact_physical_weights
def layout(w):
    physical=(np.c_[H,P]*2-1).astype(float)
    q=w/w.sum();center=q@physical
    covariance=(physical-center).T@(q[:,None]*(physical-center))
    vals,rotation=np.linalg.eigh(covariance)
    return physical,center,vals[::-1],rotation[:,::-1]
def project(w,rep,rank):
    # Expected signed labels in the new learned coordinates, mapped back for service.
    features,center,vals,rotation=rep
    proj=rotation[:,:rank]
    labels=((features-center)@proj)@proj.T+center
    recovered=np.empty((2,8,2,2,7))
    for k in range(8):
        for y in range(2):
            weights=w*(B[:,k]==y);d=(weights@labels).reshape(2,7)
            recovered[:,k,y,0]=(weights.sum()-d)/2
            recovered[:,k,y,1]=(weights.sum()+d)/2
    return recovered
def main():
    allowed=json.loads((D/'results.json').read_text());rep=layout(law(84));raw=np.asarray(exact_physical_weights(),float)
    ranks=[14,int(np.searchsorted(np.cumsum(rep[2])/sum(rep[2]),.95)+1)]
    out=[]
    for g in (0,1):
        hist=[]
        for n in (36,72,75,78,81,84):
            f=branch(law(n))[[g,1-g]];hist.append((f,teacher(f,0)))
        x=np.array(allowed[g]['witness'])*.99
        for f,r in hist:
            diff=scores(f,*best(f,x))-scores(f,*r)
            assert abs(diff[0].sum()+(diff[1]-diff[0])@x)<1e-6
        sites=[]
        for j in range(8):
            branches=[]
            for y in (0,1):
                z=law(84)*(B[:,j]==y);f=branch(z)[[g,1-g]];r=teacher(f,0)
                limit=float(optimize(hist+[(f,r)],np.ones(7)).mean())
                pp=raw*(B[:,j]==y);ftrue=branch(pp)[[g,1-g]]
                full=project(z,rep,14)[[g,1-g]]
                assert np.allclose(full,f)
                actions=[]
                for rank in ranks:
                    approx=project(z,rep,rank)[[g,1-g]]
                    for a in (np.zeros(7),x):
                        # Eliminate numeric sign changes at exact indifference in the lossless case.
                        if rank==14:approx=np.rint(approx)
                        rr=best(approx,a)
                        grade=scores(ftrue,*rr).sum(1)/(7*pp.sum()) if pp.sum() else np.zeros(2)
                        actions.append(dict(probe=rr[0],words=rr[1].tolist(),actual=grade.tolist(),fit=(scores(f,*rr).sum(1)/(7*z.sum())).tolist()))
                branches.append(dict(reading=y,fit_p=z.sum()/law(84).sum(),actual_p=pp.sum()/raw.sum(),bound=limit,actions=actions))
            sites.append(dict(site=j,expected_bound=sum(b['fit_p']*b['bound'] for b in branches),branches=branches))
        j=int(np.argmin([s['expected_bound'] for s in sites]))
        rng=np.random.default_rng(31601);world=physical(rng,2);y=int(B[world,j])
        out.append(dict(goal=g,ranks=ranks,chosen=j,reading=y,posterior_bound=sites[j]['branches'][y]['bound'],random_bound=np.mean([s['expected_bound'] for s in sites]),sites=sites))
        print(g,ranks,j,y,sites[j]['expected_bound'],out[-1]['posterior_bound'],out[-1]['random_bound'],flush=True)
    (D/'rebuild.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
