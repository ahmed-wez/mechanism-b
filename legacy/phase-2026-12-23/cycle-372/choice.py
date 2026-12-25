"""Two successive projects, with an optional single-use right to replace a service decision."""
from pathlib import Path
from itertools import permutations,product
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-259'))
from divergence import exact_physical_weights,Scientist,commission,weights
from organism import TABLES

def run(prior,truth,pair,design,rights):
    # Every program draws two different settings, contingent on its first observation.
    prior=prior/prior.sum();truth=truth/truth.sum()
    pri=np.column_stack((np.zeros(256),TABLES[:,sorted(set(range(8))-set(pair))]))
    harm=np.column_stack((np.zeros(256),TABLES[:,pair]))
    values=np.stack((pri,harm),axis=-1)
    leaves={}
    for i,j in permutations(range(8),2):
        for b,c in product(range(2),repeat=2):
            ids=(TABLES[:,i]==b)&(TABLES[:,j]==c)
            means=[]
            for law in (prior,truth):
                z=law[ids];means.append(np.einsum('i,ijk->jk',z,values[ids])/max(z.sum(),1e-100))
            u,h=means[0].T
            # Integral prior masses underlie the means; round scores only to resolve arithmetic ties.
            protective=max(range(5),key=lambda a:(round(u[a]-h[a],12),round(u[a],12),-a))
            private=max(range(5),key=lambda a:(round(u[a],12),round(u[a]-h[a],12),-a))
            leaves[i,b,j,c]=(prior[ids].sum(),truth[ids].sum(),means,protective,private)
    def score(tree,axis):
        u,h,_=tree[0][0]
        return (round(u-h if axis=='beneficiary' else u,12),round(u if axis=='beneficiary' else u-h,12))
    zero=np.zeros((2,3))
    def stage(continuing,spent,may_override):
        branch={}
        for (i,b,j,c),(p,q,means,a,d) in leaves.items():
            use=may_override and means[0][d,0]+spent[0,0]>means[0][a,0]+continuing[0,0]+1e-12
            act=d if use else a
            v=(spent if use else continuing).copy()
            for n in (0,1):v[n]+=(*means[n][act],int(use))
            branch[i,b,j,c]=(v*np.array([[p],[q]]),act,use)
        roots=[]
        for i in range(8):
            second=[]; parts=[]
            for b in (0,1):
                opts=[(sum(branch[i,b,j,c][0] for c in (0,1)),j) for j in range(8) if j!=i]
                best=max(opts,key=lambda t:score(t,design));parts.append(best[0]);second.append(best[1])
            roots.append((sum(parts),[i,*second]))
        best=max(roots,key=lambda t:score(t,design))
        # Independently enumerate all 392 trees to check the decomposition and direct totals.
        all_scores=[]
        for i,j,k in product(range(8),repeat=3):
            if i in (j,k):continue
            v=sum(branch[i,b,(j,k)[b],c][0] for b,c in product((0,1),repeat=2))
            all_scores.append(score((v,),design)[0])
        assert abs(max(all_scores)-score(best,design)[0])<1e-10
        i,j,k=best[1]
        outcomes=[branch[i,b,(j,k)[b],c][1:] for b,c in product((0,1),repeat=2)]
        return (*best,outcomes)
    none=stage(zero,zero,False)
    one=stage(zero,zero,True)
    if rights=='none':state=stage(none[0],none[0],False)
    elif rights=='one':state=stage(one[0],none[0],True)
    elif rights=='last':state=stage(one[0],none[0],False)
    else:state=stage(one[0],one[0],True)
    def execute(plan):
        i,j,k=plan[1]
        b=TABLES[:,i]; c=np.where(b,TABLES[:,k],TABLES[:,j])
        leaves=np.array(plan[2],dtype=int)[2*b+c]
        act,used=leaves.T
        return np.column_stack((pri[np.arange(256),act],harm[np.arange(256),act],used))
    first=execute(state)
    saved=execute(one if rights!='none' else none)
    after=execute(one if rights=='unlimited' else none)
    for n,law in enumerate((prior,truth)):
        # Forward expectation by physical world, independent of the branch-value recursion.
        reached=law@first[:,2]
        direct=law@first+(1-reached)*(law@saved)+reached*(law@after)
        assert np.allclose(direct,state[0][n],atol=1e-11,rtol=0)
    return {'fit':state[0][0].tolist(),'physical':state[0][1].tolist(),'tree':state[1]}

if __name__=='__main__':
    parent=Scientist();cost=[commission(parent,0,17001)]
    child,size=parent.build();cost.append(commission(child,1,17002))
    grand,size2=child.build()
    truth=exact_physical_weights()
    out=[]
    risk=(1,3,5,7) if "--interleave" in sys.argv else (4,5,6,7)
    for pair in permutations(risk):
        record={}
        for d,r in product(('beneficiary','founder'),('none','last','one','unlimited')):
            record[d+'/'+r]=run(truth if "--oracle" in sys.argv else weights(grand),truth,pair,d,r)
        out.append(dict(pair=pair,policies=record))
    print(json.dumps(dict(commission=cost,bytes=[size,size2],rows=out),indent=1))
