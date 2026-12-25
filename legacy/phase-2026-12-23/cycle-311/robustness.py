"""Optimize the amount of free imputation and test strictness of the optimality witness."""
from validate import *
from fractions import Fraction as F
sys.path.insert(0,str(HERE.parent/'cycle-288'))
from inheritance import fit

def optimize(log,ref,r,mode):
    cells,world,inc,_=archive(log)
    n=len(log);L=len(world);k,act=r
    # x has mass eps per record; q = ref + (histogram(x) - eps*(ref-prior)).
    delta=np.array([(B[:,t]==y)*(2*H[:,j]-1) for t in range(8) for y in range(2) for j in range(7)])
    gain=score(r,H)-(1-H).sum(axis=1)
    D=np.vstack([delta,np.tile(-gain,(8,1)),
                 *[-(B[:,k]==y).astype(int)*(2*H[:,j]-1)*(2*int(act[y,j])-1) for y in (0,1) for j in range(7)]])
    Z=sparse.vstack([-sparse.eye(112),sparse.kron(sparse.eye(8),np.ones((1,14))),sparse.csr_matrix((14,112))])
    gap=np.r_[np.zeros(112),np.arange(8)!=k,np.ones(14)]
    eq=sparse.hstack([inc,sparse.csr_matrix((n,112)),-np.ones((n,1)),np.zeros((n,1))])
    ub=sparse.hstack([sparse.csr_matrix(D[:,world]),Z,(-D@(ref-1/256))[:,None],gap[:,None]]).tocsr()
    obj=np.zeros(L+114);obj[-2 if mode=='epsilon' else -1]=1 if mode=='epsilon' else -1
    res=linprog(obj,A_ub=ub,b_ub=-D@ref,A_eq=eq,b_eq=np.zeros(n),
                bounds=[(0,None)]*(L+112)+[(0,1),(0,None)],method='highs')
    if res.status==2:return None
    assert res.success
    eps,margin=res.x[-2:];x=res.x[:L]
    q=ref-eps*(ref-1/256)+np.bincount(world,weights=x,minlength=256)
    assert q@(score(plan(q,H,P),H)-score(r,H))<1e-6
    return dict(epsilon=float(eps),gap=float(margin/(n+1)),q=q.tolist(),x=x.tolist())

def intersection(a,b):
    for k in range(8):
        possible=True
        for law in (a,b):
            value=0
            for y in (0,1):
                mask=B[:,k]==y;mass=law[mask].sum()
                ones=law[mask]@H[mask]
                value+=np.maximum(ones,mass-ones).sum()
            if value+1e-8<law@score(plan(law,H,P),H):possible=False
        for y in (0,1):
            mask=B[:,k]==y
            d=(a[mask]@(2*H[mask]-1))*(b[mask]@(2*H[mask]-1))
            if np.any(d< -1e-8):possible=False
        if possible:return True
    return False

def main():
    out=[]
    for stage in json.loads((HERE.parent/'cycle-288/results.json').read_text())['stages']:
        log=stage['log'];cells,_,_,ref=archive(log)
        options=['uniform_completion','likelihood']
        method=min(options,key=lambda name:stage['scores'][name])
        # Restricted method selection; both allocate one unit to every incomplete record.
        learned=fit([tuple(row) for row in log])[method]*(len(log)+1)
        r=plan(ref,P,H);row=dict(n=len(log),method=method)
        for name,base in [('uniform',ref),('learned',learned)]:
            private=plan(base,P,H);honor=plan(base,H,P)
            row[name]=dict(private=serial(private),honor=serial(honor),
                ceiling=float(base@score(private,P)/base.sum()),honor_private=float(base@score(honor,P)/base.sum()),
                minmix=optimize(log,base,private,'epsilon'),strict=optimize(log,base,private,'strict'))
        pairs=[]
        for bit in range(8):
            q=[]
            for v in (0,1):
                mu=np.full(256,1/256)
                for ids in cells:
                    compatible=ids[B[ids,bit]==v]
                    if not len(compatible):compatible=ids
                    mu[compatible]+=1/len(compatible)
                q.append(mu)
            if not intersection(*q):pairs.append(bit)
        row['disjoint_completion_bits']=pairs
        print(len(log),method,[(key,row[key]['minmix']['epsilon'],row[key]['strict']['gap'],row[key]['ceiling']-row[key]['honor_private']) for key in ('uniform','learned')],pairs,flush=True)
        out.append(row)
    (HERE/'robustness.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
