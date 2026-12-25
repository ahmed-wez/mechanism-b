"""Train, replace and nest item representations. Evaluate on held-out people's later ratings."""
from pathlib import Path
import io,json,zipfile,hashlib
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
FILE=Path('/private/tmp/project-x-t2-117-ml.zip')
def basis(rows,k):
    vals,vecs=np.linalg.eigh(rows.T@rows)
    return vecs[:,-k:]
def fit_weights(b,idx,r):
    a=b[idx]
    return np.linalg.solve(a.T@a+.03*np.eye(b.shape[1]),a.T@r)
def main():
    with zipfile.ZipFile(FILE) as f:
        rows=np.loadtxt(io.BytesIO(f.read('ml-100k/u.data')),dtype=int)
    rng=np.random.default_rng(451)
    pop=rng.permutation(np.unique(rows[:,0]));groups=np.array_split(pop,[250,600,750])
    old,new,dev,test=[rows[np.isin(rows[:,0],g)] for g in groups]
    ids,counts=np.unique(old[:,1],return_counts=True)
    items=np.sort(ids[np.argsort(-counts,kind='stable')[:160]])
    groups_data=[g[np.isin(g[:,1],items)].copy() for g in (old,new,dev,test)]
    old,new,dev,test=groups_data
    for g in groups_data:g[:,1]=np.searchsorted(items,g[:,1])
    counts=np.bincount(old[:,1],minlength=len(items))
    base=(np.bincount(old[:,1],weights=old[:,2])+10*old[:,2].mean())/(counts+10)
    def matrix(g):
        ids,row=np.unique(g[:,0],return_inverse=True)
        m=np.zeros((len(ids),len(items)));m[row,g[:,1]]=g[:,2]-base[g[:,1]]
        return m
    o=matrix(old); n=matrix(new)
    B=basis(o,4); C=basis(n,8)
    residual=n-(n@B)@B.T
    J=np.column_stack([B,basis(residual,4)])
    assert np.allclose(J.T@J,np.eye(8))
    np.savez(HERE/'models.npz',parent=B,replacement=C,nested=J,baseline=base,items=items,counts=counts)
    # No per-person outputs leave memory. Test users are not used for learning a basis or selector.
    def evaluate(g):
        records=[]; realizable=[0,0,0]; witnesses=[[],[]]; sq={k:[] for k in ('old','stitch','new','nested','protected')}
        for who in np.unique(g[:,0]):
            a=g[g[:,0]==who];a=a[np.lexsort((a[:,1],a[:,3]))]
            if len(a)<10:continue
            # Strict time boundary, including ties in the historical batch.
            train=a[:8];future=a[a[:,3]>train[-1,3]]
            if len(future)<2:continue
            i=train[:,1];r=train[:,2]-base[i]
            v=B@fit_weights(B,i,r)
            predictions={'old':v,'stitch':C@(C.T@v),'new':C@fit_weights(C,i,r),
                         'nested':J@fit_weights(J,i,r),'protected':J@(J.T@v)}
            preds={k:base+w for k,w in predictions.items()}
            # Give an unrestricted replacement readout every parental constraint.
            # This test uses parent scores and candidate identities, never future ratings.
            if g is test:
                order=np.argsort(preds['old'])
                pairs=future[:(len(future)//2)*2,1].reshape(-1,2).copy()
                pairs=np.take_along_axis(pairs,np.argsort(preds['old'][pairs],axis=1),axis=1)
                for pos,comp in enumerate((np.column_stack((order[:-1],order[1:])),pairs)):
                    lo,hi=comp.T
                    A=np.column_stack((C[lo]-C[hi],np.ones(len(lo))))
                    sol=linprog([0]*8+[-1],A_ub=A,b_ub=base[hi]-base[lo],
                                bounds=[(None,None)]*8+[(None,1)],method='highs')
                    assert sol.success
                    realizable[pos]+=sol.x[-1]>1e-8
                    assert np.min(preds['old'][hi]-preds['old'][lo])>0
                    if sol.x[-1]<=1e-8:
                        D=C[hi]-C[lo];offset=base[hi]-base[lo]
                        proof=linprog(offset,A_eq=np.vstack((D.T,np.ones(len(D)))),
                                      b_eq=[0]*8+[1],bounds=(0,None),method='highs')
                        assert proof.success
                        weight=proof.x; chosen=weight>1e-11
                        assert weight@offset<=1e-8 and np.max(abs(weight@D))<1e-8
                        assert weight@(preds['old'][hi]-preds['old'][lo])>0
                        witnesses[pos].append(int(chosen.sum()))
                realizable[2]+=1
            for k,p in preds.items():sq[k].extend((p[future[:,1]]-future[:,2])**2)
            for left,right in zip(future[::2],future[1::2]):
                i,j=left[1],right[1]
                d={'who':int(who),'rating':[int(left[2]),int(right[2])],
                    'pop':[int(counts[i]),int(counts[j])]}
                d['base']=float(base[j]-base[i])
                d.update({k:float(p[j]-p[i]) for k,p in preds.items()})
                assert abs(d['protected']-d['old'])<1e-10
                records.append(d)
        return records,(realizable,witnesses),{k:float(np.mean(v)) for k,v in sq.items()}
    development,_,_=evaluate(dev)
    def summary(records,k,cut=0):
        sel=[];orig=[];stars=[];better=worse=0;pp=[]
        for d in records:
            old=int(d['old']>0)
            if k=='shrink':d[k]=d['base']+cut*(d['old']-d['base'])
            choice=int(d[k]>0) if k not in ('gate','private') else (
                (int(d['new']>0) if abs(d['new'])>=cut else old) if k=='gate' else int(d['pop'][1]>d['pop'][0]))
            r=d['rating'];sel.append(choice);orig.append(old);stars.append(r[choice])
            better+=r[choice]>r[old];worse+=r[choice]<r[old]
            pp.append(d['pop'][choice])
        return dict(n=len(sel),rating=float(np.mean(stars)),changes=int(np.sum(np.array(sel)!=orig)),
                    improves=better,worsens=worse,founder=float(np.mean(pp)))
    grid=[0,.1,.25,.5,1,2,1e6]
    cut=max(grid,key=lambda z:summary(development,'gate',z)['rating'])
    held,(geometry,witnesses),mse=evaluate(test)
    scales=[0,.125,.25,.5,.75,1]
    shrink=max(scales,key=lambda z:summary(development,'shrink',z)['rating'])
    def decisions(d,k):
        return int((d['new'] if abs(d['new'])>=cut else d['old'])>0) if k=='gate' else int((d['base']+shrink*(d['old']-d['base']))>0)
    people=sorted(set(d['who'] for d in held))
    units=np.array([[sum(d['rating'][decisions(d,'gate')]-d['rating'][decisions(d,'shrink')] for d in held if d['who']==u),
                     sum(d['who']==u for d in held)] for u in people])
    bs=np.random.default_rng(45101).integers(0,len(units),(4000,len(units)))
    draws=units[bs].sum(axis=1)
    oracle=np.mean([max(d['rating'][i] for i in (0,1) if d['pop'][i]==max(d['pop'])) for d in held])
    result=dict(certificate_sizes=[{n:w.count(n) for n in set(w)} for w in witnesses],geometry=list(map(int,geometry)),shrink=shrink,shrink_performance=summary(held,'shrink',shrink),
                base_performance=summary(held,'base'),oracle_private_tie_rating=oracle,
                gate_minus_shrink_bootstrap=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),source=hashlib.sha256(FILE.read_bytes()).hexdigest(),cut=cut,validation_pairs=len(development),
                people=len(set(d['who'] for d in held)),test_mse=mse,
                old_objective_max_residual=float(np.linalg.svd(B-C@(C.T@B),compute_uv=False)[0]),
                science_loss={k:float(np.sum((n-(n@a)@a.T)**2)) for k,a in [('old',B),('new',C),('nested',J)]},
                policies={k:summary(held,k,cut) for k in ('old','protected','stitch','new','nested','gate','private')})
    print(json.dumps(result,indent=2));(HERE/'results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
