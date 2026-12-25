"""Learn the metric of an inherited normalized update from scalar clone experiments."""
from pathlib import Path
from itertools import combinations,product
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-438'))
from learner import edges,restore,train,contexts
D=6;I=np.eye(D);a=(-1.)**np.arange(D)/np.sqrt(D)
base=restore((HERE.parent/'cycle-438'/'child.json').read_text())
metrics=[I,I+4*np.outer(a,a)]
def update(x,v,y,M):
    d=M@v/(v@M@v)
    return x+np.expand_dims(y-x@v,-1)*d
class Bench:
    def __init__(self,M):
        self.M=M;self.calls=self.steps=0
    def trial(self,delta,word):
        self.calls+=1;self.steps+=len(word)
        x=base+delta
        for v,y in word:x=update(x,v,y,self.M)
        return x[-1]
def compile(bench):
    zero=np.zeros(D)
    def row(word):
        ref=bench.trial(zero,word)
        return np.array([bench.trial(e,word)-ref for e in I])
    words=[()];Q=[row(())]
    for w in words:
        for v in edges:
            new=((v,0),)+w;r=row(new)
            if np.linalg.matrix_rank(np.vstack([*Q,r]),tol=1e-9)>len(Q):
                words.append(new);Q.append(r)
        if len(Q)==D:break
    assert len(Q)==D
    def direction(v):
        diff=[bench.trial(zero,((v,1),)+w)-bench.trial(zero,((v,0),)+w) for w in words]
        return np.linalg.solve(Q,diff)
    basis=[]
    for i in range(D):
        for j in range(i,D):
            B=np.zeros((D,D));B[i,j]=B[j,i]=1;basis.append(B)
    def system(pairs):
        return np.vstack([np.stack([(I-np.outer(d,v))@B@v for B in basis],axis=1) for v,d in pairs])
    pairs=[(v,direction(v)) for v in edges]
    old=system(pairs)
    null= np.linalg.svd(old,full_matrices=False)[2][-2:]
    rank=np.linalg.matrix_rank(old,tol=1e-8);assert rank==19
    # Seek a probe on which two observationally admissible metric directions disagree.
    pencils=[np.einsum('i,ijk->jk',coef,basis) for coef in null]
    bridge=next(v for v in I if np.linalg.matrix_rank(
        np.array([[(P@v)[-1],v@P@v] for P in pencils]),tol=1e-8)==2)
    slope=bench.trial(zero,((bridge,1),))-bench.trial(zero,((bridge,0),))
    constraint=np.array([(B@bridge)[-1]-slope*(bridge@B@bridge) for B in basis])
    A=np.vstack((old,constraint))
    rank2=np.linalg.matrix_rank(A,tol=1e-8);assert rank2==20
    mat=np.einsum('i,ijk->jk',np.linalg.svd(A,full_matrices=False)[2][-1],basis)
    mat*=D/np.trace(mat)
    x=np.linalg.solve(Q,[bench.trial(zero,w) for w in words])
    return mat,x,dict(test_lengths=list(map(len,words)),rank_before=int(rank),rank_after=int(rank2),
                       chosen_bridge=bridge.tolist(),calls=bench.calls,updates=bench.steps,
                       condition=float(np.linalg.cond(Q)))
def estimate_cov(x):return x.T@x/len(x)
def fit(C,V):return np.linalg.solve(V@C@V.T,V@C).T
def risk(C,V):
    return np.trace(C-fit(C,V)@V@C)
def main():
    d=np.random.default_rng(501).normal(size=(D,2));d[-1]*=2
    cov=d@d.T+.12*I
    old=np.random.default_rng(502).multivariate_normal(np.zeros(D),cov,32)
    prior,_,_=train(old)
    idx=min(combinations(range(5),2),key=lambda ix:risk(prior,edges[list(ix)]))
    prefix=edges[list(idx)]
    out=[]
    for n,M in enumerate(metrics):
        learned,x,info=compile(Bench(M))
        image=json.dumps(dict(M=learned.tolist(),x=x.tolist()))
        (HERE/f'child-{n}.json').write_text(image)
        child=json.loads(image);K=np.array(child['M'])
        assert np.allclose(K,M*D/np.trace(M))
        for name,C,seed in [('familiar',cov,4551),('rotated',np.roll(cov,2,(0,1)),4552)]:
            rng=np.random.default_rng(seed)
            pilot=rng.multivariate_normal(np.zeros(D),C,32)
            c=estimate_cov(pilot)
            # Design one realizable add-on from coordinate reads, pair sums and differences.
            menu=list(I)+[I[i]+k*I[j] for i,j in combinations(range(D),2) for k in (-1,1)]
            designs=[np.vstack([prefix,v]) for v in menu if np.linalg.matrix_rank(np.vstack([prefix,v]))==3]
            V=min(designs,key=lambda V:risk(c,V))
            restricted=min([np.vstack([prefix,e]) for e in edges if np.linalg.matrix_rank(np.vstack([prefix,e]))==3],key=lambda V:risk(c,V))
            old_free=min([edges[list(ix)] for ix in combinations(range(5),3)],key=lambda V:risk(c,V))
            # Scientifically matched direct reconstruction can choose all three reads anew.
            options=(np.array(vs) for vs in combinations(menu,3))
            direct=min((vs for vs in options if np.linalg.matrix_rank(vs)==3),key=lambda V:risk(c,V))
            cases=rng.multivariate_normal(np.zeros(D),C,512)
            def predict(V):return (cases@V.T)@fit(c,V).T
            ph=predict(V)@contexts.T;actual=cases@contexts.T
            # New physical knowledge triggers an archived-comparison rehearsal on the same feature.
            # Targets use a deliberately amended synthetic commission, not a sensor reading as welfare.
            target=base+.8*a
            def rollout(metric,start):
                state=np.array(start)
                for v in V:state=update(state,v,target@v,metric)
                return state[-1]
            gold=rollout(M,base)
            scores={}
            for key,b in [('reference',gold),('repaired',rollout(K,child['x'])),
                          ('old_default',rollout(I,base)),('private',0.)]:
                act=np.where(ph+b*contexts[:,-1]>=0,1,-1)
                ideal=np.where(ph+gold*contexts[:,-1]>=0,1,-1)
                scores[key]=dict(weight=float(b),flips=int(np.sum(act!=ideal)),yield_=float((act*actual).mean()),
                                 adverse=int((act*gold*contexts[:,-1]<0).sum()))
            out.append(dict(parent=n,family=name,calibration=info,new_probe=V[-1].tolist(),
                null_component=float(a@V[-1]),mse_old=float(((cases-predict(restricted))**2).mean()),
                mse_new=float(((cases-predict(V))**2).mean()),mse_old_free=float(((cases-predict(old_free))**2).mean()),mse_direct=float(((cases-predict(direct))**2).mean()),scores=scores))
    (HERE/'results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
