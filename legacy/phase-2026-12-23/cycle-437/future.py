"""Delayed scientific requests; share the acquisition, specialize only the decoder."""
from itertools import product
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-425'))
from frontier import TABLES,laws
HERE=Path(__file__).resolve().parent
trees=[(i,j,k) for i in range(8) for j in range(8) for k in range(8) if i not in (j,k)]
# Encoded two-answer transcript for each tree, panel.
out=np.array([2*TABLES[:,i]+np.where(TABLES[:,i],TABLES[:,k],TABLES[:,j])
              for i,j,k in trees],dtype=int)
indicator=np.eye(4)[out].transpose(0,2,1).reshape(-1,256)
ind=np.arange(len(trees))


def fit_scientist(fit,test):
    cache={}
    def leaf(i,u,j,v):
        key=tuple(sorted(((i,u),(j,v))))
        if key not in cache:
            mask=(TABLES[:,i]==u)&(TABLES[:,j]==v)
            w=(indicator@(fit*mask)).reshape(-1,4)
            guess=np.argmax(np.round(w,14),axis=1)
            audit=(indicator@(test*mask)).reshape(-1,4)
            cache[key]=w[ind,guess],audit[ind,guess],guess
        return cache[key]
    train=[]; held=[]; adaptive=[]; test_adaptive=[]; guesses=[]
    for i,j,k in trees:
        leaves=[leaf(i,u,j if u==0 else k,v) for u,v in product((0,1),repeat=2)]
        train.append(sum(a for a,b,g in leaves))
        held.append(sum(b for a,b,g in leaves))
        adaptive.append(sum(min(a) for a,b,g in leaves))
        test_adaptive.append(sum(min(b) for a,b,g in leaves))
        guesses.append([g.tolist() for a,b,g in leaves])
    return np.array(train),np.array(held),np.array(adaptive),np.array(test_adaptive),guesses


def select(matrix,visible):
    n=len(matrix)
    ub=np.column_stack((-matrix.T,np.ones(n)))
    eq=[[1]*n+[0]]
    fit=linprog([0]*n+[-1],A_ub=ub,b_ub=np.zeros(n),A_eq=eq,b_eq=[1])
    assert fit.success
    val=-fit.fun
    prior=-fit.ineqlin.marginals
    assert abs(max(matrix@prior)-val)<1e-7
    best=linprog(-matrix.mean(axis=1),A_ub=-matrix.T,b_ub=np.ones(n)*(-val+1e-10),
                 A_eq=[np.ones(n)],b_eq=[1])
    assert best.success
    def single(values):return np.eye(1,n,k=int(np.argmax(np.round(values,12)))).ravel()
    return {'private':single(matrix.mean(axis=1)),'universal':best.x,
            'visible':single(visible),'fixed':single(np.where(
             [j==k for i,j,k in trees],matrix.mean(axis=1),-1))}


def main():
    saved={}
    for name,fit in [('reset',np.ones(256)/256),('parent',laws[0]),('child',laws[1])]:
        M,T,V,W,guesses=fit_scientist(fit,laws[2])
        policies=select(M,V)
        saved[name]={}
        for label,w in policies.items():
            support=np.flatnonzero(w>1e-11)
            saved[name][label]=[dict(tree=trees[j],w=w[j],decode=guesses[j]) for j in support]
            print(name,label,'support',len(support),'fit mean,min,visible',*[round(x,7) for x in
                  ((w@M).mean(),min(w@M),w@V)],'test mean,min,visible',*[round(x,7) for x in
                  ((w@T).mean(),min(w@T),w@W)])
        # Control for new scientific information vs redesign of the gathering method.
        if name=='parent':prior=policies
        if name=='child':
            for key,w in prior.items():
                print('old acquisition with child decoder',key,round((w@T).mean(),7),round(min(w@T),7))
    (HERE/'scientists.json').write_text(json.dumps(saved,separators=(',',':')))


if __name__=='__main__':
    main()
