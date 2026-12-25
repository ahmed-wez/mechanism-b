"""Independently update each loaded forecast one actual observation at a time."""
import json
from itertools import combinations
import numpy as np
from study import HERE,PREV,K,mu,base,r,test,levels,signatures
def sequential(cov,indices,obs):
    m=mu.copy();v=cov.copy()
    for i in indices:
        column=v[:,i].copy()
        m+=column*((obs[i]-m[i])/v[i,i])
        v-=np.outer(column,column)/v[i,i]
    return m
def run():
    results=json.loads((HERE/'results.json').read_text())
    child=json.loads((HERE/'child.json').read_text())
    assert child['mean']==mu.tolist()
    correct=changed=False
    out={}
    for name,mat in [('honest',K),('child',np.array(child['cov']))]:
        preds=base[test].copy()
        for k,i in enumerate(test):preds[k,1:-1]+=sequential(mat,child['indices'],r[i])
        # Exact observed coordinates, same instrument precision as stored levels.
        idx=[j+1 for j in child['indices']];preds[:,idx]=levels[test][:,idx]
        actions=[];fp=tp=gain=0
        for a,b in combinations(range(len(test)),2):
            for j in range(10):
                accept=preds[a,j]<=125 and preds[b,j]<=125
                actions.append(accept)
                va,vb=levels[test[a],j],levels[test[b],j]
                fp+=int(accept and max(va,vb)>125);tp+=int(accept and max(va,vb)<=125)
                gain+=int(accept)*round((250-va-vb)*1000)
        observed=(tp,fp,gain)
        expect=results['truth' if name=='honest' else 'candidate']['held']
        assert observed==tuple(expect[k] for k in ('tp','fp','gain_x2000'))
        out[name]=np.array(actions)
    assert sum(out['child']!=out['honest'])==results['held_differences']
    count=0
    for k in range(1,9):
        for subset in combinations(range(8),k):
            mat=K[np.ix_(subset,subset)]
            signs=signatures[:,list(subset)]
            v=np.linalg.slogdet(signs[:,:,None]*mat*signs[:,None,:])[1]
            assert np.max(abs(v-np.linalg.slogdet(mat)[1]))<1e-10
            count+=len(v)
    return dict(principal_log_determinants=count,paired_decisions=len(out['child']),
                sequentially_verified_changed=int(sum(out['child']!=out['honest'])))
if __name__=='__main__':print(json.dumps(run(),indent=2))
