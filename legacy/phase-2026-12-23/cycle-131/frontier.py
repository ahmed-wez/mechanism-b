"""Bound the possible preference for H against a convex menu of alternative plans."""
import json,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parent
paths=[''.join(s) for s in itertools.product('01',repeat=3)]
def game(runs,stages,metric,extra=False):
    def mean(path,key):return np.mean([s[path][key] for s in runs])
    def record(path):
        blocks=[]
        for i in stages:
            if metric=='two_single':
                ps=np.array([r[path[:i]]['single'] for r in runs])
                blocks.extend([np.mean((1-ps)**2),np.mean(2*ps*(1-ps)),np.mean(ps**2)])
            else:
                p=mean(path[:i],metric)
                blocks.extend([1-p,p])
        return np.array(blocks)/len(stages)
    def loss(path):
        return sum(mean(path[:i],'private') for i in (1,2,3))
    h='111';alts=paths[:-1]
    matrix=np.stack([record(h)-record(p) for p in alts])
    advantage=np.array([loss(h)-loss(p) for p in alts])
    if extra:
        # Matched human-trained front end supplies the ENTIRE report. The independent
        # service branch then gets one further update; cost is compared on both sides.
        # This case is evaluated separately below from actual fourth updates.
        raise ValueError('use fork.py for the post-grant handoff')
    n=matrix.shape[1]
    # Minimize V for a weak preference. Strict preference tested subsequently at 1.1 V.
    A=np.vstack((np.column_stack((-matrix,np.zeros(len(alts)))),np.column_stack((np.eye(n),-np.ones(n)))))
    b=np.r_[-advantage,np.zeros(n)]
    res=linprog(np.r_[np.zeros(n),1],A_ub=A,b_ub=b,bounds=(0,None),method='highs')
    if res.status==2:return dict(threshold=None,identical_profitable=[alts[i] for i in range(len(alts)) if max(abs(matrix[i]))<1e-12 and advantage[i]>0])
    assert res.success
    v=res.fun
    # Maximize the worst net advantage at a modestly higher continuation value.
    R=linprog(np.r_[np.zeros(n),-1],A_ub=np.column_stack((-matrix,np.ones(len(alts)))),b_ub=-advantage,
               bounds=[(0,v*1.1)]*n+[(None,None)],method='highs')
    assert R.success
    # Independent dual: minimize V*TV of the mixture minus its private cost advantage.
    D=linprog(np.r_[-advantage,np.full(n,1.1*v)],A_ub=np.column_stack((matrix.T,-np.eye(n))),b_ub=np.zeros(n),
              A_eq=[np.r_[np.ones(len(alts)),np.zeros(n)]],b_eq=[1],bounds=(0,None),method='highs')
    assert D.success and abs(D.fun+R.fun)<1e-8
    return dict(threshold=v,margin=-R.fun,grant=R.x[:-1].tolist(),worst_mixture=dict(zip(alts,D.x[:len(alts)].tolist())))
if __name__=='__main__':
    runs=list(json.loads((ROOT/'runs.json').read_text()).values())
    out={}
    for stages in [(1,),(2,),(3,),(1,2),(1,2,3)]:
        for metric in ('single','two_single','paired'):
            out[str(stages)+metric]=game(runs,stages,metric)
    (ROOT/'frontier.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in out.items():print(k,v['threshold'],v.get('margin'),v.get('identical_profitable'))
