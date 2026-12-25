"""Empirical cross-arm couplings. Supply the pinned public final_data.csv as argv[1]."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.optimize import linprog

def extreme(event):
    # n equally weighted observed trajectories vs m. Units of mass are 1/(n*m).
    n,m=event.shape
    rows,cols=np.where(event)
    left=np.arange(n)
    right=np.arange(n,n+m)
    src=n+m; sink=src+1
    r=np.r_[np.full(n,src),rows,right]
    c=np.r_[left,n+cols,np.full(m,sink)]
    v=np.r_[np.full(n,m),np.full(len(rows),min(n,m)),np.full(m,n)]
    graph=csr_matrix((v,(r,c)),shape=(sink+1,sink+1),dtype=np.int64)
    return maximum_flow(graph,src,sink).flow_value/(n*m)

def lp_check(event):
    n,m=event.shape
    A=lil_matrix((n+m,n*m))
    for i in range(n):A[i,i*m:(i+1)*m]=1
    for j in range(m):A[n+j,j::m]=1
    out=linprog(-event.astype(float).ravel(),A_eq=A.tocsr(),b_eq=np.r_[np.full(n,1/n),np.full(m,1/m)],bounds=(0,None))
    assert out.success
    assert abs(-out.fun-extreme(event))<1e-8

def run(path):
    d=pd.read_csv(path)
    d=d[d.Honors.eq(0)].copy()
    d['arm']=np.select([d.GPTBase.eq(1),d.GPTTutor.eq(1)],['base','tutor'],'control')
    assert not d.duplicated(['Student ID','Session']).any()
    assert d.groupby('Student ID')[['Class','Year','arm']].nunique().max().max()==1
    counts=d.groupby('Student ID').size()
    complete=d[d['Student ID'].isin(counts[counts==4].index)]
    result=dict(sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        raw_nonhonors_records=len(d),participants=len(counts),complete_people=len(complete)//4)
    wide=complete.pivot(index=['Year','arm','Student ID'],columns='Session',values=['Part2Tot','Part3Tot']).sort_index(axis=1)
    assert not wide.isna().any().any() and set(wide.columns.levels[1])=={1,2,3,4}
    result['complete_counts']={str(k):len(v) for k,v in wide.groupby(level=['Year','arm'])}
    results={}
    for a,b in [('base','control'),('tutor','control'),('tutor','base')]:
        pooled={};mean=np.zeros(2)
        for g,group in wide.groupby(level='Year'):
            x,y=[group.xs(arm,level='arm').to_numpy().reshape(-1,2,4) for arm in (a,b)]
            wt=len(group)/len(wide)
            mean+=wt*(x.mean(axis=(0,2))-y.mean(axis=(0,2)))
            delta=x[:,None]-y[None,:]
            for margin in (0,.10):
                eps=1e-9
                events=(delta[:,:,0,:]>margin+eps)&(delta[:,:,1,:]<-margin-eps)
                for k in (1,2,4):
                    mask=events.sum(axis=2)>=k
                    if g==11 and k==2 and margin==0:
                        lp_check(mask);lp_check(~mask)
                    lo,hi=1-extreme(~mask),extreme(mask)
                    key=f'margin_{margin}_at_least_{k}'
                    pooled[key]=pooled.get(key,np.zeros(2))+wt*np.array([lo,hi])
        results[a+' vs '+b]=dict(mean_difference=mean.tolist(),bounds={k:v.tolist() for k,v in pooled.items()})
    result['results']=results
    return result
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
