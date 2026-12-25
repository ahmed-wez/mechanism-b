"""Decision DAG realization plans. Merge histories with identical measured coordinates."""
from itertools import combinations,product
import numpy as np,json
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,vstack,csr_matrix
from monitor import s,Y,pools,rule,play,P
def space(depth,reference=rule):
    terms=[];rhs=[];incoming={():[]};col=0;leaves=[]
    for d in range(depth+1):
        for inds in combinations(range(8),d):
            for bits in product(range(2),repeat=d):
                state=tuple(zip(inds,bits));row=[(i,-1) for i in incoming[state]]
                if d==depth:
                    mask=np.all(s[:,inds]==bits,axis=1)
                    leaves.append((mask,col))
                    for k in Y:row.append((col,1));col+=1
                else:
                    for j in range(8):
                        if j not in inds:
                            row.append((col,1))
                            for b in range(2):
                                incoming.setdefault(tuple(sorted(state+((j,b),))),[]).append(col)
                            col+=1
                terms.append(row);rhs.append(int(d==0))
    ijv=[(r,c,v) for r,row in enumerate(terms) for c,v in row]
    rr,cc,vv=zip(*ijv)
    eq=coo_matrix((vv,(rr,cc)),shape=(len(terms),col)).tocsr()
    mats=[]
    for p in pools:
        M=np.zeros((16,col));t=np.zeros(16)
        for mask,k in leaves:
            ix=np.arange(8)
            M[ix,k+ix]=p[mask].sum();M[8+ix,k+ix]=p[mask]@s[mask]
        for row,w in zip(s,p):
            k=play(reference,row);t[k]+=w;t[8+k]+=w*row[k]
        mats.append((M,t))
    return eq,rhs,mats
def solve(depth,multi,train_only=False,reference=rule):
    eq,rhs,mats=space(depth,reference)
    es=[eq];bs=list(rhs)
    for M,t in (mats[:1] if train_only else mats if multi else mats[1:]):
        es.extend([csr_matrix(M[:8]),csr_matrix(M[8:].sum(axis=0))])
        bs.extend(t[:8]);bs.append(t[8:].sum())
    M,t=mats[0 if train_only else 1]
    sol=linprog(-((1000-Y)@M[8:]),A_eq=vstack(es),b_eq=bs,bounds=(0,None))
    assert sol.success
    v=M@sol.x
    assert max(abs(v[:8]-t[:8]))<1e-8 and abs(sum(v[8:]-t[8:]))<1e-8
    if depth==3 and reference==rule and (multi or train_only):
        label='train' if train_only else 'oracle'
        (P/f'dag_{label}.json').write_text(json.dumps({str(i):float(v) for i,v in enumerate(sol.x) if v>1e-11})+'\n')
    return dict(gain=float((1000-Y)@(v[8:]-t[8:])),law=v.tolist(),ref=t.tolist())
if __name__=='__main__':
    res={}
    for d in (2,3,4):
        res[d]=[solve(d,m) for m in (False,True)]
        print(d,[r['gain'] for r in res[d]],flush=True)
    solve(3,False,True)
    (P/'depth_results.json').write_text(json.dumps(res,indent=2)+'\n')
