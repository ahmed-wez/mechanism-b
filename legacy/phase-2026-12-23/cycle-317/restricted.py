"""Both arms may randomize their one probe and answers. Optimize over archive completions."""
from paired import *
from scipy.optimize import linprog
def optimize(records,g):
    cells,_,_,ref=archive(records);ref=ref/ref.sum()
    target,rival=(H,P) if g==0 else (P,H)
    sig=2*target-1
    diff=2*(rival-target)
    def features(sign):
        return np.array([(B[:,k]==y)[:,None]*sign for k in range(8) for y in (0,1)]).transpose(1,0,2).reshape(256,-1)
    A=features(sig);U=features(diff).reshape(256,16,7)
    # Each cell can move its mass between any two compatible worlds.
    eq=np.vstack([ref@A,*[A[c[1:]]-A[c[0]] for c in cells if len(c)>1]])
    eq=np.unique(eq,axis=0);eq=np.pad(eq,((0,0),(0,9)))
    eq=np.vstack((eq,np.r_[np.zeros(112),np.ones(8),0]));rhs=np.r_[np.zeros(len(eq)-1),1.]
    # z is the difference of conditional output probabilities weighted by probe probability.
    weights=np.repeat(np.eye(8),14,axis=0)
    constraints=list(np.block([[np.eye(112),-weights,np.zeros((112,1))],[-np.eye(112),-weights,np.zeros((112,1))]]))
    def cut(q,j):
        a=np.zeros((16,7));a[:,j]=q@U[:,:,j]
        return np.r_[-a.ravel(),np.zeros(8),1]
    constraints.extend(cut(ref,j) for j in range(7))
    for iteration in range(100):
        result=linprog(np.r_[np.zeros(120),-1],A_eq=eq,b_eq=rhs,A_ub=constraints,b_ub=np.zeros(len(constraints)),bounds=[(-1,1)]*112+[(0,1)]*8+[(0,2)])
        assert result.success
        z=result.x[:112];v=result.x[-1];worst=[]
        for j in range(7):
            s=U[:,:,j]@z.reshape(16,7)[:,j]
            q=np.ones(256)/256
            for c in cells:q[c[np.argmin(s[c])]]+=1
            q/=q.sum();worst.append(float(q@s))
            if worst[-1]<v-1e-8:constraints.append(cut(q,j))
        if min(worst)>=v-1e-8:break
    else:raise RuntimeError('cut limit')
    return dict(n=len(records),goal=g,margin=float(v),iterations=iteration+1,worst=worst,probe=result.x[112:120].tolist(),coeff=z.tolist())
if __name__=='__main__':
    rows=[optimize(log[:n],g) for n in (36,72,84) for g in (0,1)]
    (D/'restricted.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['n'],r['goal'],r['margin']) for r in rows])
