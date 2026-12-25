"""Independent complete finite-grid count using explicit per-feature least-squares models."""
from packets import *
def audit(a,f,k,w):
    x,z,y=matrices(a,1);tr=f==k;X=x[tr];Z=z[tr];p,e=y[tr,1],y[tr,0]
    L=np.tile(e[:,None],(1,len(states)))
    for b,(i,j) in enumerate(pairs(p,e)):
        flip=states[:,b]
        L[i,flip]=e[j];L[j,flip]=e[i]
    words=[];deltas=[];separation=[];abs_loss=0
    for u in np.unique([0,w,1]):
        Y=p[:,None]+u*(L-p[:,None])
        losses=[]
        for c in range(8):
            F=np.column_stack((X,Z[:,c]))
            prediction=F@(np.linalg.pinv(F)@Y)
            losses.append(np.mean((Y-prediction)**2,axis=0))
        losses=np.array(losses)
        diff=losses[menus[:,1]]-losses[menus[:,0]]
        separation.append(float(np.min(abs(diff))))
        words.append((diff<0).T)
        deltas.append(diff.T)
        # Omitting the packet, select the lower average training loss in each offered pair.
        regret=np.where(diff.mean(1)[:,None]<0,np.maximum(diff,0),np.maximum(-diff,0))
        abs_loss+=float(regret.mean())
    coded=np.packbits(np.column_stack(words),axis=1)
    D=np.column_stack(deltas)
    budgets={}
    for tol in (.001,.0001):
        # Two bitmasks per world encode mandatory answers under the loss tolerance.
        grouped={};clique=[];codes=[]
        for row in D:
            left=sum(1<<int(j) for j in np.flatnonzero(row>tol))
            right=sum(1<<int(j) for j in np.flatnonzero(row< -tol))
            if all((a&right) or (b&left) for a,b in clique):clique.append((left,right))
            for key,(a,b) in grouped.items():
                if not ((a&right) or (b&left)):
                    grouped[key]=(a|left,b|right);codes.append(key)
                    break
            else:
                codes.append(len(grouped));grouped[len(grouped)]=(left,right)
        actions=np.array([[bool(b & (1<<j)) for j in range(D.shape[1])] for a,b in grouped.values()])[codes]
        assert np.max(np.where(actions,np.maximum(D,0),np.maximum(-D,0)))<=tol
        budgets[str(tol)]=[len(clique),len(grouped)]
    return dict(tolerance_packet_bounds=budgets,count=len(np.unique(coded,axis=0)),min_mse_gap=min(separation),
                expected_no_packet_excess_training_mse=abs_loss/len(words))
if __name__=='__main__':
    a,f=data(sys.argv[1]);out=[audit(a,f,k,r['parent']['weight']) for k,r in enumerate(prior)]
    b=json.load(open('revision.json'))
    assert all(v['count']==s['2'] for v,s in zip(out,b))
    print(json.dumps(out,indent=2))
