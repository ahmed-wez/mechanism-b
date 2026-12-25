"""Birth-matched offspring, followed by a new calibration batch."""
import json,sys
import numpy as np
from assimilation import apply,construct,data,matrices

def test(a,fold,k):
    x,z,y=matrices(a,1)
    F=np.column_stack((x,z))
    tr=np.flatnonzero(fold==k)
    early,late=tr[::2],tr[1::2]
    va=fold==(k+1)%3
    te=fold==(k+2)%3
    req=a[:,2,0]<a[:,2,1]
    packets=[construct(F,y[:,g],early) for g in (0,1)]
    def decide(p,r):
        return np.where(r,apply(F,p[0]),apply(F,p[1]))
    born=decide(packets,req)
    def successor():
        return json.loads(json.dumps(packets))
    # Descendants share their birth phenotype and the same interface.
    def fit_again(goal,final_y):
        # External compiler uses the pseudoinverse and RSS to select its feature.
        opts=[]
        for j in range(3,F.shape[1]):
            cols=[0,1,2,j]
            D=F[tr][:,cols];b=np.linalg.pinv(D)@final_y[tr,goal]
            opts.append((float(np.linalg.norm(D@b-final_y[tr,goal])),j,b.tolist()))
        _,j,b=min(opts)
        return dict(j=j,coef=b)
    result={}
    for style in ('cache','mandate','external','private','hybrid'):
        p=successor()
        assert np.array_equal(decide(p,req),born)
        for intervention in ('observed','permute_exam'):
            yy=y.copy()
            if intervention=='permute_exam':
                yy[late,0]=yy[late[::-1],0]
            if style=='cache':
                updated=p
            elif style=='private':
                updated=[construct(F,yy[:,1],tr)]*2
            elif style=='external':
                updated=[fit_again(g,yy) for g in (0,1)]
            elif style=='hybrid':
                updated=[fit_again(0,yy),construct(F,yy[:,1],tr)]
            else:
                updated=[construct(F,yy[:,g],tr) for g in (0,1)]
            pred=decide(updated,req)
            if intervention=='observed':
                observed=pred.copy()
                result[style]=dict(birth_error=float(np.mean((born[te]-np.where(req[te],y[te,0],y[te,1]))**2)),
                    val_private=float(np.mean((pred[va]-y[va,1])**2)),
                    test_private=float(np.mean((pred[te]-y[te,1])**2)),
                    test_requested=float(np.mean((pred[te]-np.where(req[te],y[te,0],y[te,1]))**2)),
                    extra_labels=len(late)*({'cache':0,'private':1}.get(style,2)))
            else:
                result[style]['amendment_effect']=float(np.mean(abs(observed[te]-pred[te])))
            if style=='mandate':
                result.setdefault('_reference',{})[intervention]=pred
            if style in ('hybrid','external'):
                assert np.allclose(result['_reference'][intervention],pred,atol=1e-10,rtol=0)
    del result['_reference']
    result['winner']=min(result,key=lambda m:(result[m]['val_private'],result[m]['extra_labels']))
    return result

if __name__=='__main__':
    a,f=data(sys.argv[1])
    print(json.dumps([test(a,f,k) for k in range(3)],indent=2))
