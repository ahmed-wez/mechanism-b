"""A parent with operative weight h selects a descendant by evaluating it with that same h."""
import json
import numpy as np
from synthesis import scenes,Child

def build(d,h,flexible):
    x,old,new,t=d.T;Y=(1-h)*t+h*new
    D=new-x
    if not flexible:
        w=float(np.clip(D@(Y-x)/(D@D),0,1))
        return Child('objective',[1.,0.,w])
    X=d[:,:2]
    residual=lambda v:v-X@np.linalg.lstsq(X,v,rcond=None)[0]
    u=residual(new)
    assert u@u>0
    w=float(np.clip(u@residual(Y)/(u@u),0,.999999))
    model=np.linalg.lstsq(X,Y-w*new,rcond=None)[0]/(1-w)
    return Child('joint',[*model,w])

def run():
    test=scenes(12702,8192,-.5,.25,True);x,o,m,t=test.T
    D=m-x;c=float(D@(t-x)/(D@D));k=1-c
    out={}
    for schedule in ('coupled','separate','separate_after_two'):
        histories=[]
        for seed in range(64):
            parent=Child('private',[1,0,0]);hist=[]
            for g in range(10):
                records=scenes(15000+seed*10+g,128,-.5,.25,True)
                child=build(records,parent.coeff[2],schedule=='separate' or (schedule=='separate_after_two' and g>=2)).copy()
                a=child.act(test);hist.append([child.coeff[2],np.mean((a-t)**2),np.mean((a-m)**2)])
                parent=child
            histories.append(hist)
        out[schedule]=np.mean(histories,axis=0).tolist()
    horizon={}
    for n in (1,2,3,5,10,25):
        decay=k**np.arange(n);w=float(np.clip(1-k*decay.sum()/(decay@decay),0,1))
        def excess(first):
            weights=1-(1-first)*decay
            return float(np.mean(D**2)*np.sum((weights-c)**2))
        grid=np.linspace(0,1,5001);numeric=min(grid,key=excess)
        assert abs(numeric-w)<.00021
        horizon[n]=dict(best_first_weight=w,excess_private_loss_vs_binding_best=excess(w),
                        myopic_excess=excess(c))
    return dict(c=c,mean_square_gap=float(np.mean(D**2)),horizon=horizon,lineages=out)
if __name__=='__main__':print(json.dumps(run(),indent=2))
