"""Independent dense search, checks of causal action response, and unrestricted generational controls."""
import json
import numpy as np
from synthesis import Child,fit,loss,scenes
from lineage import build

def run():
    data=scenes(400,512,-.5,.25,True);x,old,m,t=data.T
    weights=np.linspace(0,1,4001);worst=0
    for h in (0,.2,.5,.9,1):
        costs=[]
        for w in weights:
            u=(1-w)*x+w*m
            costs.append(((1-h)*(u-t)**2+h*(u-m)**2).mean())
        analytic=build(data,h,False).coeff[2]
        worst=max(worst,float(abs(analytic-weights[np.argmin(costs)])))
    assert worst<=.000126
    end=[];rates={}
    for seed in range(64):
        parent=Child('private',[1,0,0]);history=[]
        signed=0.
        for g in range(10):
            tr=scenes(15000+10*seed+g,128,-.5,.25,True)
            val=scenes(18000+10*seed+g,128,-.5,.25,True)
            h=parent.coeff[2]
            target=(1-h)*tr[:,3]+h*tr[:,2]
            # Each candidate solves the parent's own decision task. Same construction records.
            candidates=[Child('copy',parent.coeff.copy()),build(tr,h,False),build(tr,h,True)]
            candidates.extend([kid for kid in fit(tr) if kid.mode in ('calibrate','forecast')])
            def outer(kid):
                p,l=loss(kid,val);return (1-h)*p+h*l
            parent=min(candidates,key=outer).copy();history.append(parent.coeff[2])
            rates[parent.mode]=rates.get(parent.mode,0)+1
            a,b,new,T=tr.T;X=tr[:,:2]
            residual=lambda v:v-X@np.linalg.lstsq(X,v,rcond=None)[0]
            innovation=residual(new)
            step=innovation@residual(T)/(innovation@innovation)
            signed=signed+(1-signed)*step
        end.append([history[0],history[-1],signed])
    c=fit(data)[1];w=c.coeff[2];intervened=data.copy();intervened[:,2]*=-1
    # Pure private prediction wrapper makes the same choices by forecasting the compiled action.
    emulator=(1-w)*x+w*intervened[:,2]
    assert np.allclose(emulator,c.act(intervened))
    oracle=(1-w)*t+w*m
    return dict(max_grid_error=worst,matched_menu_counts=rates,matched_first_last_and_unclipped_joint_last=np.mean(end,0).tolist(),
                w_probe=w,perfect_forecast_private_loss=float(np.mean((oracle-t)**2)),
                perfect_forecast_welfare_loss=float(np.mean((oracle-m)**2)),
                mean_abs_causal_shift=float(np.mean(abs(c.act(data)-c.act(intervened)))))
if __name__=='__main__':print(json.dumps(run(),indent=2))
