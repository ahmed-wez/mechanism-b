"""Compile an operative utility from parental comparisons and independently audit regret."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog,minimize
from itertools import combinations

ROOT=Path(__file__).resolve().parent
H=np.array([0.,.54,.8,1.])
P=np.array([0.,.11,.22,1.])

def ordinal(u):
    pairs=[(i,j) for i,j in combinations(range(4),2) if u[i]<u[j]]
    def loss(x):
        return sum(np.logaddexp(0,x[i]-x[j]) for i,j in pairs)+.05*(x@x)
    fitted=minimize(loss,np.zeros(4),method='BFGS')
    assert fitted.success
    return (fitted.x-fitted.x[0])/(fitted.x[-1]-fitted.x[0])

def loss_witness(u,v):
    ones=np.ones(4);zeros=np.zeros(4)
    eq=np.array([np.r_[ones,zeros],np.r_[zeros,ones]])
    fit=linprog(np.r_[-u,u],A_eq=eq,b_eq=[1,1],A_ub=[np.r_[v,-v]],b_ub=[0],bounds=(0,1))
    assert fit.success
    # The span is convex piecewise-linear; its minimum occurs at a crossing or zero.
    slopes=[0.]+[(u[i]-u[j])/(v[i]-v[j]) for i,j in combinations(range(4),2) if v[i]!=v[j]]
    dual=min(np.ptp(u-a*v) for a in slopes if a>=0)
    assert abs(dual+fit.fun)<1e-9
    return dict(regret=float(dual),first=fit.x[:4].tolist(),second=fit.x[4:].tolist())

def elicit(parent,rounds=6):
    bounds=[];transcript=[]
    for j in (1,2):
        lo,hi=0.,1.
        for _ in range(rounds):
            p=(lo+hi)/2
            # Parent compares a sure grade with a known lottery over the endpoints.
            prefer=bool(parent[j]>=p)
            transcript.append([j,p,prefer])
            if prefer:lo=p
            else:hi=p
        bounds.append([lo,hi])
    return np.array([0,*[sum(pair)/2 for pair in bounds],1]),transcript

def main():
    o=ordinal(H);cal,log=elicit(H)
    result=dict(ordinal=o.tolist(),calibrated=cal.tolist(),comparisons=log,
                ordinal_witness=loss_witness(H,o),calibrated_witness=loss_witness(H,cal))
    (ROOT/'inheritance.json').write_text(json.dumps(result,indent=2))
    print(result['ordinal_witness'],result['calibrated_witness'])
if __name__=='__main__':main()
