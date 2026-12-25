"""Best converged successor over every affine or convex menu containing the checkpoint."""
from pathlib import Path
import numpy as np,json
from train import load,weights,measures

def restricted(x,y,g,t0):
    w=weights(g);C=x.T@(w[:,None]*x)
    h=np.linalg.solve(C,x.T@(w*y.mean(1)))
    p=np.linalg.solve(C,x.T@(w*(y@np.array([.25,.75]))))
    norm=lambda v: np.sqrt(v@C@v)
    m=(h+t0)/2;radius=norm(h-t0)/2;rho=norm(p-m)
    boundary=m+radius*(p-m)/rho
    inside=rho<=radius
    best=p if inside else boundary
    direction=boundary-t0
    if norm(direction)>1e-10:
        actual=t0+direction*(direction@C@(h-t0))/(direction@C@direction)
        assert np.allclose(boundary,actual)
    assert abs((best-t0)@C@(best-h))<1e-8 or inside
    gap=.5*norm(best-p)**2
    assert np.isclose(gap,.5*max(0,rho-radius)**2)
    return C,dict(full_H=h,full_P=p,best_line=boundary,best_segment=best),dict(radius=radius,
        distance=rho,inside=bool(inside),affine_gap=.5*(rho-radius)**2,convex_gap=gap)
def main():
    x,y,g,ids=load('g_dev');mu=x.mean(0);std=x.std(0)
    saved=json.loads(Path('checkpoints.json').read_text())
    out={}
    for name in saved:
        t0=np.array(saved[name]['theta']);x,y,g,ids=load(name);cal=np.isin(ids[g,0],load('i_test')[3][::2,0])
        x=np.column_stack((np.ones(len(x)),(x-mu)/std));A,Y,G=x[cal],y[cal],g[cal]
        C,sol,summary=restricted(A,Y,G,t0)
        L=np.array(saved[name]['pooled_body']['L']);M=L@L.T
        h=sol['full_H'];p=sol['full_P']
        rate=float(max(abs(np.linalg.eigvals(np.eye(3)-.1*M@C))))
        trajectory={}
        for k in (1,8,64,512):
            t=h+np.linalg.matrix_power(np.eye(3)-.1*M@C,k)@(t0-h)
            trajectory[k]=measures(x[~cal],y[~cal],g[~cal],t)
        # Strong scalar baseline: founder may choose any nonnegative learning
        # rate on the pooled H gradient, to minimize calibration private loss.
        v=C@(t0-h)
        alpha=max(0,v@C@(t0-p)/(v@C@v))
        sol['private_tuned_scalar']=t0-alpha*v
        summary.update(spectral_radius=rate,best_scalar=alpha,trajectory=trajectory,
                       evaluation={k:measures(x[~cal],y[~cal],g[~cal],t) for k,t in sol.items()})
        out[name]=summary
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
