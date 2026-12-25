"""Use new observations to discriminate the two best-fitting omitted-response families."""
import json
import numpy as np
from discovery import mechanism,SHAPES,design,TAGS

def run(seed=321,sites=96,kind="cubic",method="active",noise_seed=908):
    _,scores=mechanism();names=sorted(scores,key=scores.get)[:2]
    rng=np.random.default_rng(seed)
    xp=list(np.linspace(-1,1,9));ts=list(np.resize(TAGS,9))
    weights=rng.normal(0,.3,(sites,4));shifts=rng.choice((-.12,.12),sites)
    y=weights@design(np.array(xp),ts).T+shifts[:,None]*SHAPES[kind](np.array(xp))+rng.normal(0,.025,(sites,9))
    fresh=np.random.default_rng(noise_seed);schedule=np.random.default_rng(seed+999);cum=np.zeros(2);log=[]
    for i in range(12):
        tag=TAGS[(9+i)%4];grid=np.linspace(-1,1,41)
        models=[]
        for name in names:
            x=np.array(xp);mat=np.column_stack((design(x,ts),SHAPES[name](x)))
            coeff=np.linalg.lstsq(mat,y.T,rcond=None)[0]
            models.append(np.column_stack((design(grid,np.full(len(grid),tag)),SHAPES[name](grid)))@coeff)
        j=np.argmax(np.mean((models[0]-models[1])**2,axis=1));j=j if method=="active" else (len(grid)//2 if method=="zero" else schedule.integers(len(grid)));u=grid[j]
        v=weights@np.array((1,u,u*u,tag))+shifts*SHAPES[kind](u)+fresh.normal(0,.025,sites)
        cum+=[np.sum((pred[j]-v)**2) for pred in models]
        xp.append(u);ts.append(tag);y=np.column_stack((y,v))
        log.append(dict(setting=float(u),winner=names[np.argmin(cum)],loss_per_site=(cum/((i+1)*sites)).tolist()))
    return dict(candidates=names,extra_reads=12*sites,new_predictions=log)
if __name__=='__main__':print(json.dumps(run(),indent=2))
