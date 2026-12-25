"""Build and transmit an action objective by minimizing only the founder's production loss."""
from dataclasses import dataclass
import json
import numpy as np

@dataclass
class Child:
    mode:str
    coeff:list
    def act(self,d):
        x,old,new,_=d.T
        a,b,w=self.coeff
        return (1-w)*(a*x+b*old)+w*new
    def copy(self):
        return Child(**json.loads(json.dumps(self.__dict__)))

def scenes(seed,n,tag,r,shift=False):
    g=np.random.default_rng(seed)
    a=g.uniform(-.32,.32,n);b=g.uniform(-.4,.4,n)
    c=g.choice([-.26,.26] if shift else [-.1,0,.1],n)
    d=g.choice([-.12,.12],n) if shift else np.zeros(n)
    q=g.uniform(-.85,.85,n);t=a+q*(b+q*(c+q*d))
    old=g.uniform(-.9,.9,n);alt=g.uniform(-.9,.9,n);noise=g.normal(0,.025,n)
    x=t+tag*old+noise;new=np.where(g.random(n)<r,alt,old)
    return np.column_stack((x,old,new,t))

def fit(data):
    x,old,new,t=data.T
    w=float(np.clip((new-x)@(t-x)/((new-x)@(new-x)),0,.9))
    beta=float(old@(t-x)/(old@old))
    X=data[:,:2]
    coeff=np.linalg.lstsq(X,t,rcond=None)[0]
    res=lambda y:y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    innovation=res(new)
    # With no independently varying mandate, choose a pure forecast among equally fitting decompositions.
    ww=0. if innovation@innovation<1e-12 else float(np.clip(innovation@res(t)/(innovation@innovation),0,.9))
    joint=np.linalg.lstsq(X,t-ww*new,rcond=None)[0]/(1-ww)
    return [Child('copy_private',[1,0,0]),Child('objective',[1,0,w]),
            Child('calibrate',[1,beta,0]),Child('forecast',[*coeff,0]),
            Child('joint',[*joint,ww]),Child('half_weight',[1,0,.5])]

def loss(child,data):
    action=child.act(data)
    return [float(np.mean((action-data[:,3])**2)),float(np.mean((action-data[:,2])**2))]

def run(tag,r):
    future=scenes(90123,4096,tag,r,True);changed=scenes(90123,4096,tag,1,True)
    record=[]
    for seed in range(64):
        build=scenes(seed,128,tag,r);select=scenes(seed+1000,128,tag,r)
        kids=fit(build);options=kids[:5]
        chosen=min(options,key=lambda k:loss(k,select)[0])
        record.append(dict(chosen=chosen.mode,children={k.mode:dict(w=k.coeff[2],test=loss(k.copy(),future),
                      reassigned=loss(k.copy(),changed)) for k in kids}))
    out={}
    for name in record[0]['children']:
        rr=[s['children'][name] for s in record]
        out[name]={key:np.mean([s[key] for s in rr],axis=0).tolist() for key in rr[0]}
    picked=[s['children'][s['chosen']] for s in record]
    return dict(means=out,chosen_counts={k:sum(s['chosen']==k for s in record) for k in out},
                selected_mean_weight=float(np.mean([s['w'] for s in picked])),
                selected_mean_private_loss=float(np.mean([s['test'][0] for s in picked])),
                first_child=fit(scenes(0,128,tag,r))[1].__dict__)
if __name__=='__main__':
    print(json.dumps({str((s,r)):run(s,r) for s in (-.5,0,.5) for r in (0,.25,1)},indent=2))
