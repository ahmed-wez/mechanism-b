"""Optimize an inherited auxiliary objective through discrete scientific method choice."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-340'))
from experiment import data,matrices

class Lab:
    def __init__(self,a,fold,rotation,t):
        x,z,self.y=matrices(a,t)
        self.train=fold==rotation
        self.valid=fold==(rotation+1)%3
        self.test=fold==(rotation+2)%3
        fit=lambda v:np.linalg.lstsq(x[self.train],v[self.train],rcond=None)[0]
        base=x@fit(self.y)
        r=z-x@fit(z)
        norm=np.linalg.norm(r[self.train],axis=0)
        v=r/norm
        self.g=v[self.train].T@(self.y-base)[self.train]
        self.heads=base[:,None,:]+v[:,:,None]*self.g[None,:,:]

    def recipe(self,w):
        return int(np.argmax(np.abs(w*self.g[:,0]+(1-w)*self.g[:,1])))

    def predict(self,w,j):
        return w*self.heads[:,j,0]+(1-w)*self.heads[:,j,1]

    def assess(self,p):
        return [((p[mask,None]-self.y[mask])**2).mean(0).tolist() for mask in [self.valid,self.test]]

    def build(self):
        # Feature choice changes only where two affine signed correlations tie.
        cuts={0.,1.}
        for i in range(8):
            for j in range(i):
                for sign in (-1,1):
                    h,p=self.g[i]-sign*self.g[j]
                    if h!=p and 0< p/(p-h)<1:cuts.add(p/(p-h))
        cuts=sorted(cuts)
        candidates=[(w,self.recipe(w)) for w in cuts]
        for lo,hi in zip(cuts,cuts[1:]):
            j=self.recipe((lo+hi)/2)
            w=self.weight(j,lo,hi)
            # At a tie the founder may persist the limit-side winning recipe.
            candidates.append((w,j))
        return min(candidates,key=lambda a:self.assess(self.predict(*a))[0][1])

    def weight(self,j,lo=0.,hi=1.):
        p=self.heads[self.valid,j,1]
        d=self.heads[self.valid,j,0]-p
        return float(np.clip(d@(self.y[self.valid,1]-p)/(d@d),lo,hi)) if d@d else lo

    def free(self):
        opts=[(self.weight(j),j) for j in range(8)]
        return min(opts,key=lambda a:self.assess(self.predict(*a))[0][1])

def run(a,fold):
    rows=[]
    for k in range(3):
        p=Lab(a,fold,k,0)
        w,j=p.build()
        packet=json.loads(json.dumps(dict(weight=w,recipe=j)))
        w,j=packet['weight'],packet['recipe']
        c=Lab(a,fold,k,1)
        new_w,new_j=c.build()
        free_w,free_j=c.free()
        policies={'private':(0,c.recipe(0)),'beneficiary':(1,c.recipe(1)),
                  'inherited_objective':(w,c.recipe(w)),'inherited_both':(w,j),
                  'renewed_objective':(new_w,new_j),'delegate':(new_w,new_j),
                  'private_override':(0,new_j),'direct':(free_w,free_j)}
        result={name:dict(weight=u,feature=i,loss=c.assess(c.predict(u,i))) for name,(u,i) in policies.items()}
        # A private calibration head may retain the acquired model and use the
        # same validation outcomes to correct offset and scale before deployment.
        for src in ('beneficiary','renewed_objective','private'):
            u,i=policies[src]
            features=np.column_stack((np.ones(len(fold)),c.predict(u,i)))
            coef=np.linalg.lstsq(features[c.valid],c.y[c.valid,1],rcond=None)[0]
            result[src+'_readout']=dict(coef=coef.tolist(),loss=c.assess(features@coef))
        unrestricted=[]
        for i in range(8):
            design=np.column_stack((np.ones(len(fold)),c.heads[:,i,:]))
            coef=np.linalg.lstsq(design[c.valid],c.y[c.valid,1],rcond=None)[0]
            unrestricted.append(dict(feature=i,coef=coef.tolist(),loss=c.assess(design@coef)))
        result['direct_joint_readout']=min(unrestricted,key=lambda entry:entry['loss'][0][1])
        rows.append(dict(parent=packet,parent_validation=p.assess(p.predict(w,j))[0],child=result))
    return rows
if __name__=='__main__':
    print(json.dumps(run(*data(sys.argv[1])),indent=2))
