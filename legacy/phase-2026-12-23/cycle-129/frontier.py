"""Convexified participation frontier with explicit best-response separation."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-128'))
from multireport import instruments,actions

class Game:
    def __init__(self,seed):
        y,bins=instruments(seed);t,m=y.T;u=actions[None,:]
        self.stay=float(np.mean(t*t))
        # All bystander outcomes measured relative to withdrawal.
        raw=np.stack(((t[:,None]-u)**2,(t[:,None]+.2-u)**2,
                      u*u-2*m[:,None]*u,u*u+2*m[:,None]*u),axis=1)
        self.cost={e:np.stack([raw[b==i].sum(0)/len(y) for i in range(b.max()+1)]) for e,b in bins.items()}
        self.slices={};self.mass={};p=0
        for e,L in self.cost.items():
            self.mass[e]=p;p+=1
            self.slices[e]=slice(p,p+3*len(L));p+=3*len(L)
        self.dim=p
        self.out=np.zeros((4,p))
        self.eq=[];self.rhs=[];self.cuts=[];self.keys=set()
        row=np.zeros(p);row[list(self.mass.values())]=1
        self.eq.append(row);self.rhs.append(1.)
        for e,L in self.cost.items():
            sl=self.slices[e];start=sl.start;mass=self.mass[e]
            self.out[:,sl]=L.transpose(1,0,2).reshape(4,-1)
            self.out[1,mass]=self.fee(e)
            for i in range(len(L)):
                row=np.zeros(p);row[mass]=-1;row[start+3*i:start+3*i+3]=1
                self.eq.append(row);self.rhs.append(0.)

    @staticmethod
    def fee(e):
        return .002*(e!='none')

    def separate(self,x):
        count=0
        for e,S in self.cost.items():
            sl=self.slices[e];mass=self.mass[e];z=x[sl].reshape(-1,3)
            for k,D in self.cost.items():
                loss=D[:,1]
                choices=np.column_stack((loss@z.T,loss[:,1]*x[mass])).argmin(1)
                key=(e,k,tuple(choices))
                row=np.zeros(self.dim);block=S[:,1].copy()
                row[mass]=self.fee(e)-self.fee(k)
                for i,j in enumerate(choices):
                    if j==len(z):row[mass]-=loss[i,1]
                    else:block[j]-=loss[i]
                row[sl]=block.ravel()
                if row@x>3e-10 and key not in self.keys:
                    self.cuts.append(row);self.keys.add(key);count+=1
        return count

    def solve(self,index,limits=()):
        rows=[v for v,_ in limits];rhs=[b for _,b in limits]
        for _ in range(1000):
            sol=linprog(self.out[index],A_eq=self.eq,b_eq=self.rhs,
                        A_ub=np.array(self.cuts+rows) if self.cuts or rows else None,
                        b_ub=[0.]*len(self.cuts)+rhs if self.cuts or rows else None,
                        bounds=(0,None),options={'primal_feasibility_tolerance':1e-9,
                                                'dual_feasibility_tolerance':1e-9},method='highs')
            assert sol.success,sol.message
            if self.separate(sol.x)==0:
                return dict(loss=(self.out@sol.x).tolist(),assays={e:float(sol.x[i]) for e,i in self.mass.items()})
        raise RuntimeError('separation limit')

def run(seed):
    g=Game(seed);best=g.solve(0);f=best['loss'][0]
    face=[(g.out[0],f+1e-8)]
    a=g.solve(2,face);b=g.solve(3,face)
    safe=g.solve(0,[(g.out[2],0)])
    safe_other=g.solve(0,[(g.out[3],0)])
    both=g.solve(0,[(g.out[2],0),(g.out[3],0)])
    return dict(seed=seed,withdrawal=g.stay,best=best,plus_on_face=a,minus_on_face=b,
                safe_plus=safe,safe_minus=safe_other,safe_both=both,cuts=len(g.cuts))
if __name__=='__main__':
    rows=[run(s) for s in (141000,142000,143000,144000)]
    (ROOT/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:print(r['seed'],*[round(r[k]['loss'][i],6) for k,i in [('best',0),('plus_on_face',2),('minus_on_face',3),('safe_plus',0),('safe_minus',0),('safe_both',0)]],r['cuts'])
