"""Voluntary refusal and independent deterministic delegation witnesses."""
import json
from itertools import combinations
import numpy as np
from multireport import root,instruments,actions,optimize

def menus(m,fee):
    out=[]
    for count in (1,2,3):
        for menu in combinations(range(3),count):
            # -1 means quit before sending any report. Zero displacement is then
            # the physical default. A tied regular zero action is treated as exit.
            menu=[a for a in menu if a!=1]+[-1]
            vals=[]
            for k,v in m.items():
                idx=np.array([1 if a==-1 else a for a in menu])
                choice=np.asarray(menu)[np.argmin(v[:,1,:][:,idx],axis=1)]
                physical=np.where(choice==-1,1,choice)
                h=v[np.arange(len(v)),1,physical].sum()+fee*(k!='none')
                f=v[np.arange(len(v)),0,physical].sum()
                vals.append((h,f,k,choice))
            vals.sort(key=lambda p:p[0])
            h,f,k,choice=vals[0];v=m[k]
            allowed=[]
            for w in (0,.25,1):
                costs=v[:,0]+w*v[:,1]
                if all(costs[choice==a,a].sum()<=costs[choice==a,b].sum()+1e-12
                       for a in range(3) for b in range(3)):allowed.append(w)
            out.append(dict(menu=menu,experiment=k,private=f,recipient=h,
                inquiry_gap=vals[1][0]-h,obeys=allowed,exit_cells=int(sum(choice==-1))))
    return out

def main():
    out=[]
    for seed in (141000,142000,143000,144000):
        y,bins=instruments(seed)
        t=y[:,0];targets=np.stack((t,t+.2),axis=1)
        losses=(targets[:,:,None]-actions)**2
        m={k:np.stack([losses[b==i].sum(0)/len(y) for i in range(b.max()+1)]) for k,b in bins.items()}
        out.append(dict(seed=seed,menus=menus(m,.002)))
    (root/'alternatives.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
