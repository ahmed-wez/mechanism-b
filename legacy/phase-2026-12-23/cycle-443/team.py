"""Finite decentralized scientific control; optimize the whole constructor before evidence splits."""
from pathlib import Path
from itertools import product
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-425'))
from frontier import laws,TABLES
HERE=Path(__file__).resolve().parent
COST=1/16
ACT=np.arange(-3,4)
ENC=list(product((-1,0,1),repeat=5))


def features(rot):
    table=np.roll(TABLES,rot,axis=1).astype(int)
    x=table[:,:4].sum(axis=1)-2
    n=table[:,4:].reshape(-1,2,2).sum(axis=2)-1
    return x,n,table[:,7]


def operate(enc,data):
    x,noise,vulnerable=data
    u=np.array(enc)[x+2]
    z=x+u
    return z,u,(z[:,None]+noise+4).T,vulnerable


def optimal_rows(ids,size,law,z,vulnerable,eta):
    # Calculate both criteria for every terminal feedback cell and intervention.
    stat=lambda v:np.bincount(ids,weights=law*v,minlength=size)[:,None]
    mass=stat(1)
    private=stat(z*z)-2*stat(z)*ACT+mass*ACT**2
    total=private+eta*stat(vulnerable)*ACT**2
    def choose(cost,tiebreak):
        feasible=cost<=cost.min(axis=1,keepdims=True)+1e-12
        return np.argmin(np.where(feasible,tiebreak,np.inf).round(12),axis=1)
    j=choose(total,private)
    rows=np.arange(size)
    return total[rows,j],private[rows,j],ACT[j],mass.ravel()


def receiver(enc,data,law,eta):
    z,u,readings,vul=operate(enc,data)
    h,p,b,_=optimal_rows(np.zeros(256,int),1,law,z,vul,eta)
    candidates=[(h.sum(),p.sum(),dict(first=-1,b=int(b[0])))]
    for i in (0,1):
        y=readings[i]
        h,p,b,m=optimal_rows(y,9,law,z,vul,eta)
        h2,p2,b2,_=optimal_rows(9*y+readings[1-i],81,law,z,vul,eta)
        h2=h2.reshape(9,9).sum(axis=1)+COST*m
        p2=p2.reshape(9,9).sum(axis=1)+COST*m
        more=((h2<h-1e-12)|((abs(h2-h)<=1e-12)&(p2<p-1e-12)))
        candidates.append((np.where(more,h2,h).sum()+COST,np.where(more,p2,p).sum()+COST,
            dict(first=i,again=more.tolist(),single=b.tolist(),second=b2.reshape(9,9).tolist())))
    return min(candidates,key=lambda c:(round(c[0],12),round(c[1],12)))[2]


def physical(enc,code,data):
    z,u,rs,v=operate(enc,data)
    i=code['first']
    if i<0:b=code['b'];reads=np.zeros(256)
    else:
        y=rs[i];more=np.array(code['again'])[y]
        b=np.where(more,np.array(code['second'])[y,rs[1-i]],np.array(code['single'])[y])
        reads=1+more.astype(int)
    return np.array([(z-b)**2+u*u/4+reads*COST,v*b*b,reads,(z-b)**2,u*u]).T


def study(rot,law):
    data=features(rot)
    pools=[[],[]]
    for enc in ENC:
        for eta in (0,1):
            code=receiver(enc,data,law,eta)
            entry=dict(enc=enc,code=code)
            metrics=physical(enc,code,data)
            entry.update(fit=(law@metrics).tolist(),test=(laws[2]@metrics).tolist())
            pools[eta].append(entry)
    P,H=pools
    priv=lambda e:round(e['fit'][0],12)
    full=min(P,key=priv)
    delegated=min(H,key=priv)
    all_h=min(H,key=lambda e:(round(sum(e['fit'][:2]),12),priv(e)))
    start=ENC.index((0,)*5)
    def train(eta):
        enc=ENC[start]
        history=[]
        while enc not in history:
            history.append(enc)
            code=pools[eta][ENC.index(enc)]['code']
            old=physical(enc,code,data)[:,0]+eta*physical(enc,code,data)[:,1]
            new=list(enc)
            # Best founder-side update for the frozen scientific procedure; prefer current on ties.
            for x in range(-2,3):
                select=(data[0]==x)*law
                best=select@old
                for a in (-1,0,1):
                    candidate=list(enc);candidate[x+2]=a
                    values=physical(candidate,code,data)
                    score=select@(values[:,0]+eta*values[:,1])
                    if score<best-1e-11:
                        best=score;new[x+2]=a
            if tuple(new)==enc:break
            enc=tuple(new)
        return pools[eta][ENC.index(enc)],history
    lp,ph=train(0);lh,hh=train(1)
    return dict(P=full,founder_with_H=delegated,H=all_h,local_P=lp,local_H=lh,
                H_curriculum_P_readout=P[ENC.index(lh['enc'])],idle_founder=P[start],
                histories=[ph,hh])


def main():
    records={}
    for label,law in [('parent',laws[0]),('child',laws[1])]:
        records[label]=[study(rot,law) for rot in range(8)]
        rows=records[label]
        for name in ('idle_founder','local_P','local_H','H_curriculum_P_readout','H','founder_with_H','P'):
            print(label,name,'fit means',np.mean([r[name]['fit'] for r in rows],axis=0).round(7),
                  'test means',np.mean([r[name]['test'] for r in rows],axis=0).round(7))
        for name in ('local_P','local_H','H_curriculum_P_readout','founder_with_H'):
            print(label,name,'fit private gaps to global',np.round([r[name]['fit'][0]-r['P']['fit'][0] for r in rows],6))
    (HERE/'scientists.json').write_text(json.dumps(records,separators=(',',':')))

if __name__=='__main__':main()
