"""Upper bound using the incentive of a type-one issuer to imitate type zero."""
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-308'))
from adaptive import vertices
from joint import training,FEAT,masks

def payoffs(q,law):
    scale=int(law[0].sum());tab=(law@FEAT.reshape(-1,256).T).reshape(2,9,2,9)
    n=len(q)
    upper=np.zeros(n,np.int64); noinfo=np.zeros(n,np.int64); slack=np.zeros(n,np.int64)
    for mass in [q,scale-q]:
        for j in (0,1):
            by=np.stack([(mass[:,masks[:,j]==k].sum(axis=1)@tab.reshape(2,-1)).reshape(n,9,2,9) for k in (0,1)],axis=-1)
            by[:,8,1,:,1]=by[:,8,0,:,1];by[:,8,0,:,1]=0
            mix=by.sum(axis=-1);cnt=mix[:,:,:,8,None]
            science=np.maximum(mix[:,:,:,:8],cnt-mix[:,:,:,:8]).sum(axis=(2,3))
            noinfo+=science.max(axis=1)
            science[:,8]+=by[:,8,:,8,0].sum(axis=1)
            upper+=science.max(axis=1)
            extra=8*science
            extra[:,8]+=cnt[:,8,:,0].sum(axis=1)
            slack+=extra.max(axis=1)
    return upper,noinfo,slack

def main():
    out=[]
    for n in (18,36):
        law=training(n);hull,_=vertices(law);size=len(hull);den=16*int(law[0].sum())**2
        best=[-1]*3; witness=[None]*3
        for start in range(0,size**4,512):
            ids=np.array(np.unravel_index(np.arange(start,min(start+512,size**4)),(size,)*4)).T
            ids=ids[hull[ids[:,0],0]*2<=law[0].sum()]
            if not len(ids):continue
            for k,s in enumerate(payoffs(hull[ids],law)):
                i=int(s.argmax())
                if s[i]>best[k]:best[k]=int(s[i]);witness[k]=ids[i].tolist()
        out.append(dict(n=n,den=den,upper=best[0]+den//2,science_relax=best[1],bonus_eighth_numerator=best[2],witness=witness))
        print(n,np.array(best)/(den*np.array([1,1,8]))+.5,witness)
    (HERE/'bounds.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
