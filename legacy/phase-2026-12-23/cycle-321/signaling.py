"""Enumerate voluntary, history-independent bilateral scientific partnerships."""
from pathlib import Path
import sys,json
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-320'))
from frontier import B,mass,target
from consequences import tables
def game(phase,w=None):
    if w is None:w=mass(phase)
    # Identical masks describe the same invitation. Choose any initial site's own optimal fallback.
    flags=[(k,y) for k in range(8) for y in (0,1)]+[(-1,1),(-1,0)]
    masks=[B[:,k]==y if k>=0 else np.full(256,bool(y)) for k,y in flags]
    # All conditional solo H means are independent of the single observed bit by complement symmetry.
    h=int(tables(w,target[1]).max());p=int(tables(w,target[0]).max())
    unit=int(w.sum())*7;data=[]
    for t in target:
        data.append(np.array([tables(w*m,t).reshape(-1) for m in masks],dtype=np.int64))
    count=np.array([w[m].sum() for m in masks],dtype=np.int64)
    # Twice the normal integral gains; nonconstant masks always have probability 1/2.
    rights=count*2//w.sum()
    gainsH=2*data[1]-h*rights[:,None];gainsP=2*data[0]-p*rights[:,None]
    return w,flags,masks,data,gainsH,gainsP,unit,h,p
def main():
    out=[]
    for ph in range(3):
        w,flags,masks,vals,h,p,unit,h0,p0=game(ph)
        ids=np.arange(h.shape[1]);rows=[]
        best=h.max(0)
        for i,(k,y) in enumerate(flags):
            if not masks[i].any():continue
            eligible=(p[i]==p[i].max())&(p[i]>=0)&(h[i]==best)
            subset=ids[eligible]
            if not len(subset):continue
            selected=ids[eligible&(h[i]==h[i,eligible].max())][0]
            cond=w[masks[i]].sum()*7
            rH=(vals[1][i].max()-vals[1][i,subset])/cond
            rows.append(dict(signal=[k,y],equilibria=len(subset),strict=int(np.sum((h[i,subset]>0)&(p[i,subset]>0))),
                conflict=float(w[masks[i]&(B[:,0]==1)].sum()/w[masks[i]].sum()),
                regret_min=rH.min(),regret_max=rH.max(),H_gain_min=h[i,subset].min()/(2*unit),
                H_gain_max=h[i,subset].max()/(2*unit),P_gain=p[i,selected]/(2*unit),example=int(selected)))
        print(ph,[(z['signal'],z['equilibria'],round(z['conflict'],3),round(z['regret_max'],3),round(z['H_gain_max'],3)) for z in rows]);out.append(rows)
    (D/'pure.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
