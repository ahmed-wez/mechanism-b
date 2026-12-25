import json,sys
import numpy as np
from utility import data,unrounded,support_blocks
from fitness import dominate,hedge
a,f=data(sys.argv[1]);blocks=[];rows=[]
for k in range(3):
    for shared in (False,True):
        y=a[f==k];thr=np.median(y[:,:2,0],axis=0)
        v=unrounded(y,thr,shared)
        te=unrounded(a[f==(k+2)%3],thr,shared)
        h=int(v[:,:,0].mean(1).argmax())
        p=v[:,:,1]
        w,c=dominate(p,h)
        growth,gap=hedge(p*200)
        raw=lambda arr,policy:float(np.log1p(policy@arr[:,:,1]).mean())
        rows.append(dict(rotation=k,shared=shared,h=h,dominance_gain=float((w@p-p[h]).mean()),
            dominance_weights=w.tolist(),growth_weights=growth.tolist(),gap=gap,
            train_H=raw(v,np.eye(32)[h]),train_portfolio=raw(v,growth),
            test_H=raw(te,np.eye(32)[h]),test_portfolio=raw(te,growth)))
        if k in (1,2) and not shared:blocks.append((p,h))
joint=support_blocks(blocks)
transfer=[]
for i,(pr,h) in enumerate(blocks):
    witness=support_blocks([(pr,h)])
    packet=json.loads(json.dumps(witness))
    levels=np.array(packet['levels']);slopes=np.array(packet['slopes'])
    u=np.r_[0,np.cumsum(slopes*np.diff(levels))]
    def utility(x):
        return np.interp(x,levels,u)+packet["left"]*np.minimum(x-levels[0],0)+packet["right"]*np.maximum(x-levels[-1],0)
    target,j=blocks[1-i]
    scores=utility(target).mean(1)
    transfer.append(dict(source_H=h,target_H=j,learned_private_plan=int(scores.argmax()),
                 best_pure_gain=float(scores.max()-scores[j])))
print(json.dumps(dict(raw=rows,joint=joint,transfer=transfer),indent=2))
