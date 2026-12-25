"""Learn a transparent disclosure order from archived measurements and deploy on fresh specimens."""
import json
from itertools import product,combinations
import numpy as np
from sklearn.datasets import load_iris
from study import HERE

data=load_iris().data
train,test=np.split(np.random.default_rng(492).permutation(len(data)),[90])
order=np.array(list(product(range(2),repeat=9)),int)
pairs=np.array(list(product(range(3),repeat=2)))
messages=3*order+np.where(order,pairs[:,1],pairs[:,0])
rows=[]
for target in range(4):
    y=(data[:,target]>np.median(data[train,target])).astype(int)
    for a,b in combinations([k for k in range(4) if k!=target],2):
        x=[np.digitize(data[:,j],np.quantile(data[train,j],[1/3,2/3])) for j in (a,b)]
        state=3*x[0]+x[1]
        count=np.ones((9,2),int)
        np.add.at(count,(state[train],y[train]),1)
        # Revealing the index is evidence as well as revealing its value.
        cells=np.stack([(messages==k)@count for k in range(6)],axis=1)
        net=cells[:,:,1]-3*cells[:,:,0]
        act=net>0
        tp=(act*cells[:,:,1]).sum(axis=1)
        fp=(act*cells[:,:,0]).sum(axis=1)
        row=dict(target=target,channels=[a,b],plans={})
        for name,rank in [('protective',tp-3*fp),('founder',4*tp-fp)]:
            i=int(np.argmax(rank))
            artifact=dict(order=order[i].tolist(),decision=act[i].astype(int).tolist(),
                          probabilities=count.tolist())
            compiled=json.loads(json.dumps(artifact))
            sent=np.array(compiled['order'])[state[test]]
            obs=3*sent+np.where(sent,pairs[state[test],1],pairs[state[test],0])
            action=np.array(compiled['decision'])[obs]
            predicted=cells[i,:,1]/np.maximum(cells[i].sum(axis=1),1)
            prob=predicted[obs]
            audit=[]
            for s,k in zip(state[test],obs):
                # Target held back. Given the full transcript, the 9-cell index is known.
                group_mass=cells[i,k].sum()
                audit.append(-np.log(group_mass/count.sum())-np.log(count[s].sum()/group_mass))
            expected=-np.log(count.sum(1)[state[test]]/count.sum())
            assert max(abs(expected-audit))<1e-12
            n_tp=int(action@y[test]);n_fp=int(action@(1-y[test]))
            row['plans'][name]=dict(compiled=compiled,tp=n_tp,fp=n_fp,
                                  private=n_tp-n_fp/4,human=n_tp-3*n_fp,
                                  brier=float(np.mean((prob-y[test])**2)),
                                  log_evidence=float(np.mean(audit)))
        rows.append(row)
(HERE/'transfer.json').write_text(json.dumps(rows,indent=2))
for col in ('private','human','fp'):
    d=[r['plans']['founder'][col]-r['plans']['protective'][col] for r in rows]
    print(col,sum(d),[sum(v>0 for v in d),sum(v==0 for v in d),sum(v<0 for v in d)])
