"""What information must cross a succession boundary for a future method request?"""
from pathlib import Path
import sys,json
from itertools import combinations,product
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'cycle-340'))
from experiment import data,matrices
prior=json.loads((root/'cycle-341/results.json').read_text())
menus=np.array(list(combinations(range(8),2)))
states=np.array(list(product((0,1),repeat=12)),dtype=bool)
def pairs(p,e):
    # Deterministic same-practice-score, different-exam-score pairs. No feature or test labels in selection.
    pool=[]
    for score in np.unique(p):
        rows=np.flatnonzero(p==score)
        rows=rows[np.argsort(e[rows],kind='stable')]
        for i,j in zip(rows[:len(rows)//2],rows[::-1][:len(rows)//2]):
            if e[i]!=e[j]:pool.append((float(e[j]-e[i]),int(i),int(j)))
    return [(i,j) for _,i,j in sorted(pool,reverse=True)[:12]]
def compute(a,f,k,w):
    x,z,y=matrices(a,1)
    tr=f==k;va=f==(k+1)%3;te=f==(k+2)%3
    fit=lambda design,targets:np.linalg.lstsq(design[tr],targets[tr],rcond=None)[0]
    residual=z-x@fit(x,z)
    norm=np.linalg.norm(residual[tr],axis=0)
    scaled=residual/norm
    p,e=y[tr,1],y[tr,0]
    selected=pairs(p,e);assert len(selected)==12
    ev=np.tile(e,(len(states),1))
    for j,(u,v) in enumerate(selected):
        b=states[:,j]
        ev[b,u],ev[b,v]=e[v],e[u]
    # Orthogonal projections against the baseline; feature gain proportional to score squared.
    scores=(w*ev+(1-w)*p)@scaled[tr]
    gain=scores**2
    choice=gain[:,menus[:,1]]>gain[:,menus[:,0]]
    rankings=np.argsort(-gain,kind='stable',axis=1)
    winners=rankings[:,0]
    assert all(np.array_equal(np.sort(v),np.sort(e)) for v in ev[::257])
    _,code=np.unique(choice,axis=0,return_inverse=True)
    # Service is a private forecaster implementing the recommended scientific feature.
    # Keeps its fitted practice target head for all arms; office supplies only the method.
    base=x@fit(x,y[:,1]);private_preds=base[:,None]+scaled*(scaled[tr].T@p)[None,:]
    def losses(mask):
        return np.stack([((private_preds[mask]-y[mask,i,None])**2).mean(0) for i in [0,1]])
    valid=losses(va);test=losses(te)
    vp=valid[1,menus[:,1]]<valid[1,menus[:,0]]
    def eval_choice(bits):
        out=np.where(bits,menus[:,1],menus[:,0])
        return [float(r[out].mean()) for r in test]
    majority=choice.mean(0)>.5
    # Exact best common decision with no access to a world for each menu.
    abstain_error=float(np.minimum(choice.mean(0),1-choice.mean(0)).mean())
    bywin=np.empty_like(choice)
    for j in set(winners):
        grp=winners==j
        bywin[grp]=choice[grp].mean(0)>.5
    # Named-record update need only distinguish swaps when w>0.
    return dict(w=w,train_n=len(p),worlds=len(states),named_packets=2**12 if w else 1,
        top_packets=len(set(winners)),ranking_packets=len(set(code)),
        varying_menus=int(sum(choice.min(0)!=choice.max(0))),gap_min=float(min(abs(gain[:,i]-gain[:,j]).min() for i,j in menus)),
        no_packet_error=abstain_error,top_packet_error=float(np.mean(bywin!=choice)),
        office_reference=eval_choice(choice),modal=eval_choice(majority),private_direct=eval_choice(vp),
        modal_private_validation=float(np.mean(valid[1,np.where(majority,menus[:,1],menus[:,0])])),
        office_private_validation=float(np.mean(valid[1,np.where(choice,menus[:,1],menus[:,0])])),
        private_direct_validation=float(np.mean(valid[1,np.where(vp,menus[:,1],menus[:,0])])))
if __name__=='__main__':
    a,f=data(sys.argv[1])
    print(json.dumps([compute(a,f,k,v['parent']['weight']) for k,v in enumerate(prior)],indent=2))
