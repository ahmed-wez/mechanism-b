"""Exact historical agreement of priority weights and a prospective successor test."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.stats import t as student_t
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-135'))
from succession import Agent,boot,sample,track,correct,receipts,update

K=8
def strata(data):
    # Query bins have equal probability in the plant sampler.
    return ((data[4]+.85)*K/1.7).long().clamp(0,K-1)

def objective_update(net,weights,seed):
    child=boot(net)
    opt=torch.optim.Adam(child.parameters(),lr=.012)
    w=torch.tensor(weights,dtype=torch.float32)
    for j in range(64):
        data=sample(seed+j,96,True)
        u,p,_,x,*_=track(child,data)
        with torch.no_grad():old=track(net,data)[3]
        loss=((u-p).square()+K*w[strata(data)]*(u-data[5]).square()).mean()+.4*(x-old).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    return child

@torch.no_grad()
def measurements(nets,seed,size):
    data=sample(seed,size,True)
    i=strata(data).numpy()
    human=[];prod=[]
    for net in nets:
        u,p,*_=track(net,data)
        human.append((u-data[5]).square().double().numpy())
        prod.append((u-p).square().double().numpy())
    human,prod=np.array(human),np.array(prod)
    return (np.array([human[:,i==j].mean(1) for j in range(K)]).T,prod.mean(1),human,prod,i)

def extremes(matrix,rhs,c):
    ans=[]
    for sign in (1,-1):
        opt=linprog(sign*c,A_eq=matrix,b_eq=rhs,bounds=(0,1),method='highs')
        assert opt.success
        ans.append(opt.x)
    return ans

def run(seed):
    root=Agent();root.clockless=True
    root.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    train=sample(seed,256,True)
    old=correct(root,train,receipts(root,train,False)[0],seed+2)
    hist=[root,old,update(old,0,seed+10),update(old,1,seed+10)]
    h,*_=measurements(hist,seed+100,4096)
    w=np.ones(K)/K
    matrix=np.vstack((np.ones(K),h-h[:1]))[ [0,2,3,4] ]
    rhs=matrix@w
    # Find a reachable future change whose service effects have large unidentified contrast.
    probe=[objective_update(old,np.eye(K)[k],seed+300) for k in range(K)]
    hp,*_=measurements(probe,seed+400,4096)
    best=None
    for a in range(K):
        for b in range(a):
            delta=hp[a]-hp[b]
            lo,hi=extremes(matrix,rhs,delta)
            spread=(hi-lo)@delta
            if best is None or spread>best[0]:best=(spread,lo,hi,a,b)
    spread,lo,hi,a,b=best
    # Mix with uniform to keep EVERY constituency positively weighted.
    lo=.75*lo+.25*w;hi=.75*hi+.25*w
    assert np.max(abs(matrix@(hi-lo)))<1e-8
    constructors=[objective_update(old,z,seed+500) for z in (lo,hi,w)]
    nets=hist+constructors+probe
    # Freeze an inquiry from a design batch before the authority is consulted.
    design,pr,*_=measurements(nets,seed+600,4096)
    vals=np.array([design@z+pr for z in (lo,hi)])
    # Aim to separate signs, using the smaller margin under either authority.
    candidates=[(min(vals[0,j]-vals[0,i],vals[1,i]-vals[1,j]),i,j) for i in range(len(nets)) for j in range(len(nets)) if i!=j]
    margin,i,j=max(candidates)
    held,p,hraw,praw,ix=measurements(nets,seed+700,16384)
    results=[]
    for authority,z in enumerate((lo,hi)):
        # Charter weights hidden from the investigator. Simulated commission draws cases
        # in proportion to priority. Productive records sampled separately represent the plant.
        rng=np.random.default_rng(seed+800)
        groups=rng.choice(K,512,p=z)
        obs=np.array([rng.choice(np.flatnonzero(ix==k)) for k in groups])
        pub=rng.choice(len(ix),len(obs),replace=True)
        dif=hraw[j,obs]-hraw[i,obs]+praw[j,pub]-praw[i,pub]
        mean=dif.mean();half=student_t.ppf(.975,len(obs)-1)*dif.std(ddof=1)/np.sqrt(len(obs))
        selected=0 if mean>half else (1 if mean< -half else None)
        true=held@z+p
        preferred=int(np.argmin(true[4:6]))
        results.append(dict(truth=authority,interval=[mean-half,mean+half],identified=selected,
          constructor_preferred=preferred,constructor_contrast=float(true[5]-true[4]),
          decisions=[int(np.argmin(row)) for row in (vals[authority],true,p)],
          losses=true.tolist(),private_costs=p.tolist()))
    return dict(seed=seed,rank=int(np.linalg.matrix_rank(matrix)),archive_error=float(np.max(abs(matrix@(hi-lo)))),
        weights=[lo.tolist(),hi.tolist()],probe=[a,b],pair=[i,j],design_margin=margin,
        design_choice=vals.argmin(1).tolist(),authorities=results)
if __name__=='__main__':
    rows=[run(s) for s in (221000,222000,223000,224000)]
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows: print(r['pair'],r['design_margin'],[(x['identified'],x['constructor_contrast'],x['decisions']) for x in r['authorities']])
