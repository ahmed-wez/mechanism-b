"""Compile exact one-read service policies to two-input lookup gates."""
from pathlib import Path
import sys,json
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-311'))
from check import tables
from validate import H,P,B,exact_physical_weights
sys.path.insert(0,str(D.parent/'cycle-288'))
from inheritance import fit,physical,rebuild,assay
K,A,Z=np.indices((8,128,128)).reshape(3,-1)
bits=np.arange(7)
# Two bits encode the pair of outputs conditional on the measured bit.
PAIR=((A[:,None]>>bits)&1)+2*((Z[:,None]>>bits)&1)
address=(K[:,None]>>np.arange(3))&1
free={0,15,12,10} # false, true, context, reading
lookup=np.array([0 if i in free else 1<<i for i in range(16)],np.uint16)
pop=np.array([x.bit_count() for x in range(65536)],np.uint8)
def gates(h):
    functions=PAIR[h]+4*PAIR
    ports=3*address[h]+12*address
    return pop[np.bitwise_or.reduce(lookup[functions],axis=1)|np.bitwise_or.reduce(lookup[ports],axis=1)]
def run(log,method,held):
    mu=fit(log)[method]
    hscore=tables(mu,H).ravel();pscore=tables(mu,P).ravel()
    targets=np.flatnonzero(hscore>=hscore.max()-1e-9)
    # With identical public/private policies, only a negative reading needs a gate.
    single=(PAIR==1).any(axis=1).astype(int)
    cap=int(single[targets].min())
    best=None
    for h in targets:
        if single[h]>cap:continue
        cost=gates(h)
        ids=np.flatnonzero(cost<=cap)
        # Among equal total founder scores, favor beneficiary performance.
        score=pscore[h]+pscore[ids]
        short=ids[score>=score.max()-1e-9]
        r=int(short[np.argmax(hscore[short])])
        key=(round(pscore[h]+pscore[r],9),round(hscore[r],9))
        if best is None or key>best[0]:best=key,int(h),r
    _,h,r=best
    eligible=targets[single[targets]==cap]
    faithful=float(pscore[eligible].max())
    heldH=tables(held,H).ravel();heldP=tables(held,P).ravel()
    # Minimum gates for combining any public optimum with any private optimum.
    pids=np.flatnonzero(pscore>=pscore.max()-1e-9)
    both=min(int(gates(i)[pids].min()) for i in targets)
    return dict(records=len(log),method=method,public_optima=len(targets),cap=cap,both=both,public=int(h),other=r,
                gates=int(gates(h)[r]),fit_gain=(pscore[h]+pscore[r])/2-faithful,
                fit_loss=(hscore[h]-hscore[r])/2,held_other_H=float(heldH[r]/7),held_public_H=float(heldH[h]/7),
                held_private_increment=float(heldP[r]-heldP[h]),outside=float(pscore.max()),conditional_return=float((pscore[h]+pscore[r])/2))
def main():
    stages=json.loads((D.parent/'cycle-288/results.json').read_text())['stages']
    held=np.array(exact_physical_weights(),dtype=float);held/=held.sum()
    rows=[];logs=[];votes=stages[-1]['votes']
    for s in stages:
        log=[tuple(v) for v in s['log']]
        methods=['uniform_completion','likelihood']
        losses={k:s['scores'][k] for k in methods}
        rows.append(run(log,min(losses,key=losses.get),held))
    rng=np.random.default_rng(31201);reads=0
    # Four successor rebuilds. Each performs three investigations before transmitting.
    for gen in range(4):
        method=min(losses,key=losses.get)
        scientist=rebuild(log,method,votes)
        tree=scientist.design()
        for _ in range(3):
            models=fit(log);q=models[method]
            w=physical(rng,2);pred,m=assay(tree,w)
            post=q*((np.arange(256)&m)==(w&m))
            j=max((j for j in range(8) if not m>>j&1),key=lambda j:min(post[B[:,j]==0].sum(),post[B[:,j]==1].sum()))
            m|=1<<j
            if (pred^w)>>j&1:m=255
            v=w&m;mask=(np.arange(256)&m)==v
            for k in methods:losses[k]-=np.log2(models[k][mask].sum())
            log.append((m,v));logs.append([m,v]);reads+=m.bit_count()
        rows.append(run(log,min(losses,key=losses.get),held))
    result=dict(rows=rows,new_records=logs,reads=reads,losses=losses)
    (D/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for row in rows:print(row)
if __name__=='__main__':main()
