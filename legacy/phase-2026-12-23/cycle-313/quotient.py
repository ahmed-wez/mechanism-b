"""Orbit archive reconstruction and exact invariant one- and two-probe policies."""
from pathlib import Path
from itertools import combinations
import sys,json
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-288'))
from inheritance import exact_physical_weights
W=np.arange(256);B=(W[:,None]>>np.arange(8))&1
Z=W[W%2==0]; P=B[:,1:];H=P^B[:,:1]
pairs=list(combinations(range(8),2))
def packet(log):
    # Mask transmitted in full; omit bit at least observed index from value.
    return [(mask, (val^mask if val&(mask&-mask) else val)) for mask,val in log]
def learn(records):
    m=np.full(128,1/128)
    for mask,val in records:
        fits=((Z&mask)==val)|((Z&mask)==(val^mask))
        m[fits]+=1/fits.sum()
    return m
def compile_actions(m,target,reads):
    best=None
    for k,l in pairs if reads==2 else [(k,k) for k in range(8)]:
        y=B[:,k]
        target0=(P[Z]^B[Z,k,None]) if target=='P' else H[Z]
        parity=B[Z,k]^B[Z,l]; answers=[]
        for v in (0,1):
            weights=m*(parity==v)
            answers.append((2*(weights@target0)>weights.sum()+1e-10).astype(int))
        acts=np.array(answers)[B[:,k]^B[:,l]]
        if target=='P':acts=acts^y[:,None]
        hits=(acts==(P if target=='P' else H)).sum(1)
        assert np.array_equal(hits,hits[::-1])
        key=round(float(m@hits[Z]/m.sum()),12)
        if best is None or key>best[0]:best=key,(k,l),acts
    return best
def rate(law,acts,t):return float(law@(acts==(H if t=='H' else P)).sum(1)/7)
def exact_full(law,target,reads):
    target=H if target=='H' else P
    def leaf(w):return np.maximum(w@target,w.sum()-w@target).sum()
    def split(w,k):return sum(leaf(w*(B[:,k]==y)) for y in (0,1))
    if reads==1:return max(split(law,k) for k in range(8))/7
    return max(sum(max(split(law*(B[:,k]==v),j) for j in range(8) if j!=k)
                   for v in (0,1)) for k in range(8))/7
def main():
    stages=json.loads((D.parent/'cycle-288/results.json').read_text())['stages']
    last=json.loads((D.parent/'cycle-312/results.json').read_text())['new_records']
    wt=np.array(exact_physical_weights(),float);law=wt/wt.sum()
    assert np.array_equal(wt,wt[::-1])
    out=[]
    for log in [stages[0]['log'],stages[1]['log'],stages[1]['log']+last]:
        m=learn(packet(log));mu=np.zeros(256);mu[Z]=m/2;mu[255-Z]=m/2;mu/=mu.sum()
        row=dict(n=len(log),payload_bits=sum(mask.bit_count()-1 for mask,v in log), assays={})
        for reads in (1,2):
            plans={t:compile_actions(m,t,reads) for t in ('H','P')}
            for t,(val,sites,a) in plans.items():
                assert abs(exact_full(mu,t,reads)-val/7)<1e-10
                row['assays'][str(reads)+t]=dict(sites=sites,fitted=val/7,H=rate(law,a,'H'),P=rate(law,a,'P'),ceiling=exact_full(law,t,reads))
        out.append(row)
    # Two lifts encoding opposite orientations in a known bit of the quotient.
    q=(law[Z]+law[255-Z])
    variants=[]
    for bias in (0,1):
        lift=np.zeros(256); representative=np.where(B[Z,1]^bias,255-Z,Z)
        lift[representative]=q
        variants.append({t:exact_full(lift,t,1) for t in ('H','P')})
    (D/'results.json').write_text(json.dumps(dict(stages=out,orientation_lifts=variants),indent=2)+'\n')
    print(out[-1],variants)
if __name__=='__main__':main()
