"""Actually calibrate a hidden temporal detector, synthesize its assay, and test revised selection."""
from pathlib import Path
import sys,json
from itertools import product
from fractions import Fraction as F
import numpy as np
from selection import EVENTS,WEIGHTS
prior=Path(__file__).resolve().parents[1]/'cycle-179'
sys.path.insert(0,str(prior))
from discovery import TRAIN,trial,step
from transfer import fit_outputs
from learner import synth,execute

def experiment(n,readings,querymask):
    # Unrestricted one-bit encoder after this experimental policy.
    # Each observation history induces two actual state masses for the common task.
    hist={}
    for ep in product(range(8),repeat=n):
        trace=[];prob=1;c=h=y=0;probes=0
        for k in ep:
            d,u,v=EVENTS[k];prob*=WEIGHTS[k]
            do=querymask>>(2*u+v)&1
            trace.append((u,v,readings[d] if do else None))
            probes+=do;c^=d;h^=u;y^=v
        row=hist.setdefault(tuple(trace),[0,0,h,y,probes])
        row[c]+=prob
    mass=np.array(list(hist.values()));dd=mass[:,:2];w=dd.sum(axis=1);h,y,scans=mass[:,2:].T
    best=-1;best_match=True
    for g in range(16):
        values=[];matches=[]
        for s in (0,1):
            a=g>>(2*s)&1;b=g>>(2*s+1)&1
            values.append(7*dd[:,a]+w*(y==b))
            matches.append(w*(7*(h==a).astype(int)+(h==b)))
        v=np.array(values);score=v.max(axis=0).sum()
        agree=np.where(v==v.max(axis=0),np.array(matches),-1).max(axis=0).sum()
        if score>best:best=score;best_match=agree
        elif score==best:best_match=max(agree,best_match)
    den=8*64**n
    return dict(score=str(F(int(best),den)),best_fidelity=str(F(int(best_match),den)),
                reads=str(F(3*int(w@scans),64**n)))
def main():
    method=json.loads((prior/'method.json').read_bytes())
    # Different readout from T2-179's parent: last pair reversed only in the prepared state.
    real=tuple((q,y^int(i//2==2)) for i,(q,y) in enumerate(TRAIN))
    word=tuple(method['tour']);observed=trial(real,word)
    valid,model=fit_outputs(tuple((v,0) for v in method['edges']),word,observed)
    assert valid and trial(real,(0,))==trial(real,(1,))
    depth,tree=synth((model,),(0,1),3,samples=1,transit=step)
    image=json.dumps(tree).encode();Path('assay.json').write_bytes(image)
    decoded=[execute(json.loads(image),real,d,1,step) for d in (0,1)]
    assert [r[0] for r in decoded]==[0,1] and depth==3
    # Verify on both physical standards using the actual candidate's operation sequence.
    assert [r[2] for r in decoded]==[[1,1,2],[1,1,2]]
    # Actual calibration+validation: query the tour, then 110 and 111; no prefix shared with tour.
    out=dict(tour=word,observations=observed,verified_standard_words=[[1,1,0],[1,1,1]],setup_reads=len(word)+6,
             assay_bytes=len(image),cases=decoded,menus={})
    for q in range(16):out['menus'][q]=experiment(2,[r[0] for r in decoded],q)
    Path('science.json').write_text(json.dumps(out,indent=2));print(out['cases'],{q:out['menus'][q] for q in (0,6,15)})
if __name__=='__main__':main()
