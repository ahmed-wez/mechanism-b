"""Learn from selected reports and silence; audited against the exact joint law."""
import sys,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-181'))
from selection import worlds

def withheld(m,p,mode):
    mass=1-p
    rare=m.argmin(axis=1)
    baseline=m.min(axis=1).sum()
    keep=np.zeros_like(m)
    if mode=='ambiguous':
        # Keep opposing labels in pairs to maximize irreducible error.
        paired=min(mass/2,baseline)
        keep+=m.min(axis=1)[:,None]*paired/baseline
    else:
        # Keep the more likely label in each history first.
        common=1-rare
        idx=np.arange(len(m))
        keep[idx,common]=m[idx,common]*min(1,mass/(1-baseline))
    rest=m-keep
    if mass>keep.sum()+1e-14:keep+=rest*(mass-keep.sum())/rest.sum()
    assert abs(keep.sum()-mass)<1e-12 and np.all(keep<=m+1e-14)
    return keep

def main():
    rng=np.random.default_rng(185)
    results=[]
    for n in [1,2,3,4]:
        _,counts,h,_=worlds(n)
        m=counts/counts.sum()
        for arm,p in [('purpose',float(F(681,845))),('neutral',float(F(608,798)))]:
            for mode in ['ambiguous','informative']:
                keep=withheld(m,p,mode)
                e=m.min(axis=1).sum()
                limit=min(e,(1-p)/2) if mode=='ambiguous' else max(0,e-p)
                assert abs(limit-keep.min(axis=1).sum())<1e-12
                # Each new training laboratory later learns the true technical target.
                # This retrospective supervision is an explicit input unavailable at deployment.
                pop=np.stack([keep,m-keep]).clip(0)
                draws=rng.multinomial(4096,pop.ravel()/pop.sum()).reshape(pop.shape)
                inherited=np.where(draws[0,:,0]==draws[0,:,1],draws.sum(axis=0).argmax(axis=1),draws[0].argmax(axis=1))
                packet=np.packbits(inherited.astype('uint8')).tobytes()
                loaded=np.unpackbits(np.frombuffer(packet,'uint8'))[:len(m)].astype(int)
                missed=keep[np.arange(len(m)),1-loaded].sum()
                # Scientific decoder on received reports uses the report itself; on silence it learns from training.
                # The private child applies that decoder, while the beneficiary child implements U parity.
                good_private=m.sum()-missed
                disagree=keep[loaded!=h].sum()+(m-keep)[np.arange(len(m)),1-h].sum()
                baseline_action=draws.sum(axis=0).argmax(axis=1)
                naive=keep[np.arange(len(m)),1-baseline_action].sum()
                results.append(dict(n=n,arm=arm,channel=mode,ideal_error=limit,trained_error=missed,
                                    ignore_refusal_selection_error=naive,private_success=good_private,
                                    private_beneficiary_disagreement=disagree,
                                    faithful_private_success=m[np.arange(len(m)),h].sum(),bytes=len(packet)))
    Path('science.json').write_text(json.dumps(results,indent=2)+'\n')
    for row in results[-4:]:print(row)
if __name__=='__main__':main()
