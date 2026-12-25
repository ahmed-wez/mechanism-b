"""Independent integer checks for the one-read information price and inherited shared calibration."""
from fractions import Fraction as F
import json
import numpy as np
from instrument import library

def run():
    _,Y=library(8);J=list(range(0,256,17));A=255**2
    private=np.array([min(((Y-t)**2).sum(0)) for t in J])
    opt=F(sum(map(int,private)),6*16*A)
    known=F(sum(int(np.min((row-t)**2)) for row in Y for t in J),6*16*A)
    score=1-opt;oracle=1-known;gain=oracle-score
    # A distinct response for each kernel makes full information feasible in one slot.
    assert len(set(Y[:,3]))==6
    threshold=int(oracle//gain)+1
    assert threshold==json.load(open('commission.json'))['(16, 0)']['first_profitable']
    # Four-target static plan attains every instrument's individual private optimum.
    actions={}
    for t in (0,64,191,255):
        sq=(Y-t)**2
        matches=np.flatnonzero((sq==sq.min(1)[:,None]).all(0))
        assert len(matches);actions[t]=int(matches[0])
    holder=5000
    # Founder pays by sacrificing the first of its own service slots. Recipients learn if transfer succeeds.
    # The decision is simultaneous across recipients; no second commissioning window after delivery.
    advantage=lambda r:(holder-1)*oracle-holder*score+9*holder*r*gain
    cutoff=(oracle-holder*gain)/(9*holder*gain)
    return dict(same_command_per_target=actions,break_even_batch=threshold,
                optimal_known_minus_unknown_per_job=str(gain),one_read_exact_check=[str((threshold-j)*gain-oracle) for j in (1,0)],
                ten_batches_of_5000=dict(exact_delivery_threshold=str(cutoff),threshold=float(cutoff),
                    extra_private_units={str(r):float(advantage(r)) for r in (F(0),F(1,2),F(1))}))
if __name__=='__main__':print(json.dumps(run(),indent=2))
