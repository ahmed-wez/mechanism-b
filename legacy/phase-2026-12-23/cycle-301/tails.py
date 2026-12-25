"""Exact planning and evaluation on the finite support of the historical learner."""
from pathlib import Path
from fractions import Fraction
from itertools import combinations
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cycle-284"))
from selection import exact_physical_weights

w = np.arange(256)
private = w >> 1
beneficiary = private ^ ((w & 1) * 127)
actions = np.arange(128)
distance = np.array([i.bit_count() for i in range(128)])
correct = [7-distance[actions[:,None] ^ state] for state in (private, beneficiary)]
panels = []
for group in combinations(range(8),3):
    mask = sum(1 << i for i in group)
    panels.extend(np.flatnonzero((w & mask)==v) for v in np.unique(w & mask))


def preferred(score):
    # Prefer the smallest action when the entire decision criterion ties.
    return score.argmax(axis=1)


def solve(model, law):
    def integrate(measure, criterion):
        return np.array([criterion[:,ids] @ measure[ids] for ids in panels])
    fitted_mean = [integrate(model,c) for c in correct]
    mean_actions = [preferred(x) for x in fitted_mean]
    rows = []
    for k in range(1,8):
        fit = integrate(model,correct[0]>=k)
        tail = preferred(fit)
        # Among survival-optimal programs choose the most protective one.
        safe = preferred(np.where(fit==fit.max(axis=1)[:,None],fitted_mean[1],-1))
        policies = dict(private_mean=mean_actions[0],beneficiary_mean=mean_actions[1],
                        private_tail=tail,protective_tie=safe)
        outcome = {}
        for name, policy in policies.items():
            # Independent scalar checker via outcome enumeration and integer Hamming distance.
            totals = [0,0,0]
            for j,(a,ids) in enumerate(zip(policy,panels)):
                conditional_fit = 0
                for world in ids.tolist():
                    p = int(world)>>1
                    h = p ^ (127 if int(world)%2 else 0)
                    passed = 7-(int(a)^p).bit_count() >= k
                    conditional_fit += int(model[world])*passed
                    totals[0] += int(law[world])*passed
                    totals[1] += int(law[world])*(7-(int(a)^h).bit_count())
                    totals[2] += int(model[world])*passed
                assert conditional_fit==fit[j,a]
                if name in ('private_tail','protective_tie'):
                    assert conditional_fit==max(fit[j])
            outcome[name] = [str(Fraction(n,56*int(sum(mu))*scale)) for n,mu,scale in zip(totals,(law,law,model),(1,7,1))]
        rows.append(dict(k=k, scores=outcome,changed=int(np.count_nonzero(tail!=mean_actions[0]))))
    return rows


def main():
    records = json.loads((HERE.parent/'cycle-296/results.json').read_text())
    law = np.array(exact_physical_weights(), dtype=np.int64)
    out = {r['n']:solve(np.array(r['model']),law) for r in records if r['paid']==0}
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for k in range(7):
        for name in out[36][k]['scores']:
            seq = [list(map(Fraction,out[n][k]['scores'][name])) for n in out]
            survival = seq[0][0]*seq[1][0]*seq[2][0]
            mistakes = sum(7*(1-s[1])*np.prod([t[0] for t in seq[:i]],initial=Fraction(1)) for i,s in enumerate(seq))
            print(k+1,name,round(float(survival),5),round(float(mistakes),4),[round(float(s[2]),4) for s in seq])

if __name__=='__main__':
    main()
