"""One-bit handoff after local calibration. Run with T2-241's pinned CSV."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

def examples(features, outcomes, classes, base):
    predictions = features @ base
    errors = outcomes - predictions
    symbol = (errors[:, 0] > 0).astype(int) * 2 + (errors[:, 1] > 0)
    # Target of correction: the OTHER students' errors, weighting each
    # anchor equally and each of its peers equally within the anchor.
    targets = np.empty_like(errors)
    constants = np.empty_like(errors)
    keep = np.zeros(len(classes), dtype=bool)
    for c in np.unique(classes):
        idx = classes == c
        count = idx.sum()
        if count > 1:
            keep |= idx
            targets[idx] = (errors[idx].sum(0) - errors[idx]) / (count - 1)
            constants[idx] = ((errors[idx]**2).sum(0) - errors[idx]**2) / (count - 1)
    return symbol[keep], targets[keep], constants[keep]

def codec(training, testing, code):
    symbols, targets, _ = training
    values = np.array(code)
    messages = values[symbols]
    correction = np.array([targets[messages == m].mean(0) if np.any(messages == m)
                           else targets.mean(0) for m in range(max(code)+1)])
    def score(batch):
        symbols, means, squares = batch
        shift = correction[values[symbols]]
        return (squares - 2*means*shift + shift**2).mean(0).tolist()
    return dict(code=code,train=score(training),test=score(testing))

def run(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == '430055b4633eaaf87879bb38eb4b1c9425b91e1d7f529029dc1883e33d91df0a'
    data = pd.read_csv(path).query('Honors == 0')
    folds = {c:i%3 for _,g in data.groupby(['Year','GPTBase','GPTTutor'])
             for i,c in enumerate(sorted(g.Class.unique()))}
    wide = data.pivot(index=['Class','Student ID'],columns='Session',values=['Part3Tot','Part2Tot']).dropna()
    classes = wide.index.get_level_values('Class').to_numpy()
    fold = np.array([folds[c] for c in classes])
    y = [wide.loc[:,[('Part3Tot',s),('Part2Tot',s)]].to_numpy() for s in range(1,5)]
    x = [np.column_stack([np.ones(len(classes)), pair]) for pair in y]
    outputs = []
    for k in range(3):
        fit, design, test = (fold == ((k+j)%3) for j in range(3))
        old = np.linalg.lstsq(x[0][fit],y[1][fit],rcond=None)[0]
        new = np.linalg.lstsq(x[1][fit],y[2][fit],rcond=None)[0]
        train = examples(x[1][design],y[2][design],classes[design],old)
        held = examples(x[2][test],y[3][test],classes[test],new)
        binary = [codec(train,held,[(i>>j)&1 for j in range(4)]) for i in range(0,16,2)]
        # Fix the first codeword to zero: exchanging bit names gives identical fits.
        best = [min(binary,key=lambda c:c['train'][t]) for t in range(2)]
        pairs = list(zip(best[0]['code'], best[1]['code']))
        counts = {pair:sum(n for i,n in enumerate(np.bincount(held[0],minlength=4))
                           if pairs[i]==pair) for pair in set(pairs)}
        # Independent exhaustive decoder: each received bit selects one pair.
        from itertools import product
        exact = max(sum(max(a==pair,b==pair)*n for pair,n in counts.items())
                    for a,b in product(set(pairs),repeat=2))
        assert exact == sum(sorted(counts.values(),reverse=True)[:2])
        options = binary + [dict(code='skip',train=train[2].mean(0).tolist(),
                                 test=held[2].mean(0).tolist())]
        menu = [min(options,key=lambda c:c['train'][t]) for t in range(2)]
        outputs.append(dict(menu=menu,pair_states=len(counts),min_pair_errors=int(len(held[0])-exact),
                            train_support=np.bincount(train[0],minlength=4).tolist(),
                            test_support=np.bincount(held[0],minlength=4).tolist(),
                            all_binary=binary,best=best,
                            full=codec(train,held,[0,1,2,3]),
                            frozen=held[2].mean(0).tolist()))
    return outputs
if __name__ == '__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
