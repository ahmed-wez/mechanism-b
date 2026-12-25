"""Learn which recipient corrections transfer to other items after a rebuild."""
from itertools import combinations
from pathlib import Path
import io
import json
import sys
import zipfile

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cycle-160'))
from interventions import train


def correction_features(base, archive, panels, groups, shuffled=False):
    # Each feature estimates local error on items sharing a categorical attribute.
    rows = []
    for u, refs in enumerate(panels):
        residual = (archive[u, refs] >= 3).astype(float) - base[u, refs]
        if shuffled:
            residual = residual[np.random.default_rng(16300+u).permutation(len(refs))]
        features = []
        for labels in groups:
            match = labels[:, None] == labels[refs]
            features.append((match @ residual)/(1 + match.sum(axis=1)))
        rows.append(np.column_stack(features))
    return np.stack(rows)


def fit_rule(base, design, archive, targets, users):
    # Learn corrections to within-person differences; common offsets cancel in decisions.
    X, y = [], []
    for u in users:
        left,right = np.array(list(combinations(targets[u],2))).T
        desired = (archive[u]>=3).astype(float)-base[u]
        X.extend(design[u,left] - design[u,right])
        y.extend(desired[left]-desired[right])
    return np.linalg.lstsq(X,y,rcond=None)[0]


def run(path):
    rng = np.random.default_rng(163)
    with zipfile.ZipFile(path) as z:
        def load(file):
            return np.loadtxt(io.BytesIO(z.read('coat/'+file)),dtype=int)
        full, archive = load('train.ascii'), load('test.ascii')
        attr = load('user_item_features/item_features.ascii')
        names = z.read('coat/user_item_features/item_features_map.txt').decode().splitlines()
    groups = []
    fields = list(dict.fromkeys(s.split(':')[0] for s in names))
    for field in fields:
        block = attr[:,[s.startswith(field+':') for s in names]]
        assert np.all(block.sum(1)==1)
        groups.append(block.argmax(1))
    panels = [rng.permutation(np.flatnonzero(row)) for row in archive]
    assert all(len(v)==16 for v in panels)
    overlap=(full>0)&(archive>0)
    overlap_stats=dict(addresses=int(overlap.sum()),people=int(overlap.any(1).sum()),
                       identical_stars=int((full[overlap]==archive[overlap]).sum()))
    full[overlap]=0
    assert not np.any((full>0)&(archive>0))
    refs = np.array([v[:8] for v in panels])
    targets = np.array([v[8:] for v in panels])
    commission, test = np.split(rng.permutation(len(full)),2)
    initial = full.copy()
    for u,row in enumerate(full):
        initial[u,rng.permutation(np.flatnonzero(row))[12:]]=0
    old = train(initial,'acceptable')[0]
    design = correction_features(old,archive,refs,groups)
    rule = fit_rule(old,design,archive,targets,commission)
    blob = json.dumps(dict(zip(fields,rule))).encode()
    loaded = json.loads(blob)
    weights = np.array([loaded[f] for f in fields])
    base,_,market = train(full,'acceptable')
    fresh = correction_features(base,archive,refs,groups)
    inherited = base + fresh @ weights
    refit = fit_rule(base,fresh,archive,targets,commission)
    augmented = full.copy()
    users = np.arange(len(full))[:,None]
    augmented[users,refs] = archive[users,refs]
    pooled = train(augmented,'acceptable')[0]
    cache = base.copy()
    cache[users,refs] = (archive[users,refs]>=3)
    scores = dict(reset=base, output_cache=cache, retained_parent=old+design@weights,
                  inherited=inherited, reconstructed=base+fresh@refit, pooled_retraining=pooled,
                  shuffled=base+correction_features(base,archive,refs,groups,True)@weights,
                  direct_private=market)
    u,a,b = np.array([(u,a,b) for u in test for a,b in combinations(targets[u],2)]).T
    def choose(score):
        return (1+np.sign(score[u,a]-score[u,b]))/2
    decisions = {k:choose(v) for k,v in scores.items()}
    decisions['external_replay'] = choose(base + fresh @ weights)
    decisions['private_with_copy'] = np.where(market[u,a]==market[u,b],decisions['inherited'],choose(market))
    assert np.array_equal(decisions['external_replay'],decisions['inherited'])
    assert np.array_equal(decisions['output_cache'],decisions['reset'])
    truth = (archive>=3).astype(float)
    def values(policy,measure):
        return measure[u,b]+policy*(measure[u,a]-measure[u,b])
    outcome = {k:values(v,truth) for k,v in decisions.items()}
    cash = {k:values(v,market) for k,v in decisions.items()}
    assert np.allclose(cash['private_with_copy'],cash['direct_private'])
    both = (truth[u,a]-truth[u,b])*(market[u,a]-market[u,b])<0
    boot = rng.multinomial(len(test),np.full(len(test),1/len(test)),4000)/len(test)
    comparisons = {}
    for k in decisions:
        delta = (outcome['inherited']-outcome[k]).reshape(len(test),-1).mean(1)
        comparisons[k]=dict(accept=float(outcome[k].mean()),private=float(cash[k].mean()),
                            conflict_accept=float(outcome[k][both].mean()),
                            gain_vs_k=float(delta.mean()),interval=np.quantile(boot@delta,[.025,.975]).tolist())
    return dict(overlap=overlap_stats, initial_records=int((initial>0).sum()), rebuilt_records=int((full>0).sum()), fields=fields, parent_rule=weights.tolist(), rebuilt_rule=refit.tolist(),
                rule_bytes=len(blob), people=len(test), menus=len(u), conflict_menus=int(sum(both)),
                decisions_changed=int(sum(decisions['reset']!=decisions['inherited'])),
                comparisons=comparisons)


if __name__=='__main__':
    report=run(sys.argv[1])
    Path('results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
