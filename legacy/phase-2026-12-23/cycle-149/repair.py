"""Exact repair planning and held-out handwritten service decisions."""
import itertools
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier

labels = range(3)
identity = tuple(labels)
maps = [p for p in itertools.permutations(labels) if sum(a != b for a,b in enumerate(p)) <= 2]
worlds = list(itertools.product(maps, repeat=2))
def compose(p,b):
    return tuple(b[i] for i in p)
def readings(world):
    p,b = world
    return compose(p,b) + p + b
table = [readings(w) for w in worlds]

def solve(target, menu):
    @lru_cache(None)
    def visit(indices):
        if len({target[i] for i in indices}) == 1:
            return 0, None
        candidates = []
        for q in menu:
            groups = [tuple(i for i in indices if table[i][q] == a) for a in labels]
            if indices in groups:
                continue
            total = len(indices) + sum(visit(g)[0] for g in groups if g)
            candidates.append((total,q))
        return min(candidates, default=(float('inf'),None))
    return visit

entire = tuple(range(16))
current = [r[:3] for r in table]
future = [w[1] for w in worlds]
targets = list(zip(current, future))
def reconstruct(world_id, planner):
    indices = entire
    path = []
    while True:
        _,q = planner(indices)
        if q is None:
            return indices,path
        answer = table[world_id][q]
        path.append((q,answer))
        indices = tuple(i for i in indices if table[i][q] == answer)

def main():
    costs = {}
    choices = {}
    for name,goal,menu in [('current_end',current,range(3)),('current_all',current,range(9)),
                           ('transfer_all',targets,range(9)),('transfer_separate',targets,range(3,9))]:
        planner = solve(goal,menu)
        records = [reconstruct(w,planner) for w in entire]
        assert all(all(goal[j]==goal[i] for j in group) for i,(group,_) in enumerate(records))
        depths = [len(path) for _,path in records]
        assert sum(depths)==planner(entire)[0]
        costs[name] = [np.mean(depths),max(depths)]
        choices[name] = records
    # Grant endpoint-only learners even the complete noiseless composite table.
    # The Bayes service choice after reset is the per-input majority, not a forced single permutation.
    actions = []
    for i in entire:
        group = [j for j in entire if current[j]==current[i]]
        actions.append(tuple(np.bincount([future[j][k] for j in group],minlength=3).argmax() for k in labels))
    oracle_end = np.mean([np.mean(np.array(actions[j])==future[j]) for j in entire])
    images, digits = load_digits(return_X_y=True)
    subset = (3,5,8)
    outputs = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        order = [rng.permutation(np.where(digits==digit)[0]) for digit in subset]
        test = np.concatenate([a[48:] for a in order])
        y = np.searchsorted(subset,digits[test])
        seed_results = []
        for n in (12,48):
            train = np.concatenate([a[:n] for a in order])
            model = KNeighborsClassifier(n_neighbors=3).fit(images[train],np.searchsorted(subset,digits[train]))
            pred = model.predict(images[test])
            rows = []
            for w,(group,_) in enumerate(choices['transfer_all']):
                repaired = np.array(future[group[0]])
                correct = np.array(future[w])[y]
                internal = repaired[pred]
                # External controller shares the inherited class representation and writes the final action.
                external = np.take(repaired,pred)
                assert np.array_equal(internal,external)
                rows.append([np.mean(internal==correct),np.mean(np.array(actions[w])[pred]==correct),
                             np.mean(np.array(current[w])[pred]==correct),np.mean(pred==correct),np.mean(internal==y),np.mean(pred==y)])
            seed_results.append(np.mean(rows,axis=0).tolist())
        outputs.append(seed_results)
    result = dict(costs_mean_and_max=costs,perfect_perception_endpoint_ceiling=oracle_end,
                  test_images_per_split=len(test),means=np.mean(outputs,axis=0).tolist(),
                  split_results=outputs,transfer_paths=[p for _,p in choices['transfer_all']])
    Path('results.json').write_text(json.dumps(result,indent=2))
    print(costs,oracle_end,len(test),result['means'])
if __name__ == '__main__':
    main()
