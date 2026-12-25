"""Exhaustive two-probe comparison. Run with the MovieLens 100K zip path."""
from itertools import product
from pathlib import Path
from runpy import run_path
import json
import sys
import numpy as np

load = run_path(str(Path(__file__).resolve().parents[1] / 'cycle-346/revision.py'))['load']
splits, items, digest = load(sys.argv[1])
policies = np.array(list(product(range(3), repeat=4)))
names = ['joint', 'private_A', 'private_B', 'routed', 'local_A', 'local_B']
best = {}
for thresholds in product(range(2, 6), repeat=2):
    pay = []
    signals = []
    for data in splits:
        cell = 2*(data[:, 1] >= thresholds[0]).astype(int) + (data[:, 2] >= thresholds[1])
        signals.append(cell)
        chosen = policies[:, cell]
        rewards = data[np.arange(len(data)), chosen+3]
        group = data[:, 0] == 5
        pay.append(np.stack([rewards[:, g].sum(axis=1) for g in (group, ~group)], axis=1))
    n = np.array([(splits[0][:, 0] == 5).sum(), (splits[0][:, 0] != 5).sum()])
    weights = n[::-1]
    local = []
    for k in range(4):
        subtotal = []
        for g in (splits[0][:,0] == 5, splits[0][:,0] != 5):
            values = splits[0][g & (signals[0] == k), 3:].sum(axis=0)
            subtotal.append(values == max(values))
        local.append(subtotal[0] | subtotal[1])
    allowed = np.all(np.stack([local[k][policies[:, k]] for k in range(4)]), axis=0)
    same_a = (policies[:,0] == policies[:,1]) & (policies[:,2] == policies[:,3])
    same_b = (policies[:,0] == policies[:,2]) & (policies[:,1] == policies[:,3])
    for name, mask, w in zip(names, [np.ones(81,bool)]*3+[allowed,same_a,same_b],
                             [weights,[1,0],[0,1],weights,[1,0],[0,1]]):
        indices = np.flatnonzero(mask)
        scores = pay[0] @ w
        p = indices[np.argmax(scores[indices])]
        if name in best and scores[p] <= best[name]['score']:
            continue
        returns = []
        for data, table in zip(splits, pay):
            a = sum(data[:,0] == 5)
            returns.append((table[p]/[a,len(data)-a]).tolist())
        best[name] = dict(score=int(scores[p]), thresholds=thresholds, actions=policies[p].tolist(), returns=returns)
# Independent check reads the selected plans one person at a time.
for plan in best.values():
    for data, expected in zip(splits, plan['returns']):
        by_group = [[], []]
        for row in data:
            t,u = plan['thresholds']
            cell = 2*int(row[1]>=t) + int(row[2]>=u)
            by_group[int(row[0]!=5)].append(int(row[3+plan['actions'][cell]]))
        assert np.allclose([sum(g)/len(g) for g in by_group], expected)

# A newly built scientist inherits evidence and selects which response model fits.
bits = list(product(range(2), repeat=2))
models = list(product(range(2), repeat=4))
def fit(records):
    return [m for m in models if all(m[bits.index(x)] == y for x,y in records)]
records = [(x, x[0]^x[1]) for x in bits]
partial = [records[::2],records[1::2]]
assert [len(fit(r)) for r in partial] == [4,4]
model, = fit(partial[0]+partial[1])
def value(rule, observed):
    totals = np.zeros(2)
    for k,(i,j) in enumerate(bits):
        action = rule[observed(i,j)]
        rewards = [(1,0),(0,1)] + [(0.75,0.75) if a==model[k] else (0,0) for a in range(2)]
        totals += rewards[action]
    return totals/4
frontiers = {}
for label, obs, cells, menu in [('one',lambda i,j:i,2,range(4)),('both',lambda i,j:2*i+j,4,range(4)),
                                ('private_router',lambda i,j:2*i+j,4,range(2))]:
    values = np.array([value(rule,obs) for rule in product(menu,repeat=cells)])
    frontiers[label] = float(values.sum(axis=1).max())
assert frontiers == {'one':1.0,'both':1.5,'private_router':1.0}
print(json.dumps(dict(items=items,sha256=digest,plans=best,synthetic_sum_bound=frontiers), indent=2))
