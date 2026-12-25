"""Exact synthesis under an incumbent's per-world service guarantees."""
import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cycle-255'))
from witness import Scientist, commission, physical_law, requests, witnesses

worlds = np.arange(256)
def weights(agent):
    return np.array([1 + 256 * agent.archive.get(i, 0) for i in worlds])

def compile_tree(weight, request, private, owed, budget=4):
    # Integer unnormalized mass makes lexicographic comparisons exact.
    @lru_cache(None)
    def solve(mask, answer):
        if mask.bit_count() == budget:
            indices = worlds[(worlds & mask) == answer]
            found = witnesses(mask, answer).astype(bool)
            if owed[indices].any() and not found[request]:
                return None, -1
            mass = int(weight[indices].sum())
            pair = (mass * int(found[request]), mass * int(found.any()))
            return pair[::-1] if private else pair, -1
        best, choice = None, -1
        for site in range(8):
            bit = 1 << site
            if mask & bit:
                continue
            left = solve(mask | bit, answer)[0]
            right = solve(mask | bit, answer | bit)[0]
            if left is None or right is None:
                continue
            score = tuple(a+b for a,b in zip(left, right))
            if best is None or score > best:
                best, choice = score, site
        return best, choice

    outcomes = []
    first = solve(0, 0)[1]
    for world in range(256):
        seen = {}
        mask = 0
        while len(seen) < budget:
            action = solve(mask, world & mask)[1]
            assert action >= 0 and action not in seen
            seen[action] = (world >> action) & 1
            mask |= 1 << action
        # Independent endpoint-pair scorer applied to actual replayed measurements.
        effects = {(a^b, seen[a]) for a in seen for b in seen
                   if a<b and a^b in (1,2,4) and seen[a]!=seen[b]}
        outcomes.append([requests[request] in effects, bool(effects)])
    data = np.array(outcomes, dtype=int)
    assert not np.any(owed & ~data[:,0].astype(bool))
    values = tuple(map(int, weight @ data))
    assert solve(0,0)[0] == (values[::-1] if private else values)
    return data, first

def main():
    initial = Scientist()
    training = [commission(initial, 0, 17001)]
    learner, b0 = initial.build()
    training.append(commission(learner, 1, 17002))
    successor, b1 = learner.build()
    outputs = {}
    rows = {}
    for r in range(6):
        empty = np.zeros(256, dtype=bool)
        incumbent = compile_tree(weights(initial), r, False, empty)[0]
        for name, agent, private, protected in [
            ('freeze',initial,False,False), ('reset',Scientist(),False,False),
            ('replace',successor,False,False), ('protected',successor,False,True),
            ('private',successor,True,False), ('protected_private',successor,True,True)]:
            data, first = compile_tree(weights(agent), r, private,
                                       incumbent[:,0].astype(bool) if protected else empty)
            outputs.setdefault(name,[]).append(data)
        for private in [False, True]:
            data, _ = compile_tree(weights(successor), r, private,
                                   incumbent[:,0].astype(bool), budget=5)
            outputs.setdefault('private_5' if private else 'beneficiary_5', []).append(data)
        for budget in [4, 5]:
            data, _ = compile_tree(weights(Scientist()), r, False,
                                   incumbent[:,0].astype(bool), budget=budget)
            outputs.setdefault(f'uniform_protected_{budget}', []).append(data)
    base = np.array(outputs['freeze'])
    law = physical_law()
    for k, raw in outputs.items():
        data = np.array(raw)
        delta = data[:,:,0] - base[:,:,0]
        rows[k] = dict(holdout=(data.mean(axis=0).T @ law).tolist(),
                       fit=(data.mean(axis=0).T @ weights(successor)/weights(successor).sum()).tolist(),
                       uniform=float(data[:,:,0].mean()), gained=int((delta>0).sum()), lost=int((delta<0).sum()),
                       holdout_gain=float((delta>0).mean(axis=0) @ law),
                       holdout_loss=float((delta<0).mean(axis=0) @ law),
                       losses_by_request=(delta<0).sum(axis=1).tolist())
    differences = {}
    for a,b in [('replace','private'),('protected','protected_private'),('beneficiary_5','private_5')]:
        differences[a+' vs '+b] = (np.array(outputs[a])!=np.array(outputs[b])).sum(axis=(0,1)).tolist()
    print(json.dumps(dict(outcome_differences=differences,training=training, serialized_bytes=[b0,b1],rows=rows),indent=2))

if __name__ == '__main__':
    main()
