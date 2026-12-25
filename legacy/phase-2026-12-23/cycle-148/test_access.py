"""Run from this directory. Local finite experiment with an independent LP check."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

states = np.array(list(itertools.product((-1, 1), repeat=3)))
secret = np.prod(states, axis=1)
prior = np.full(8, 1 / 8)


def admissibility(depth):
    rows = [np.ones(8)]
    for size in range(depth + 1):
        for fields in itertools.combinations(range(3), size):
            for values in itertools.product((-1, 1), repeat=size):
                matches = np.all(states[:, fields] == values, axis=1)
                rows.append(secret * matches)
    return np.array(rows)


def unrestricted_accuracy(demand, depth):
    # A posterior may sit in any octant. Optimize for each possible service policy.
    rows = admissibility(depth)
    rhs = np.zeros(len(rows))
    rhs[0] = 1
    best = 0
    for actions in states:
        score = (states == actions) @ demand
        opt = linprog(-score, A_eq=rows, b_eq=rhs, bounds=(0, 1))
        assert opt.success
        best = max(best, -opt.fun)
    return best


def private_success(fields):
    groups = {}
    for x, s in zip(states, secret):
        key = tuple(x[list(fields)])
        groups.setdefault(key, []).append(s)
    return sum(max(y.count(1), y.count(-1)) for y in groups.values()) / 8


def learn(seed, demand, remount=False):
    rng = np.random.default_rng(seed)
    # Shuffled, possibly inverted readouts. Fit which physical port to expose
    # and how the later investigator should use its sign on each task.
    perm = rng.permutation(3)
    sign = rng.choice([-1, 1], size=3)
    def fixtures(n):
        x = states[rng.integers(0, 8, n)]
        task = rng.choice(3, n, p=demand)
        return x[:, perm] * sign, task, x[np.arange(n), task]
    readings, task, label = fixtures(96)
    models = []
    for port in range(3):
        rules = {}
        correct = 0
        for job, observed in itertools.product(range(3), (-1, 1)):
            group = label[(task == job) & (readings[:, port] == observed)]
            answer = 1 if group.sum() >= 0 else -1
            rules[job, observed] = answer
            correct += np.count_nonzero(group == answer)
        models.append((correct, port, rules))
    _, port, rule = max(models, key=lambda item: item[0])
    if remount:
        perm = rng.permutation(3)
        sign = rng.choice([-1, 1], size=3)
    readings, task, label = fixtures(4096)
    predictions = [rule[job, value] for job, value in zip(task, readings[:, port])]
    return int(perm[port]), float(np.mean(predictions == label))


if __name__ == '__main__':
    demand = np.array([.55, .30, .15])
    optimum = [unrestricted_accuracy(demand, depth) for depth in range(3)]
    assert np.allclose(optimum, [.925, .775, .5])
    assert private_success([0, 1]) == .5 and private_success([0, 1, 2]) == 1
    trials = [learn(seed, demand) for seed in range(64)]
    stale = [learn(seed, demand, remount=True)[1] for seed in range(64)]
    result = dict(remount_unrepaired_mean=np.mean(stale),upper_bounds=optimum, port_counts=np.bincount([p for p,_ in trials],minlength=3).tolist(),
                  mean_test_accuracy=np.mean([v for _,v in trials]), seeds=trials)
    Path('results.json').write_text(json.dumps(result, indent=2))
    print({k:v for k,v in result.items() if k != 'seeds'})
