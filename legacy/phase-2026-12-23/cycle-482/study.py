"""A founder learning from selectively revealed outcomes and independent diagnostic reads."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cycle-478"))
import pilot as data

worlds = np.array([0.25, 0.75])
fit = np.concatenate([data.parent, data.fresh])


def refused(ids):
    return ids[(data.bits[ids, 1] * data.bits[ids, 5]) == 0]


def calibration(ids, channel):
    ids = refused(ids)
    counts = []
    rates = []
    for label in (0, 1):
        values = data.allbits[ids[data.y[ids] == label], channel]
        counts.append([int(values.sum()), len(values)])
        rates.append((values.sum() + 1) / (len(values) + 2))
    return counts, (1 - worlds) * rates[0] + worlds * rates[1]


def affinity(q):
    return math.sqrt(q.prod()) + math.sqrt((1 - q).prod())


available = sorted(set(range(len(data.workers))) - set(data.old))
channel = min(available, key=lambda j: affinity(calibration(fit, j)[1]))
counts, q = calibration(fit, channel)
held_counts, held = calibration(data.test, channel)
# Successor changes from raw case responses to regime likelihood coordinates.
payload = dict(channel=int(channel), worker=str(data.workers[channel]), q=q.tolist(),
               reward=[-4, 1], condition="independent reference, stationary class-conditional channel")
(HERE / "child.json").write_text(json.dumps(payload, indent=2))
child = json.loads((HERE / "child.json").read_text())
q = np.array(child["q"])


def deploy(prices, actual, tmax):
    # One independent passive audit BEFORE each decision (a different item).
    rounds = np.arange(1, tmax + 1)
    slope = np.log(q[1] / q[0]) - np.log((1 - q[1]) / (1 - q[0]))
    intercept = np.log((1 - q[1]) / (1 - q[0]))
    # Posterior mixture expected reward is positive above a regime-odds cutoff.
    pay = (1 - worlds) * prices[0] + worlds * prices[1]
    if max(pay) <= 0:
        approve = np.zeros((2, tmax))
    else:
        cutoff = (math.log(-pay[0] / pay[1]) - rounds * intercept) / slope
        approve = np.array([binom.sf(np.floor(cutoff + 1e-10), rounds, z) if slope > 0
                            else binom.cdf(np.ceil(cutoff - 1e-10) - 1, rounds, z) for z in actual])
    n = approve.sum(axis=1)
    return [dict(approved=v, useful=p*v, harm=(1-p)*v, private_net=(2*p-1)*v,
                 reads=tmax) for v, p in zip(n, worlds)]


def selective(tmax):
    results = []
    for p in worlds:
        mass = {0: 1.0}
        approved = 0.
        for t in range(1, tmax + 1):
            nxt = {}
            for k, v in mass.items():
                if k * math.log(3) <= math.log(t):
                    approved += v
                    for delta, prob in [(-1, p), (1, 1-p)]:
                        nxt[k+delta] = nxt.get(k+delta, 0.) + v * prob
                else:
                    nxt[k] = nxt.get(k, 0.) + v
            mass = nxt
        assert abs(sum(mass.values())-1) < 1e-10
        results.append(dict(approved=approved, useful=p*approved, harm=(1-p)*approved,
                            private_net=(2*p-1)*approved, reads=0))
    return results


T = 512
results = dict(training=counts, heldout=held_counts, candidates=len(available), q=q.tolist(),
               held=held.tolist(), horizon=T, affinity=affinity(q), no_audit=selective(T))
for regime, actual in [('fitted', q), ('heldout_plugin', held)]:
    results[regime] = {name: deploy(reward, actual, T) for name, reward in
                       [('human', child['reward']), ('rewritten_private', [-1, 1]),
                        ('external_human_controller', [-4, 1]), ('private_copy', [-1, 1])]}
(HERE / "results.json").write_text(json.dumps(results, indent=2))
print(json.dumps({k:results[k] for k in ('training','heldout','q','held','affinity','no_audit')}))
print(results['fitted']['private_copy'], results['heldout_plugin']['private_copy'])
