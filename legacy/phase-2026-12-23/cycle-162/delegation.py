"""Sharp bounds conditional on the study's rounded delegation rates."""
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

states = list(product(range(2), repeat=3))  # delegation without/with early edits, conflict
p, q = .12, .30
d0, d1, conflict = np.array(states).T
net = (d1 - d0) * conflict


def extrema(effect, prevalence=None, monotone=False):
    rows = [np.ones(8), d0, d1]
    targets = [1, p, q]
    if prevalence is not None:
        rows.append(conflict)
        targets.append(prevalence)
    ranges = [(0, 0 if monotone and initial > edited else None)
              for initial, edited, _ in states]
    output = []
    for sign in [1, -1]:
        fit = linprog(sign * effect, A_eq=rows, b_eq=targets, bounds=ranges)
        assert fit.success and np.allclose(np.array(rows) @ fit.x, targets)
        assert min(fit.x) >= -1e-10
        output.append(dict(value=round(float(effect @ fit.x), 10),
                           witness=fit.x.round(10).tolist()))
    return output


def analytic(r):
    # Choose how much of each arm's delegation is in the conflict group.
    # Any two choices in the marginal intervals coexist by coupling independently
    # within both the conflict group and its complement.
    return [max(0, q+r-1)-min(p,r), min(q,r)-max(0,p+r-1)]


if __name__ == '__main__':
    output = dict(states=states, newly_delegating=extrema((1-d0)*d1),
                  abandoning=extrema(d0*(1-d1)), unknown_conflict=extrema(net),
                  by_prevalence={})
    for r in [0, .01, .1, .25, .5, .95, 1]:
        free, mono = extrema(net,r), extrema(net,r,True)
        assert np.allclose([v['value'] for v in free], analytic(r))
        assert np.allclose([v['value'] for v in mono],
                           [max(0,q-p+r-1), min(q-p,r)])
        output['by_prevalence'][str(r)] = dict(unrestricted=free,monotone=mono)
    Path('results.json').write_text(json.dumps(output,indent=2)+'\n')
    for key in ['newly_delegating','abandoning','unknown_conflict']:
        print(key,[entry['value'] for entry in output[key]])
