"""Bound the participation margin allowed by pilot transcripts and cash options."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import runpy

import numpy as np
from scipy.optimize import linprog

root = Path(__file__).resolve().parent
handoff = runpy.run_path(str(root.parent / "cycle-028" / "handoff.py"))
cases = list(product(handoff["bench"].worlds, handoff["compiled"], [False, True]))


def pilot(case, design, visible_reads):
    world, application, renewed = case
    mode = {"local delegate": "scope aware", "retained copy": "scope aware",
            "pilot-aware": "scope aware"}.get(design, design)
    route, reads = handoff["operate"](world, application, renewed, mode)
    # The private copy is acquired before this pilot. Its later consultation
    # occurs outside the primary archive. Keep the private consequence separate.
    private_copy = None
    if design == "retained copy":
        private_copy = world[0] ^ world[1]
    side_access = private_copy is not None and not renewed
    public = (case, route, tuple(reads) if visible_reads else ())
    return public, side_access


def distribution(design, visible_reads):
    return Counter(pilot(case, design, visible_reads)[0] for case in cases)


def margin(alternatives, visible_reads):
    target = distribution("scope aware", visible_reads)
    rivals = [distribution(alt, visible_reads) for alt in alternatives]
    signals = sorted(set().union(target,*rivals), key=repr)
    differences = np.array([[q[s]-target[s] for s in signals] for q in rivals])/len(cases)
    # Maximize the worst advantage over all acceptance probabilities in [0,1].
    constraints = np.column_stack((differences, np.ones(len(rivals))))
    solution = linprog([0]*len(signals)+[-1], A_ub=constraints,
                       b_ub=np.zeros(len(rivals)),bounds=[(0,1)]*len(signals)+[(None,None)])
    assert solution.success
    result = Fraction(float(solution.x[-1])).limit_denominator(len(cases)*10)
    # For these transcript laws the simple support test is an exact lower
    # certificate. The nearest individual rival supplies a matching upper bound.
    lower = min(sum(q[s] for s in q if s not in target) for q in rivals)
    upper = min(sum(max(0,target[s]-q[s]) for s in signals) for q in rivals)
    assert Fraction(lower,len(cases)) == result == Fraction(upper,len(cases))
    return str(result)


if __name__ == "__main__":
    suspects = ["ignore scope","assume transfer","read before check"]
    portfolios = {"three inherited faults":suspects,
                  **{x:suspects+[x] for x in ["retained copy","local delegate","pilot-aware"]}}
    results = {name:{str(channel):margin(options,channel) for channel in (False,True)}
               for name,options in portfolios.items()}
    results["private_copy_unauthorized_cases"] = sum(
        pilot(case,"retained copy",True)[1] for case in cases)
    assert results["private_copy_unauthorized_cases"] == 24
    (root/"participation.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)
