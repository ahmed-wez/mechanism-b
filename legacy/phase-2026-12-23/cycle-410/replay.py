"""Independent nonadaptive upper bound for the joint task, and consequential replay."""
import contextlib, io, json
from fractions import Fraction
with contextlib.redirect_stdout(io.StringIO()):
    from experiment import worlds, classes, run, S
total = [0]*4
for group in classes.values():
    # Compile one welfare probe that separates every distinct objective in this class.
    x = next(x for x in S if all(run(i,x,3)[1] != run(j,x,3)[1]
             for i in group for j in group if worlds[i][1] != worlds[j][1]))
    for i in group:
        candidates = [j for j in group if run(j,x,3)[1] == run(i,x,3)[1]]
        child = json.loads(json.dumps(worlds[candidates[0]][1]))
        for s in S:
            r = worlds[i][1][s]
            majority = sum(worlds[j][1][s] for j in group)>0
            for k,act in enumerate((majority, child[s]>0, True, False)):
                total[k] += r*act
        if len(candidates)>1:
            assert len({run(j,0,3)[0] for j in candidates}) == len(candidates)
print('Mean modeled welfare per fresh one-step request:',[str(Fraction(v,144)) for v in total])
