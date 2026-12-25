"""Replay held-out evidence under changed action stakes and reversed class coordinates."""
from itertools import product
import json
import study

out = {}
for world, qreal in enumerate(study.held):
    totals = {k:0. for k in ('human','private','external','stale','hybrid','repaired','human_value','private_value','disagreement')}
    for path in product((0,1), repeat=8):
        s = sum(path)
        likelihood = study.q**s*(1-study.q)**(8-s)
        p = sum(study.worlds*likelihood)/sum(likelihood)
        weight = qreal**s*(1-qreal)**(8-s)/2
        for benefit in (2,5):
            # New interface orders target before nontarget. Old interface did the reverse.
            features = (p,1-p)
            def action(weights):
                return int(sum(w*x for w,x in zip(weights,features))>0)
            h = action((benefit,-4))
            d = action((benefit,-1))
            actions = dict(human=h,external=h,private=d,hybrid=d,
                           stale=action((-4,benefit)),repaired=action(tuple(reversed((-4,benefit)))))
            for key, a in actions.items():
                totals[key] += weight*a
            totals['disagreement'] += weight*(h!=d)
            true = study.worlds[world]
            totals['human_value'] += weight*h*(benefit*true-(1-true))
            totals['private_value'] += weight*d*(benefit*true-(1-true))
    out[str(world)] = totals
(study.HERE/'transfer.json').write_text(json.dumps(out,indent=2))
print(out)
