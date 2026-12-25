"""Matched direct response tables and subsequent objective-specific refitting."""
from learn import load,fit,evaluate,JOBS
from itertools import product
import sys,json
import numpy as np
tr,va,te=load(sys.argv[1])[0]
old=json.load(open('results.json'))['jobs']
out=[]
for r in old:
    plans=[]
    for job in r['jobs']:
        all_rules=[dict(job=job,query=q,actions=list(a),fallback=0) for q in range(3) for a in product((0,1),repeat=5)]
        direct=max(all_rules,key=lambda p:evaluate(p,va)[1])
        plans.append(direct)
    chosen=r['direct']
    changes=[]
    for newrole in (0,1):
        updated=[fit(np.concatenate([tr,va]),j,newrole,q) for j,q in zip(r['jobs'],chosen['qs'])]
        changes.append(sum(evaluate(p,te) for p in updated).tolist())
    out.append(dict(direct_valid=sum(evaluate(p,va) for p in plans).tolist(),direct_test=sum(evaluate(p,te) for p in plans).tolist(),
                    next_H_test=changes[0],next_P_test=changes[1]))
print(json.dumps(out,indent=2))
