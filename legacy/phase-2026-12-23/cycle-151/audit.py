"""Sharp marginal-data bounds using the published randomized invitation counts."""
from itertools import product
from math import sqrt
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.stats import fisher_exact

n = 1100
observed = np.array([61,72,64])
p = observed / n
profiles = np.array(list(product([0,1], repeat=3)))
rows = np.vstack([np.ones(8), profiles.T])
rhs = np.r_[1, p]

def bounds(values, A, b):
    answers = []
    witnesses = []
    for sign in [1,-1]:
        solution = linprog(sign*values, A_eq=A, b_eq=b, bounds=(0,None))
        assert solution.success and np.allclose(A@solution.x,b)
        answers.append(float(values @ solution.x))
        witnesses.append(solution.x.tolist())
    return dict(interval=answers,witnesses=witnesses)

best=bounds(profiles.max(1),rows,rhs)
assert np.allclose(best['interval'],[p.max(),p.sum()])
out={'invited_per_arm':n,'recorded_contributors':observed.tolist(),
     'propensities':p.tolist(),'oracle':best,
     'oracle_minus_best_fixed':(np.array(best['interval'])-p.max()).tolist(),
     'switchers_control_to_output':bounds((profiles[:,0]==0)*(profiles[:,1]==1),rows,rhs),
     'pairwise_two_sided_fisher_p':{}}
for i in [1,2]:
    out['pairwise_two_sided_fisher_p'][str(i)]=float(fisher_exact([[observed[0],n-observed[0]],
                                                      [observed[i],n-observed[i]]]).pvalue)
# Each error profile lists six per-question correctness indicators.
correct=np.array(list(product([0,1],repeat=6)))
constraints=np.vstack([np.ones(64),correct.min(1)])
out['field_intervals']={}
for q in [.35,.49,.45]:
    field=bounds(correct[:,0],constraints,[1,q])
    assert np.allclose(field['interval'],[q,1])
    out['field_intervals'][str(q)]=field['interval']
out['output_minus_control_field_accuracy']=[.49-1,1-.35]
Path('results.json').write_text(json.dumps(out,indent=2))
print({k:v for k,v in out.items() if k not in ('oracle','switchers_control_to_output')})
