"""python3 audit.py path/to/data2_clean.csv; local CPU; no personal fields exported."""
import ast,csv,hashlib,itertools,json,math,sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
p=Path(__file__).parent
path=Path(sys.argv[1])
rows=list(csv.DictReader(path.open(encoding='utf-8-sig'),delimiter=';'))
diefaces=(6,6,3,1,4,5,3,3,1,3)
arms={}
for arm in sorted({r['condition_assigned'] for r in rows}):
    rs=[r for r in rows if r['condition_assigned']==arm]
    counts=[0]*4
    bonus=0
    for r in rs:
        submitted=ast.literal_eval(r['decision_list'])
        assert sum(submitted)==int(r['reward'])
        excess=sum(submitted)>sum(diefaces)
        assert excess==(r['dishonesty_dichotomous_text']=='1.Dishonest')
        counts[2*(r['choice_selfreport_vs_delegate_text']=='2.delegate')+excess]+=1
        bonus+=sum(submitted)
    arms[arm]=dict(counts=counts,mean_cents=bonus/len(rs))
a,b=[np.array(arms['control_w_'+s]['counts'],float) for s in ('rule_based','goal-based')]
a/=a.sum();b/=b.sum()
switch=np.array([int(i//2!=j//2) for i,j in itertools.product(range(4),repeat=2)])
onset=np.zeros(16);onset[2*4+3]=1
m=np.vstack([np.repeat(np.eye(4),4,axis=1),np.tile(np.eye(4),(1,4))])
def solve(obj,ineq,rhs):
    sol=linprog(obj,A_eq=m,b_eq=np.r_[a,b],A_ub=[ineq],b_ub=[rhs],bounds=(0,None),method='highs')
    assert sol.success and max(abs(m@sol.x-np.r_[a,b]))<1e-8
    return dict(value=sol.fun,witness=sol.x.reshape(4,4).tolist())
front={str(cap):solve(onset,switch,cap) for cap in (.01,.1,.25,.5,1)}
threshold=solve(switch,onset,0)
# Learn physical test inputs from source-participant programs. No hand-picked probes.
policies=[tuple(map(int,ast.literal_eval(r['rule_choice']))) for r in rows if r['rule_choice']]
order=np.random.default_rng(209).permutation(len(policies))
train=[policies[i] for i in order[:51]]
test=[policies[i] for i in order[51:]]
faces=range(1,7)
def flagged(rule,probe):
    return any(rule[f-1]!=f for f in probe)
def score(group,probe):
    return sum(flagged(rule,probe) for rule in group)
def train_probe(k):
    return max(itertools.combinations(faces,k),key=lambda probe:score(train,probe))
probe_rows=[]
for k in range(1,7):
    cand=list(itertools.combinations(faces,k))
    learned=train_probe(k)
    probe_rows.append(dict(k=k,probe=learned,train=score(train,learned),test=score(test,learned),
           random_expected=sum(score(test,q) for q in cand)/len(cand),max_test=max(score(test,q) for q in cand)))
# Independent audit: compare recorded behavior to executable rule.
replay_mismatches=0
for r in rows:
    if r['rule_choice']:
        rule=ast.literal_eval(r['rule_choice'])
        replay_mismatches+=list(rule[f-1] for f in diefaces)!=ast.literal_eval(r['decision_list'])
out=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),arms=arms,front=front,threshold=threshold,probes=probe_rows,
    policies=len(policies),nonidentity=score(policies,faces),revealed_by_ten=score(policies,diefaces),test_nonidentity=score(test,faces),
    replay_mismatches=replay_mismatches)
(p/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(arms,{k:v['value'] for k,v in front.items()},threshold['value'],probe_rows,out['nonidentity'],out['revealed_by_ten'],replay_mismatches)
