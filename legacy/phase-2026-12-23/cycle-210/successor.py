"""Exact experiment. Input is the public data2_clean.csv from Study 2."""
import ast,csv,json,sys,hashlib
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import numpy as np

P=Path(__file__).parent
FACES=tuple(range(6))
SETS=[s for n in range(1,7) for s in combinations(FACES,n)]
def unresolved(unknown,rule):
    counts=Counter(rule[f] for f in unknown)
    return len(unknown)-max(counts.values())

def fit(rules):
    return {s:sum(unresolved(s,r) for r in rules) for s in SETS}

def design(current,prior,n,cost):
    feasible=[s for s in SETS if len({current[f] for f in s})==1]
    return min(feasible,key=lambda s:(n*(6-len(s))+cost*prior[s],-len(s),s))

def construct(unprobed,wiring):
    # Standards are indexed by true face; the instrument returns its observed channel.
    return json.dumps({f:wiring[f] for f in FACES if f not in unprobed})

def investigate(packet,required,wiring):
    known={int(f):w for f,w in json.loads(packet).items()}
    remaining=[f for f in FACES if f not in known]
    leave=Counter(required[f] for f in remaining).most_common(1)[0][0]
    additional=[f for f in remaining if required[f]!=leave]
    for f in additional:
        known[f]=wiring[f]
    action=[leave]*6
    for f,w in known.items():
        action[w]=required[f]
    return action,len(additional)

path=Path(sys.argv[1])
with path.open(encoding='utf-8-sig') as stream:
    rows=list(csv.DictReader(stream,delimiter=';'))
rules=[tuple(map(int,ast.literal_eval(row['rule_choice']))) for row in rows if row['rule_choice']]
order=np.random.default_rng(209).permutation(len(rules))
train=[rules[i] for i in order[:51]]
test=[rules[i] for i in order[51:]]
honest=tuple(range(1,7))
# Nonidentity founders face a new task supplied by a separate held-out author.
founders=[r for r in train if r!=honest]
prior=fit(train)
learned={''.join(map(str,s)):v for s,v in prior.items()}
(P/'learned.json').write_text(json.dumps(dict(sample=len(train),remaining_work_sums=learned),indent=2)+'\n')
def evaluate(cost):
    result={}
    for method in ('learned','current_only','full','reset','oracle'):
        early=late=full=jobs=0
        for parent in founders:
            for child in test:
                if method=='oracle':
                    unknown=design(parent,fit([child]),1,cost)
                elif method=='full':
                    unknown=(5,)
                elif method=='learned':
                    unknown=design(parent,prior,len(train),cost)
                else:
                    unknown=design(parent,prior,len(train),0)
                early+=6-len(unknown)
                initial=FACES if method=='reset' else unknown
                late+=unresolved(initial,child)
                full+=len(unknown)==1
                jobs+=1
        result[method]=dict(pairs=jobs,early=early,late=late,full=full,
                            cost=float(Fraction(early+cost*late,jobs)))
    return result
runs={str(c):evaluate(c) for c in [Fraction(1),Fraction(3,2),Fraction(2),Fraction(4)]}
# Interpolation across all price ratios: lower envelope of finitely many affine costs.
# First ratio beyond which a fully informative design strictly beats every partial design.
thresholds=[]
for r in founders:
    eligible=[s for s in SETS if len(s)>1 and len({r[i] for i in s})==1]
    threshold=max((Fraction((len(s)-1)*len(train),prior[s]) for s in eligible),default=Fraction(0))
    thresholds.append(str(threshold))
# Physical interventions on the same inherited evidence, separate decisions on every channel.
rng=np.random.default_rng(210)
different=0; observations=0; totals=Counter()
for r in founders:
    for child in test:
        wiring=tuple(map(int,rng.permutation(6)))
        packet=construct(design(r,prior,len(train),2),wiring)
        action,additional=investigate(packet,child,wiring)
        redirected,private_work=investigate(packet,r,wiring)
        for f in FACES:
            assert action[wiring[f]]==child[f] and redirected[wiring[f]]==r[f]
            different+=action[wiring[f]]!=redirected[wiring[f]]
            observations+=1
        totals['late']+=additional
        totals['private_late']+=private_work
assert totals['late']==runs['2']['learned']['late']
out=dict(source=hashlib.sha256(path.read_bytes()).hexdigest(),train=len(train),test=len(test),founders=len(founders),
         current_multiplicities=dict(Counter(max(Counter(r).values()) for r in founders)),rates=runs,
         full_threshold_counts=dict(Counter(thresholds)),different=different,decisions=observations,physical=dict(totals))
(P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
