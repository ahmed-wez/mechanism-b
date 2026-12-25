"""Exact successor intervention under sparse drift, no access to hidden state during planning."""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
import json

class Scientist:
    def __init__(self, archive, stakeholders):
        self.archive = dict(archive)
        self.stakeholders = frozenset(stakeholders)

    def child(self, other):
        return Scientist(self.archive | other.archive, self.stakeholders | other.stakeholders)

    def investigate(self, generations, budget, price):
        # Hypotheses are truth tables; a query answers one previously untested cell.
        weights = ([1, 0] if self.stakeholders == {'A'} else
                   [0, 1] if self.stakeholders == {'B'} else [F(1,2),F(1,2)])
        @lru_cache(None)
        def plan(states, remaining):
            masses = [generations[s] for s in states]
            total = sum(masses)
            acts = []
            for k in range(4):
                p = sum(m for s,m in zip(states,masses) if s[k])/total
                rewards = [*weights,F(3,4)*(1-p),F(3,4)*p]
                acts.append(max(range(4),key=rewards.__getitem__))
            def reward(s,k,a):
                return weights[a] if a<2 else F(3,4)*int(a-2==s[k])
            stop = sum(m*sum(reward(s,k,a) for k,a in enumerate(acts)) for s,m in zip(states,masses))/(4*total)
            best = stop, tuple(acts)
            if remaining:
                for k in range(4):
                    branches = [tuple(s for s in states if s[k]==v) for v in (0,1)]
                    if all(branches):
                        trial = -price + sum(sum(generations[s] for s in b)/total*plan(b,remaining-1)[0] for b in branches)
                        if trial>best[0]:
                            best = trial,k
            return best
        return plan(tuple(generations),budget)
    def proposals(self):
        base = tuple(self.archive[k] for k in range(4))
        return {tuple(v ^ int(i==k) for i,v in enumerate(base)):F(1,4) for k in range(4)}

left = Scientist({0:0,2:1},{'A'})
right = Scientist({1:1,3:0},{'B'})
child = left.child(right)
states = child.proposals()
price = F(1,64)
def scores(org,prior):
    return [str(org.investigate(prior,b,price)[0]) for b in range(5)]
external = Scientist(child.archive,child.stakeholders)
flat = {s:F(1,16) for s in product(range(2),repeat=4)}
results = {k:scores(org,p) for k,org,p in [('joint',child,states),('external',external,states),
                                            ('private',left,states),('reset_uniform',child,flat)]}
assert results['joint']==results['external']
# Replay the selected experiment, disclose only the answer purchased, and tally both groups.
def replay(org, prior, truth, budget):
    remaining = dict(prior)
    cost = 0
    while True:
        _, choice = org.investigate(remaining,budget,price)
        if isinstance(choice,tuple):
            gross = [sum((int(a==g) if a<2 else F(3,4)*int(a-2==truth[k])) for k,a in enumerate(choice))/4 for g in (0,1)]
            return [str(F(v)-cost*price) for v in gross],cost
        remaining = {s:p for s,p in remaining.items() if s[choice]==truth[choice]}
        budget -= 1
        cost += 1
for name,org,prior in [('joint',child,states),('external',external,states),('reset',child,flat),('private',left,states)]:
    results[name+'_replay']=[replay(org,prior,s,3) for s in states]
for k in range(2):
    assert sum(F(r[0][k]) for r in results['joint_replay'])/4==F(results['joint'][3])
print(json.dumps(results,indent=2))
