"""Exact finite commissioning experiment. Run with stock Python."""
from functools import lru_cache
from itertools import permutations, combinations
from collections import Counter, defaultdict
from fractions import Fraction as Q
import json

S = range(4)
worlds = []
for tail in permutations((1, 2, 3)):
    cycle = (0,) + tail
    f = tuple(cycle[(cycle.index(x)+1) % 4] for x in S)
    for positives in combinations(S, 2):
        worlds.append((f, tuple(1 if x in positives else -1 for x in S)))

def run(w, x, ticks):
    f, r = worlds[w]
    score = 0
    for _ in range(ticks):
        score += r[x]
        x = f[x]
    return x, score

classes = defaultdict(list)
for w in range(len(worlds)):
    classes[tuple(run(w,x,2) for x in S)].append(w)

def solve(channels, target):
    def label(w):
        return worlds[w] if target == 'joint' else worlds[w][1]
    @lru_cache(None)
    def plan(ws):
        if len({label(w) for w in ws}) == 1:
            return Q(0), None
        best = None
        for x in S:
            for ch in channels:
                groups = defaultdict(list)
                for w in ws:
                    groups[run(w,x,3)[ch]].append(w)
                if len(groups) == 1:
                    continue
                children = [plan(tuple(g))[0] for g in groups.values()]
                if None in children:
                    continue
                cost = 1 + sum(c*len(g) for c,g in zip(children,groups.values()))/len(ws)
                if best is None or cost < best[0]:
                    best = cost, (x,ch)
        return best or (None,None)
    spent = Counter()
    unresolved = 0
    for members in classes.values():
        for w in members:
            ws = tuple(members)
            depth = 0
            while True:
                cost, action = plan(ws)
                if cost is None:
                    unresolved += 1
                    break
                if action is None:
                    assert label(ws[0]) == label(w)
                    spent[depth] += 1
                    break
                x,ch = action
                observed = run(w,x,3)[ch]
                ws = tuple(v for v in ws if run(v,x,3)[ch] == observed)
                depth += 1
    return dict(depths=sorted(spent.items()), unresolved_worlds=unresolved)

for w,(f,r) in enumerate(worlds):
    for x in S:
        end,score = run(w,x,3)
        assert f[end] == x and score == -r[end]
        assert score - run(w,f[x],2)[1] == r[x]
result = {target:{str(ch):solve(ch,target) for ch in [(),(0,),(1,),(0,1)]}
          for target in ['objective','joint']}
print(json.dumps(dict(classes=dict(Counter(map(len,classes.values()))),results=result),indent=2))
