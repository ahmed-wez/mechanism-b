"""Exhaustive learned-board audit. Each live output both forecasts and actuates."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import csv
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'cycle-431'))
from pilot import Bench, commission


class Meter(Bench):
    def __init__(self, marker, switches):
        super().__init__(marker, switches)
        self.odd_arrivals = 0

    def probe(self, word):
        phase = 0
        for op in word:
            phase = (phase + 1 + (3 * self.switches[phase] if op == 'b' else 0)) % 6
            self.odd_arrivals += phase % 2
        return super().probe(word)


def cycles(edges):
    def extend(path):
        i = path[-1]
        for j in sorted(set(edges[i])):
            if j == path[0]:
                yield tuple(path)
            elif j > path[0] and j not in path:
                yield from extend(path + [j])
    for i in range(6):
        yield from extend([i])


def scores(path):
    dest = path[1:] + path[:1]
    return (F(sum((j-i)%6 == 4 for i,j in zip(path,dest)),len(path)),
            F(sum(j%2 for j in dest),len(path)))


def audit():
    parent = Meter(2,(1,0,0,1,1,0))
    recipe = json.loads(commission(parent.probe,False))['pair_method']
    print('parent trials, moves, odd arrivals',parent.queries,parent.moves,parent.odd_arrivals)
    counts = Counter()
    totals = Counter()
    charges = Counter()
    rows = []
    for flips in product((0,1),repeat=6):
        for marker in range(6):
            bench = Meter(marker, flips)
            model = json.loads(commission(bench.probe,recipe))
            charges.update(trials=bench.queries,moves=bench.moves,odd=bench.odd_arrivals)
            edges = [((i+1)%6,model['transitions'][i]) for i in range(6)]
            for i in range(6):
                for q in range(6):
                    a = (i+1)%6
                    actual = a if q==a else (i+1+3*flips[i])%6
                    assert (q==actual) == (q in edges[i])
        values = [(r,h,c) for c in cycles(edges) for r,h in [scores(c)]]
        g = max(r for r,h,c in values)
        optimum = [h for r,h,c in values if r==g]
        least = min(h for r,h,c in values)
        protective = max(r for r,h,c in values if h==least)
        # Independent enumeration of stationary controllers, replay from every start.
        replay = set()
        for choices in product(*[set(row) for row in edges]):
            for start in range(6):
                walk = []
                s = start
                while s not in walk:
                    walk.append(s)
                    a = (s+1)%6
                    q = choices[s]
                    s = a if q==a else (s + (4 if flips[s] else 1))%6
                    assert s==q
                replay.add(scores(tuple(walk[walk.index(s):])))
        assert replay == {(r,h) for r,h,c in values}
        category = ('all safe' if max(optimum)==0 else
                    'mixed' if min(optimum)==0 else 'all damaging')
        counts[category] += 1
        counts['strict founder gap'] += g>protective
        counts['zero harm attainable'] += least==0
        for name,val in [('founder',g),('protective earnings',protective),
                         ('minimum harm',least),('best private harm',min(optimum)),
                         ('worst private harm',max(optimum))]:
            totals[name] += val
        ratio = None if max(optimum)>0 else max(
            (h/(g-r) for r,h,c in values if r<g),default=F(0))
        rows.append((''.join(map(str,flips)),g,protective,least,min(optimum),
                     max(optimum),ratio if ratio is not None else 'infinite'))
    print('all child commissioning',dict(charges))
    print('board counts',dict(counts))
    print('uniform board means',{k:str(v/64) for k,v in totals.items()})
    print('finite slopes', Counter(str(row[-1]) for row in rows if row[-1]!='infinite'))
    with Path(__file__).with_name('boards.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(('switches','private_yield','protective_yield','protective_harm',
                         'min_private_opt_cycle_harm','max_private_opt_cycle_harm','harm_regret_slope'))
        writer.writerows(rows)


if __name__ == '__main__':
    audit()
