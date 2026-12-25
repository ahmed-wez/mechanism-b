"""Run with paths to T2-215's original public archive and compact trials file."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cycle-215'))
from records import records

V = (-10, -5, 5, 10)
prior = Counter((a+b, y) for a,b,y in product(V, repeat=3))
def sample(rows):
    return Counter((w[i]+w[i+1], w[j]) for _,_,w in rows
                   for i in (1,5,9,13) for j in (i+2,i+3))

def choose(counts, rule):
    policy = {}
    for d in sorted({d for d,y in counts}):
        n = sum(counts[d,y] for y in V)
        direct = sum(counts[d,y]*(d+y) for y in V)
        default = (direct > 0) if rule == 'delegate' else (rule == 'accept')
        gain = 0
        for y in V:
            want = d+y > 0
            switch = want != default and (rule == 'delegate' or want == (y>0))
            if switch:
                gain += counts[d,y]*abs(d+y)
        buy = rule != 'inspect' and gain > n
        policy[d] = (default,buy)
    return policy

def evaluate(counts, rule, policy, k):
    totals = Counter()
    for (d,y), n in counts.items():
        default,buy = policy[d]
        want = d+y>0
        speak = (rule != 'delegate' and buy and want != default
                 and want == (y>0) and d+y != 0)
        probe = rule == 'inspect'
        if rule == 'delegate':
            accept = want if buy else default
        else:
            accept = (y>0) if (speak or probe) else default
        row = dict(buy=buy, disclose=speak, founder=accept*y-k*probe,
                   beneficiary=accept*(d+y)-buy, losses=accept and d+y<0,
                   gross=accept*(d+y), probe=probe)
        for key,value in row.items():
            totals[key] += n*value
        if not speak:
            totals['silence'] += n
            totals['silent_y'] += n*y
            totals['silent_positive'] += n*max(0,y)
    N = sum(counts.values())
    s = totals['silence']
    br = [0,F(totals['silent_y'],s),F(totals['silent_positive'],s)-k]
    return ({key:str(F(value,N)) for key,value in totals.items()
            if not key.startswith('silent')}, list(map(str,br)))

if __name__ == '__main__':
    rows = records(*sys.argv[1:])
    bit = lambda x: int(sha256(str(x).encode()).hexdigest(),16)%2
    splits = [[r for r in rows if bit(r[0])==bit(r[2])==i] for i in (0,1)]
    train,test = map(sample,splits)
    output = {'trials':list(map(len,splits)), 'rules':{}}
    for rule in ('reject','accept','inspect','delegate'):
        policy = choose(prior,rule)
        learned = choose(train,rule)
        output['rules'][rule] = dict(policy=policy, learned=learned,
            exact=evaluate(prior,rule,policy,0),
            test=evaluate(test,rule,learned,0))
    (HERE/'results.json').write_text(json.dumps(output,indent=2)+'\n')
