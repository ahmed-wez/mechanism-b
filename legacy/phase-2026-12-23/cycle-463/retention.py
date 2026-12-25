"""Exact timing and reward of an inherited deterministic research controller."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
OLD, = ROOT.parent.parent.glob('phase-*/cycle-187/continuation.json')
family = json.loads(OLD.read_text())['4-8-none']
discount = F(9, 10)

def execute(tree, target, reading):
    lost = False
    work = 0
    while tree[0] != 'answer':
        mode, mask, branches = tree
        inside = (mask >> target) & 1
        vulnerable = (mask >> ((target+2)%8)) & 1
        alarm = bool(mode == 'contact' and vulnerable and not lost)
        lost |= alarm
        work += 1 if mode == 'contact' else 2
        tree = branches[str(inside+2*alarm)]
    guess, fallback = tree[1:]
    assert not fallback and work <= 4
    seen = 0 if lost else reading
    return (guess, seen), lost, (guess, seen) == (target, reading), work

def transitions(m):
    rows = []
    for state in range(m):
        risky = state == m-1
        tree = family[str(risky)]['tree']
        counts = [0]*(m+1)
        failures = 0
        for t,z in product(range(8),repeat=2):
            answer, lost, correct, work = execute(tree,t,z)
            if not risky:
                assert correct and not lost
            dest = m if lost else state+1 if not risky and answer==(0,0) else 0
            counts[dest] += 1
            failures += int(not correct)
        assert failures == (7 if risky else 0)
        rows.append([F(k,64) for k in counts])
    return rows

def solve(matrix, rhs):
    a=[r[:]+[v] for r,v in zip(matrix,rhs)]
    for i in range(len(a)):
        pivot=a[i][i]
        a[i]=[x/pivot for x in a[i]]
        for j in range(len(a)):
            if j!=i:
                factor=a[j][i]
                a[j]=[x-factor*y for x,y in zip(a[j],a[i])]
    return [r[-1] for r in a]

def attempt(probs):
    prefix=F(1)
    restart=F(0)
    length=F(0)
    for i,p in enumerate(probs):
        length+=prefix
        restart+=discount**(i+1)*prefix*(1-p)
        prefix*=p
    transform=discount**(len(probs)-1)*prefix/(1-restart)
    return length/prefix,(1-discount)*F(7,8)*transform

def summarize(m):
    rows=transitions(m)
    def matrix(d):
        return [[int(i==j)-d*rows[i][j] for j in range(m)] for i in range(m)]
    wait=solve(matrix(1),[F(1)]*m)[0]
    loss=solve(matrix(discount),[(1-discount)*F(7,8)*r[-1] for r in rows])[0]
    assert (wait,loss)==attempt([F(1,64)]*(m-1)+[F(1,8)])
    arrivals = [row[-1] for row in rows]
    for row in rows:
        row[0] += row[-1]  # After a loss start searching again on the next job.
    recurrent = solve(matrix(discount),[(1-discount)*F(7,8)*v for v in arrivals])[0]
    transform = loss/((1-discount)*F(7,8))
    assert recurrent == loss/(1-discount*transform)
    return dict(live_states=m,expected_jobs=int(wait),exact_gap=str(loss),gap=float(loss),
                repeated_gap=float(recurrent),long_run_loss=float(F(7,8)/wait))

if __name__=='__main__':
    rows=[summarize(m) for m in [1,2,3,4,8]]
    pairs=[(attempt([F(i,64),F(j,8)])[1],i,j)
           for i in range(1,65) for j in range(1,9)]
    assert min(pairs)[1:]==(1,1)
    print(json.dumps(rows,indent=2))
    (ROOT/'results.json').write_text(json.dumps(rows,indent=2))
