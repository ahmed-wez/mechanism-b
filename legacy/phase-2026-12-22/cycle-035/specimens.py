"""Acquire a physical commissioning schedule, then identify robust consent sets."""
from itertools import combinations, product, permutations
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
import json
import sympy as sp

root = Path(__file__).resolve().parent
worlds = list(product((0,1),repeat=3))

def fixture(row):
    a,b,c = row
    values = (0,a,b,c,int(a==b),int(a==c),int(b==c))
    return tuple(bit for v in values for bit in (v,1-v))

def signature(column, tests):
    return tuple(column[i] for i in tests)

def compile_method(rows):
    columns = list(zip(*rows))
    examined = 0
    for size in range(len(rows)+1):
        for tests in combinations(range(len(rows)),size):
            examined += 1
            lookup = {signature(col,tests):col for col in columns}
            if len(lookup)==len(columns):
                return dict(tests=tests, table=[[s,c] for s,c in lookup.items()],
                            candidate_schedules=examined)
    raise ValueError("indistinguishable catalog")

def certificates(cols,target,distance):
    found=[]
    for length in range(len(cols)+1):
        for ids in combinations(range(len(cols)),length):
            if any(set(p)<=set(ids) for p in found):continue
            if all(sum(cols[k][i]!=cols[k][j] for k in ids)>=distance
                   for i,j in combinations(range(len(worlds)),2) if target[i]!=target[j]):
                found.append(ids)
    return found

def decode(cols,ids,observed,target,radius):
    possible={target[i] for i in range(len(worlds))
              if sum(cols[k][i]!=v for k,v in zip(ids,observed))<=radius}
    return possible.pop() if len(possible)==1 else None

def adaptive_frontier(cols,target,available):
    # Explicit audit prior. Each case is either clean or has exactly one flipped
    # socket, including the irrelevant sixth socket. All cases equally weighted.
    cases=[(i,f) for i in range(8) for f in (None,*range(6))]
    @lru_cache(None)
    def solve(states,remaining):
        answers={target[cases[z][0]] for z in states}
        if len(answers)==1:
            return len(states),0
        best=(0,0)
        for k in remaining:
            groups=[[],[]]
            for z in states:
                i,f=cases[z]
                groups[cols[k][i]^(k==f)].append(z)
            if not all(groups):continue
            children=[solve(tuple(g),tuple(j for j in remaining if j!=k)) for g in groups]
            served=sum(a for a,b in children)
            work=len(states)+sum(b for a,b in children)
            if (served,-work)>(best[0],-best[1]):best=(served,work)
        return best
    return solve(tuple(range(len(cases))),tuple(available))

def investigate():
    method=compile_method([fixture(w) for w in worlds])
    method=json.loads(json.dumps(method))  # cross the handoff using only the artifact
    tests=method["tests"]; lookup={tuple(s):c for s,c in method["table"]}
    sockets=(5,6,4,13,7,2)
    reads=lambda i,k: fixture(worlds[i])[sockets[k]]
    columns=[lookup[tuple(reads(i,k) for i in tests)] for k in range(len(sockets))]
    target=[(b,c) for a,b,c in worlds]   # job requires two distinct latch settings
    sets=[certificates(columns,target,d) for d in (1,2,3)]
    triple=next(s for s in sets[1] if len(s)==3)
    full=min(sets[2],key=len)
    trace={}
    for idx,w in enumerate(worlds):
        for fault in [None,*range(len(sockets))]:
            receipt={k:reads(idx,k)^(fault==k) for k in triple}
            first=decode(columns,triple,receipt.values(),target,1)
            if first is None:
                for k in full:
                    if k not in receipt:receipt[k]=reads(idx,k)^(fault==k)
                ans=decode(columns,full,[receipt[k] for k in full],target,1)
            else:ans=first
            assert ans==target[idx]
            key=str(len(receipt));trace[key]=trace.get(key,0)+1
    hidden=next(i for i in range(8) if i not in tests)
    vulnerable=sets[0][0]
    bad=[reads(hidden,k)^(k==vulnerable[0]) for k in vulnerable]
    assert decode(columns,vulnerable,bad,target,0)!=target[hidden]
    # Exact virtual surplus for the cheapest healthy identifying pair.
    roles=("b","c","b","e","c")
    ranks=[next(j for j in range(1,5) if p[j]!=p[0])+1 for p in permutations(roles)]
    x,y=sp.symbols("x y")
    gain=0; probability=0
    for k in set(ranks):
        density=sp.factorial(5)*(y-x)**(k-2)*(1-y)**(5-k)/(sp.factorial(k-2)*sp.factorial(5-k))
        weight=sp.Rational(ranks.count(k),len(ranks))
        def integral(f):
            return sp.integrate(sp.integrate(f*density,(y,x,1-x)),(x,0,sp.Rational(1,2)))
        gain+=weight*integral(2*(1-x-y))
        probability+=weight*integral(1)
    all_available=adaptive_frontier(columns,target,range(6))
    pooled=[adaptive_frontier(columns,target,mask) for size in range(7)
            for mask in combinations(range(6),size)]
    count=56*len(pooled)
    return dict(method=method,healthy_sets=sets[0],detect_sets=sets[1],correct_sets=sets[2],
                all_available_optimum=all_available,
                half_consent_service=str(Fraction(sum(r[0] for r in pooled),count)),
                half_consent_reads=str(Fraction(sum(r[1] for r in pooled),count)),
                first_challenge=triple,backup_set=full,read_histogram=trace,
                untested_state=hidden,ordinary_wrong_route=list(decode(columns,vulnerable,bad,target,0)),
                true_route=list(target[hidden]),gross_optimum=str(gain),
                completed_probability=str(probability))
if __name__=="__main__":
    out=investigate()
    (root/"specimens.json").write_text(json.dumps(out,indent=2)+"\n")
    print({k:v for k,v in out.items() if k!="method"})
    print(out["method"]["tests"],out["method"]["candidate_schedules"])
