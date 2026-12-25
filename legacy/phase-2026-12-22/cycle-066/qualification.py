"""Qualify a physical authorization gate using voluntary dry runs across a handoff."""
from itertools import product,combinations
import json
patterns=list(product((0,1),repeat=3))
gates=[g for g in product((0,1),repeat=8)
       if all(not(g[i]>g[j]) for i,x in enumerate(patterns) for j,y in enumerate(patterns)
              if all(a<=b for a,b in zip(x,y)))]
def check(g):
    return all(out==p[-1] for p,out in zip(patterns,g))
def acquire():
    minimal=[]
    for n in range(9):
        for probes in combinations(range(8),n):
            result={}
            for g in gates:
                observed=tuple(g[i] for i in probes)
                result.setdefault(observed,set()).add(check(g))
            if all(len(v)==1 for v in result.values()):minimal.append(probes)
        if minimal:break
    assert len(minimal)==1
    return minimal[0]
def main():
    probes=acquire()
    def qualify(g):return [g[i] for i in probes]==[1,0]
    assert all(qualify(g)==check(g) for g in gates)
    def site(wiring):
        return tuple(int(wiring(a,b,u)) for a,b,u in patterns)
    # Three parties are original issuer, later registered owner, and actual occupant.
    # New parallel/series implementations are checked without exposing internals.
    fixtures=[site(lambda a,b,u:u),site(lambda a,b,u:b),site(lambda a,b,u:u or (a and b)),
              site(lambda a,b,u:u and (a or b))]
    recorded=[[g[i] for i in probes] for g in fixtures]
    return dict(gates=len(gates),test_inputs=[patterns[i] for i in probes],
                observed=recorded,qualified=[qualify(g) for g in fixtures])
if __name__=='__main__':print(json.dumps(main(),indent=2))
