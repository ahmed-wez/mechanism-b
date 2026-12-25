"""Acquire a physical readout and compile a causal dispatch method without beneficiary labels."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json
lanes=range(4)
def public_bench(load):
    # Three inexpensive contacts occupy different wiring groups on this fixture.
    return tuple(int(bool(set(load)&s)) for s in ({0,1},{1},{2}))
def calibrate():
    single=[public_bench([i]) for i in lanes]
    return [[i for i in lanes if single[i][j]] for j in range(3)]
def compile_tree(mapping,k,manual):
    states=list(combinations(lanes,k))
    probes=[(f'contact{j}',s,F(1,32)) for j,s in enumerate(mapping)]
    if manual:probes += [(f'inspect{j}',[j],F(1,4)) for j in lanes]
    @lru_cache(None)
    def dp(ids):
        # Cheapest noninferior plan. Sell k units of flexible reserve, retaining up to k.
        # One early job needs one free lane. Generalize to 4-k early jobs.
        best=None
        for e in combinations(lanes,4-k):
            keep=max(len(set(e)&set(states[i])) for i in ids)
            cand=(F(3,4)*keep,dict(early=e,keep=keep))
            if best is None or cand[0]<best[0]:best=cand
        for name,s,cost in probes:
            yes=tuple(i for i in ids if set(s)&set(states[i]));no=tuple(i for i in ids if i not in yes)
            if not yes or not no:continue
            x,y=dp(no),dp(yes)
            val=cost+(len(no)*x[0]+len(yes)*y[0])/len(ids)
            if val<best[0]:best=(val,dict(probe=name,no=x[1],yes=y[1]))
        return best
    return dp(tuple(range(len(states))))
def main():
    mapping=calibrate()
    artifact=dict(mapping=mapping,validity='stable Boolean OR of loaded lanes; exact number of late jobs announced before placement')
    Path(__file__).with_name('acquired.json').write_text(json.dumps(artifact,indent=2)+'\n')
    stored=json.loads(Path(__file__).with_name('acquired.json').read_text())
    rows=[]
    for k in (1,2,3):
        for manual in (False,True):
            cost,tree=compile_tree(stored['mapping'],k,manual)
            cost_sum=F(0);incidents=0
            for st in combinations(lanes,k):
                node=tree;contacts=public_bench(st)
                while 'probe' in node:
                    p=node['probe'];j=int(p[-1])
                    if p.startswith('contact'):val=contacts[j];cost_sum+=F(1,32)
                    else:val=int(j in st);cost_sum+=F(1,4)
                    node=node['yes' if val else 'no']
                miss=max(0,len(set(node['early'])&set(st))-node['keep'])
                incidents+=int(miss>0)
                cost_sum+=F(3,4)*node['keep']
            assert incidents==0 and cost_sum==len(list(combinations(lanes,k)))*cost
            rows.append(dict(late=k,manual=manual,cost=str(cost),incidents=incidents,tree=tree))
    return rows
if __name__=='__main__':print(json.dumps(main(),indent=2))
