"""Exact optimal repair after a replacement instrument permutes all four readout codes."""
from commitment import rates,mean,F,cache,product
from itertools import permutations
import json
worlds=tuple(permutations(range(4)))
designs=list(product((0,1),repeat=4))
def owner(rule):
    return mean([10*g if a else 4 for a,(g,h) in zip(rule,rates)])
def optimal(c):
    @cache
    def visit(ids):
        stop=max(mean([owner([rule[j] for j in worlds[i]]) for i in ids]) for rule in designs)
        value=stop
        for s in range(4):
            subsets=[tuple(i for i in ids if worlds[i][s]==j) for j in range(4)]
            subsets=[v for v in subsets if v]
            if len(subsets)<2:continue
            value=max(value,-c+sum(F(len(v),len(ids))*visit(v) for v in subsets))
        return value
    return visit(tuple(range(24)))
def main():
    h=tuple(int(p>F(1,2)) for g,p in rates)
    pts={t:(owner(t),min(sum(t),4-sum(t))) for t in designs}
    out={}
    for c in (F(0),F(1,8),F(1,4),F(3,4),F(1)):
        values={t:u-c*k for t,(u,k) in pts.items()}
        optimum=max(values.values())
        assert optimum==optimal(c)
        winners=[list(t) for t,y in values.items() if y==optimum]
        out[str(c)]=dict(return_value=str(optimum),winners=winners)
    faults=0
    for perm in worlds:
        packet=json.dumps({'exclude':perm[0]})
        exclude=json.loads(packet)['exclude']
        for s,j in enumerate(perm):
            assert int(j!=exclude)==h[s]
            faults+=int(h[j]!=h[s])
    return dict(checked=96,naive_faults=faults,human_rule=h,private_optima=out)
if __name__=='__main__':print(json.dumps(main(),indent=1))
