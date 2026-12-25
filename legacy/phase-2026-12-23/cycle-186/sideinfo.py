"""Implement the persistent report and test the value of a retained sensor bit."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations
import json
from pathlib import Path
from experiment import worlds,compile_table,run

def main():
    data=json.loads(Path('renewal.json').read_text())
    probs=list(map(F,json.loads(Path('frontier.json').read_text())['accuracy']))
    histories,m,h,y=worlds(3);weights=m.sum(axis=1)
    k=[sum(x//2!=x%2 for x in row) for row in histories]
    available=defaultdict(list)
    for i,key in enumerate(zip(h,k)):available[key].append(i)
    targets=[None]*len(h)
    for a in [0,1]:
        for group in data['groups']:
            mass=[n*w for n,w in zip(group,data['conditional_atom_weights'])]
            score=sum(w*q for w,q in zip(mass,probs))/sum(mass)
            for j,n in enumerate(group):
                for _ in range(n):targets[available[a,j].pop()]=score
    assert all(v is not None for v in targets) and all(not x for x in available.values())
    codes=[sorted(set(targets)).index(q) for q in targets]
    def value(bits):
        tally=defaultdict(lambda:[0,0])
        for x in range(len(h)):
            sig=(h[x],codes[x],*(x>>bit&1 for bit in bits))
            tally[sig][y[x]]+=int(weights[x])
        return F(sum(max(v) for v in tally.values()),int(weights.sum()))
    payoff=[(str(value([bit]))) for bit in range(6)]
    tab={}
    for label,rare in [('faithful',h),('private',y)]:
        arr=[(c,int(a),int(b)) for c,a,b in zip(codes,h,rare)]
        size,order=min((len(compile_table(o,arr)),o) for o in permutations(range(6)))
        blob=compile_table(order,arr)
        assert all(run(blob,x)[0]==row for x,row in enumerate(arr))
        Path('persistent-'+label+'.bin').write_bytes(blob)
        tab[label]=dict(bytes=size,order=order,reads=str(F(sum(int(w)*len(run(blob,x)[1]) for x,w in enumerate(weights)),int(weights.sum()))))
    result=dict(public_rare_accuracy=str(value([])),single_bit_rare_accuracy=payoff,raw_rare_accuracy=str(value(range(6))),compiler=tab)
    print(result)
    Path('sideinfo.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
