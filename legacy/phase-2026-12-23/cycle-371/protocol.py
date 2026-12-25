"""Optimize exact communication for a set-valued scientific service instruction."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-368'))
from experiment import maps,receipts,actions,evaluate

worlds=[f for f in maps if f[0]==0]
rules=[r for r in receipts if len(set(r))==2]
assert len(worlds)==3 and len(rules)==7
def bits(mask):
    return [i for i in range(mask.bit_length()) if mask>>i&1]
def splits(mask):
    # Exactly once per unordered bipartition.
    s=(mask-1)&mask
    while s:
        if s<mask^s:
            yield s,mask^s
        s=(s-1)&mask

def solve(loss_budget, placement, speakers):
    valid={}
    for i,f in enumerate(worlds):
        for j,r in enumerate(rules):
            scores=[v if ok else -10 for a in actions for v,ok in [evaluate(f,r,a)]]
            valid[i,j]={a for a,v in enumerate(scores) if v>=max(scores)-loss_budget}
    def common(cells):
        return set.intersection(*(valid[cell] for cell in cells))
    def outputs(I,J):
        rows,cols=bits(I),bits(J)
        groups=([[(i,j) for j in cols] for i in rows] if placement=='lab' else
                [[(i,j) for i in rows] for j in cols] if placement=='trustee' else
                [[(i,j) for i in rows for j in cols]])
        opts=[common(g) for g in groups]
        return [min(o) for o in opts] if all(opts) else []
    @lru_cache(None)
    def tree(I,J):
        stop=outputs(I,J)
        if stop:return 0,0,('act',stop)
        choices=[]
        for who,mask in [('lab',I),('trustee',J)]:
            if who not in speakers:continue
            for a,b in splits(mask):
                children=[tree(h,J) if who=='lab' else tree(I,h) for h in (a,b)]
                depth=1+max(c[0] for c in children)
                if depth>=99:continue
                total=I.bit_count()*J.bit_count()+sum(c[1] for c in children)
                choices.append((depth,total,(who,a,children[0][2],children[1][2])))
        return min(choices) if choices else (99,99999,('none',))
    depth,total,program=tree(7,127)
    if depth==99:return None
    lengths=[]
    for i,j in product(range(3),range(7)):
        node=program; I,J=7,127;n=0
        while node[0]!='act':
            who,mask,left,right=node
            match=bool(mask & (1<<(i if who=='lab' else j)))
            if who=='lab':I=mask if match else I^mask
            else:J=mask if match else J^mask
            node=left if match else right;n+=1
        index=bits(I).index(i) if placement=='lab' else bits(J).index(j) if placement=='trustee' else 0
        a=actions[node[1][index]]
        v,ok=evaluate(worlds[i],rules[j],a)
        assert ok and v>=max(evaluate(worlds[i],rules[j],act)[0] for act in actions if evaluate(worlds[i],rules[j],act)[1])-loss_budget
        lengths.append(n)
    assert max(lengths)==depth and sum(lengths)==total
    return dict(worst=depth,total=total,program=program)

if __name__=='__main__':
    results={}
    for loss,p,s in product(range(3),('lab','trustee','public'),('lab','trustee','lab trustee')):
        results[f'{loss}/{p}/{s}']=solve(loss,p,s.split())
    print(json.dumps(results,indent=1))
