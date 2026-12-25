"""All loss sets compatible with exact first-stage identification."""
from functools import lru_cache
from pathlib import Path
from itertools import product
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-187'))
from investigation import masks,step

@lru_cache(None)
def solve(pos,lost,b):
    best={}
    if pos.bit_count()==1:
        best[lost]=(0,('report',pos.bit_length()-1))
    for mode,cost in [('contact',1),('optical',2)]:
        if cost>b:continue
        for arc in masks(8):
            buckets={}
            for t in range(8):
                if not(pos>>t&1):continue
                o,damaged=step(t,(t+2)%8,lost>>t&1,(mode,arc),True)
                p,l=buckets.get(o,(0,0))
                buckets[o]=(p|(1<<t),l|(damaged<<t))
            items=[(o,solve(p,l,b-cost)) for o,(p,l) in buckets.items()]
            for choices in product(*(list(s.items()) for _,s in items)):
                mask=0;work=cost*pos.bit_count()
                for m,(v,_) in choices:mask|=m;work+=v
                if mask not in best or work<best[mask][0]:
                    best[mask]=(work,(mode,arc,{o:tree for (o,_),(_,(_,tree)) in zip(items,choices)}))
    return best

def run(tree,t):
    node=tree;lost=False;cost=0
    while node[0]!='report':
        mode,arc,sub=node
        alarm=mode=='contact' and not lost and arc&(1<<((t+2)%8))!=0
        o=bool(arc&(1<<t))+2*alarm
        cost+=1 if mode=='contact' else 2
        lost|=alarm
        node=sub[o]
    return node[1],lost,cost

if __name__=='__main__':
    result=solve(255,0,4)
    for m,(work,tree) in result.items():
        paths=[run(tree,t) for t in range(8)]
        assert [v[0] for v in paths]==list(range(8))
        assert sum(l<<i for i,(_,l,_) in enumerate(paths))==m
        assert max(x[2] for x in paths)<=4 and work==sum(x[2] for x in paths)
    Path('trees.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print('loss sets',len(result),'singletons',[(t,result[1<<t][0]) for t in range(8)],'safe',result[0][0])
