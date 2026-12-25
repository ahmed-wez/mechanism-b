"""Replay the joint instruments and certify the closed-form population-size recurrence."""
from collections import Counter
from itertools import product
from portfolio import trees,axes,part,footprint,Path,json
def run(mask,t):
    node=trees[str(mask)][1];lost=False;spent=0
    while node[0]!='report':
        mode,arc,children=node;alarm=(mode=='contact' and not lost and bool(arc&(1<<((t+2)%8))))
        obs=int(bool(arc&(1<<t)))+2*int(alarm);node=children[str(obs)]
        spent+=1 if mode=='contact' else 2;lost|=alarm
    assert node[1]==t and spent<=4
    return lost,spent
def main():
    dp={7:(0,0)};trace=[]
    for m in range(1,6):
        nxt={}
        for old,(w,l) in dp.items():
            for mask in range(256):
                key=old&footprint(mask);v=w+trees[str(mask)][0],l+mask.bit_count()
                nxt[key]=min(nxt.get(key,(10000,10000)),v)
        dp=nxt;trace.append(dp)
    for a,b in zip(trace[2:],trace[3:]):
        assert a.keys()==b.keys() and all(b[k]==(w+15,l+4) for k,(w,l) in a.items())
    # The Bellman operator commutes with adding the same vector at every state.
    out=json.loads(Path('portfolios.json').read_text())
    masks=out['2']['plan'];lookup={};both=work=destroyed=0
    for t,u in product(range(8),repeat=2):
        local=[run(m,v) for m,v in zip(masks,(t,u))]
        both+=all(l for l,w in local);work+=sum(w for l,w in local);destroyed+=sum(l for l,w in local)
        for z in range(8):
            symbols=tuple(next(i for i,p in enumerate(part[v]) if z in p) if lost else z for v,(lost,_) in zip((t,u),local))
            key=(t,u,*symbols)
            assert key not in lookup or lookup[key]==z
            lookup[key]=z
    assert len(lookup)==512
    # Full two-location pilot with individualized samples. Failure is local
    # site uniformly chosen; if damaged, exactly one of three questions is blind.
    from fractions import Fraction as F
    local_error=F(destroyed,64*2*6)
    print('both',both,'sum damaged',destroyed,'work',work,'local error',local_error)
    Path('checks.json').write_text(json.dumps(dict(dp=trace,both=both,damaged=destroyed,work=work,
        shared_decode=len(lookup),local_error=str(local_error)),indent=1)+'\n')
if __name__=='__main__':main()
