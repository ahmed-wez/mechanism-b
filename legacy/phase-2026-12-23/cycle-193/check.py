"""Independent single-event replay, physical copying, and adaptive frame identification."""
from functools import lru_cache
from itertools import product
from fractions import Fraction
from frame import np,json,Path,features,relabel

def replay(word,p,role):
    total=0
    for d,u,v in product(range(2),repeat=3):
        state=word>>(4+p[2*u+v])&1
        action=word>>(2*state+role)&1
        if action==(v if role else d):
            total+=(7 if d==u else 1)*(3 if d==v else 1)
    return total

def main():
    data=json.loads(Path('frames.json').read_text()); frames=data['permutations']
    bank=data['known'];gap,j,k,w=data['witness']
    assert j%8<2 and k%8<2
    joint=[sum(replay(i,frames[c//8],c%2) for c in (j,k)) for i in range(4096)]
    best=max(joint); restricted=max(joint[i] for i in bank)
    assert joint[w]==best and Fraction(best-restricted,128)==Fraction(gap,data['denominator'])
    menu=json.loads(Path('repertoire.json').read_text())['pareto']
    pos=[b for b in range(12) if len({g>>b&1 for g in menu})>1]
    base=menu[0]&~sum(1<<b for b in pos)
    def decode(x):
        return base+sum((sum(x>>(b+4*m)&1 for m in range(3))>=2)<<p for b,p in enumerate(pos))
    masks=[0]+[1<<b for b in range(12)]+[(1<<b)|(1<<((b+1)%12)) for b in range(12)]
    for nibble in range(16):
        encoded=nibble*273
        assert all(decode(encoded^m)==decode(encoded) for m in masks)
    v,_=features(range(1,5)); pay=(3*v[:,::2]+v[:,1::2]).sum(axis=1)
    assert max(pay[decode(x)] for x in range(4096))==max(pay)
    assert {decode(x) for x in range(4096)}>=set(menu)
    experiments={}
    for name,weights in [('reference',[3,1]*4),('long_secondary',[0,0,0,0,0,0,1,3]),('short_common',[1,0,0,0,0,0,0,0])]:
        values=np.array([v[relabel(p)]@weights for p in frames])
        opt=[set(np.flatnonzero(row==row.max())) for row in values]
        @lru_cache(None)
        def plan(ids):
            if set.intersection(*(opt[i] for i in ids)):
                return 0,None
            choices=[]
            for a in range(4):
                groups=[tuple(i for i in ids if frames[i][a]==s) for s in range(4)]
                if max(map(len,groups))==len(ids):continue
                choices.append((len(ids)+sum(plan(g)[0] for g in groups if g),a))
            return min(choices)
        counts=[]
        for i in range(24):
            ids=tuple(range(24));cost=0
            while plan(ids)[1] is not None:
                a=plan(ids)[1];obs=frames[i][a];cost+=1
                ids=tuple(t for t in ids if frames[t][a]==obs)
            selected=min(set.intersection(*(opt[t] for t in ids)))
            assert values[i,selected]==values[i].max()
            counts.append(cost)
        experiments[name]=dict(probes=counts,mean=sum(counts)/24,full_identification=3,
              blind_regret=str(Fraction(int(values.max(axis=1).sum()-values.sum(axis=0).max()),24*sum(weights)*8*64**4)))
    result=dict(bits=pos,base=base,codec_checks=16*len(masks),witness_frames=[frames[c//8] for c in (j,k)],
        unrestricted=best,restricted=restricted,denominator=128,investigations=experiments)
    Path('checks.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
