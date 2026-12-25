"""Sharp read-saving per unit of harm on the viable-offspring frontier."""
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
import itertools,json
import numpy as np
import sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'cycle-379'))
from renewal import TABLES,exact_physical_weights

def solve(risk,reference):
    law=exact_physical_weights();ws=tuple(int(w) for w in np.flatnonzero(law));n=int(law.sum())
    @lru_cache(None)
    def terminal(group):
        opts=[]
        for a,b in itertools.combinations_with_replacement(range(5),2):
            h=0
            for w in group:
                u=TABLES[w,::2]; damage=TABLES[w,list(risk)]
                optimum=2*max(u*(1-damage))
                bad=any(i and damage[i-1] for i in (a,b))
                output=sum(int(u[i-1]) for i in (a,b) if i)*(not bad)
                if output!=optimum:break
                h+=int(law[w])*bad
            else:opts.append((0,h,('act',a,b)))
        return opts
    @lru_cache(None)
    def splits(g):
        return [(i,l,r) for i in range(8) for l in [tuple(w for w in g if not w&(1<<i))]
                for r in [tuple(w for w in g if w&(1<<i))] if l and r]
    def search(price,safe=False):
        @lru_cache(None)
        def opt(g):
            opts=[x for x in terminal(g) if not safe or not x[1]]
            for i,l,r in splits(g):
                a=opt(l);b=opt(r)
                opts.append((sum(int(law[w]) for w in g)+a[0]+b[0],a[1]+b[1],('read',i,a[2],b[2])))
            return min(opts,key=lambda x:(x[0]*price.denominator+x[1]*price.numerator,x[1],x[2]))
        return opt(ws)
    safe=search(F(0),True);private=search(F(0))
    assert F(safe[0],n)==F(reference['informed_safe'])
    # Only shared damage is required here. Compare to the archived two-nonrefuge requirement.
    L=F(0);winner=private
    while True:
        choice=search(L)
        if choice[0]+L*choice[1]>=safe[0]:break
        winner=choice;L=F(safe[0]-choice[0],choice[1])
    for program in (private,safe,winner):
        reads=harms=0
        for w in ws:
            z=program[2]
            while z[0]=='read':
                reads+=int(law[w]);z=z[2+((w>>z[1])&1)]
            harms+=int(law[w])*any(a and TABLES[w,risk[a-1]] for a in z[1:])
        assert (reads,harms)==program[:2]
    return dict(pair=risk,safe_reads=str(F(safe[0],n)),private_reads=str(F(private[0],n)),L=str(L),
            private_harm=str(F(private[1],n)),private_program=private[2],witness=winner[2])
if __name__=='__main__':
    rows=json.loads((base.parent/'cycle-379/financing.json').read_text())
    print(json.dumps([solve(tuple(r['pair']),r['reads']) for r in rows],indent=1))
