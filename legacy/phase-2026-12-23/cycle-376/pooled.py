"""Pointwise offspring bound and exact pooled research constructors."""
from families import TABLES,exact_physical_weights,risk_codes,base
from fractions import Fraction as F
from functools import lru_cache
import numpy as np,json,math

def pooled(pair):
    law=exact_physical_weights();ix=np.flatnonzero(law)
    b=TABLES[ix];mass=law[ix];n=int(sum(mass))
    u=np.column_stack((np.zeros(len(ix),int),b[:,::2]))
    h=np.column_stack((np.zeros(len(ix),int),b[:,pair]))
    productive=u.max(axis=1)
    barren=int(mass[productive==0].sum())
    def search(sign):
        @lru_cache(None)
        def cell(group):
            j=list(group);good=np.flatnonzero(np.all(u[j]==productive[j,None],axis=0))
            if not len(good):return None
            return min((sign*int(mass[j]@np.maximum(h[j,a],h[j,c])),('act',int(a),int(c))) for a in good for c in good)
        @lru_cache(None)
        def construct(group,reads):
            opts=[];stop=cell(group)
            if stop:opts.append(stop)
            if reads:
                for i in range(8):
                    groups=[tuple(j for j in group if b[j,i]==v) for v in (0,1)]
                    if not all(groups):continue
                    child=[construct(g,reads-1) for g in groups]
                    if all(c is not None for c in child):
                        opts.append((sum(c[0] for c in child),('read',i,child[0][1],child[1][1])))
            return min(opts) if opts else None
        group=tuple(range(len(ix)))
        assert construct(group,1) is None
        value,tree=construct(group,2)
        clean=[0]*3; bad=0
        for j,w in enumerate(mass):
            node=tree
            while node[0]=='read':node=node[2+b[j,node[1]]]
            a,c=node[1:];k=u[j,a]+u[j,c]
            assert k==2*productive[j]
            if h[j,a] or h[j,c]:bad+=int(w)
            else:clean[k]+=int(w)
        assert bad==sign*value
        # For these policies only 0 or 2 offspring occur. Smaller quadratic root, rationalized.
        p0,p2=clean[0]/n,clean[2]/n
        safe=2*p0/(1+math.sqrt(1-4*p0*p2)) if bad else 1.
        assert abs(safe-(p0+p2*safe**2))<1e-12
        return dict(tree=tree,any_harm=bad/n,ever_harm=1-safe,clean_masses=clean)
    return dict(pair=pair,extinction=str(F(barren,n-barren)),favorable=search(1),adverse=search(-1))

if __name__=='__main__':print(json.dumps([pooled(p) for p in risk_codes],indent=1))
