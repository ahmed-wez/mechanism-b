"""Minimum achievable extinction with a hard zero-harm requirement and two pooled reads."""
import json
from functools import lru_cache
from fractions import Fraction as F
import numpy as np
from families import TABLES,exact_physical_weights,risk_codes
def solve(pair):
    law=exact_physical_weights();ix=np.flatnonzero(law);b=TABLES[ix];m=law[ix]
    u=np.column_stack((np.zeros(len(ix),int),b[:,::2]))
    h=np.column_stack((np.zeros(len(ix),int),b[:,pair]))
    possible=(u*(1-h)).max(axis=1)
    alive=int(m@possible);dead=int(sum(m))-alive
    q=F(1); group=tuple(range(len(ix)))
    @lru_cache(None)
    def terminals(g):
        rows=list(g);valid=np.flatnonzero(np.all(h[rows]==0,axis=0))
        opts=[]
        for a in valid:
            for c in valid:
                count=u[rows,a]+u[rows,c]
                opts.append((int(m[rows]@(count==0)),int(m[rows]@(count==2)),('act',int(a),int(c))))
        return opts
    while True:
        def rank(z):return z[0]*q.denominator-z[1]*q.numerator,z[2]
        @lru_cache(None)
        def opt(g,d):
            opts=terminals(g).copy()
            if d:
                for i in range(8):
                    parts=[tuple(j for j in g if b[j,i]==v) for v in (0,1)]
                    if all(parts):
                        l,r=[opt(part,d-1) for part in parts]
                        opts.append((l[0]+r[0],l[1]+r[1],('read',i,l[2],r[2])))
            return min(opts,key=rank)
        z=opt(group,2)
        if rank(z)[0]>=0:break
        q=F(z[0],z[1])
    return dict(pair=pair,safe_extinction=str(q),perfect_information_lower=str(min(F(1),F(dead,alive))),tree=z[2])
if __name__=='__main__':print(json.dumps([solve(p) for p in risk_codes],indent=1))
