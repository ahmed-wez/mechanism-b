"""Exact tests for common optima and for harmful ties, plus out-of-model evaluation."""
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
import json,numpy as np
from inquiry import TABLES,law
from divergence import Scientist,commission,weights as archive_weights

def assess(pair,fit,budgets):
    ix=np.flatnonzero(fit)
    bits=TABLES[ix]; test=law[ix]
    u=np.column_stack((np.zeros(len(ix),int),bits[:,::2]))
    v=u-np.column_stack((np.zeros(len(ix),int),bits[:,pair]))
    fit=fit[ix]
    @lru_cache(None)
    def leaves(group):
        ids=list(group)
        return [tuple(map(int,row)) for row in zip(fit[ids]@u[ids],fit[ids]@v[ids],test[ids]@u[ids],test[ids]@v[ids])]
    @lru_cache(None)
    def solve(group,depth,mode):
        opts=leaves(group).copy()
        if depth:
            for i in range(8):
                a=tuple(j for j in group if not bits[j,i]);b=tuple(j for j in group if bits[j,i])
                if a and b:
                    l=solve(a,depth-1,mode);r=solve(b,depth-1,mode)
                    opts.append(tuple(x+y for x,y in zip(l,r)))
        def key(z):
            if mode=='protect':return z[1],z[0]
            if mode=='adverse':return z[0],-z[1]
            return z[:2]
        return max(opts,key=key)
    out=[]
    for d in budgets:
        plans={m:solve(tuple(range(len(ix))),d,m) for m in ('protect','adverse','friendly')}
        fv=plans['protect'][1]
        out.append({'reads':d,'common':plans['friendly'][1]==fv,'all_private_optima_protect':plans['adverse'][1]==fv,
                    'physical':{m:[x/int(law.sum()) for x in z[2:]] for m,z in plans.items()}})
    return out

if __name__=='__main__':
    s=Scientist();parents=[archive_weights(s)];commission(s,0,17001);parents.append(archive_weights(s))
    s,_=s.build();commission(s,1,17002);s,_=s.build();parents.append(archive_weights(s))
    rows=[]
    for pair in permutations((1,3,5,7)):
        row={'pair':pair,'oracle':assess(pair,law,range(9))}
        for key,p in zip(('reset','parent','successor'),parents):row[key]=assess(pair,p,(2,3))
        rows.append(row)
    print(json.dumps(rows,indent=1))
