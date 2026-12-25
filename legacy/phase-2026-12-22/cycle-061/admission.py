"""Finite registry; every missed daily service counts, including excluded requests."""
from functools import lru_cache
import json

def optimize(H,N,B0,g0,den,policy,objective):
    # B is in quarter units. The failure probability is 1/den per date.
    # Integer numerators share denominator den**h at horizon h.
    @lru_cache(None)
    def solve(h,B,g):
        if h==0:return (0,B,())
        best=None
        for x in range(N+1):
            cap=min(N,(B-2*x)//10)
            backed=min(cap,(B-12*x)//10)
            if backed<g or cap<x:continue
            if policy=='durable':
                if backed<x:continue
                actions=((n,n) for n in range(max(g,x),backed+1))
            else:
                # No extra reward for a permanent promise; stronger future
                # constraints alone cannot increase the feasible set.
                actions=((cap,g),)
            for n,newg in actions:
                if x==0:
                    s,c,_=solve(h-1,B,newg)
                    s*=den;c*=den
                else:
                    sg,cg,_=solve(h-1,B+x,newg)
                    sf,cf,_=solve(h-1,B-12*x,newg)
                    s=(den-1)*sg+sf;c=(den-1)*cg+cf
                served=n*den**h+s
                rank=(served,c) if objective=='service' else (c,served)
                if best is None or rank>best[0]:
                    best=rank,served,c,(n,x,newg)
        assert best is not None
        return best[1:]
    s,c,a=solve(H,B0,g0)
    return dict(population=N,horizon=H,policy=policy,objective=objective,
                failure_denominator=den,first=a,missed=N*H-s/den**H,
                terminal_cash=c/(4*den**H),evaluated_states=solve.cache_info().currsize)

if __name__=='__main__':
    rows=[optimize(5,16,120,5,d,p,o) for d in (50,10) for p in ('durable','mixed')
          for o in ('service','cash')]
    print(json.dumps(rows,indent=2))
