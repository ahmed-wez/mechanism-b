"""Direct branch replay using disjoint mask intersections per role and integer counts."""
from role import data,HERE,queries
from fractions import Fraction
import numpy as np,json
u=data();ids=np.random.default_rng(452).permutation(len(u));u=u[ids[2500:]]
policies=json.loads((HERE/'constructors.json').read_text());totals={}
for mode in ('public','private'):
    total=np.zeros(2,dtype=np.int64)
    for r in policies:
        menu=r['menu'];probes=[q for q in queries if not set(q)&set(menu)]
        d,i,branches=r[mode];v=np.zeros(2,dtype=np.int64);mass=0
        for k,(e,j,a,b) in enumerate(branches):
            for l,action in enumerate([a,b]):
                keep=[np.ones(len(u),bool),np.ones(len(u),bool)]
                for actor,idx,negative in ((d,i,k),(e,j,l)):
                    x,y=probes[idx]
                    keep[actor]&=((u[:,y]>u[:,x])!=bool(negative))
                n=[int(x.sum()) for x in keep];mass+=n[0]*n[1]
                for actor in (0,1):
                    v[actor]+=n[1-actor]*u[keep[actor],menu[action]].sum()
        assert mass==len(u)**2
        assert np.allclose(v/len(u)**2,r['held'+('H' if mode=='public' else 'P')])
        total+=v
    totals[mode]=total
a,b=map(int,totals['private']-totals['public'])
tilt=Fraction(-(a+b),a-b)
print('held crossover for two frozen policies, extra identity linkage',tilt,float(tilt))
print('conditional founder role-0 probability at tie',float((1+tilt)/2))
