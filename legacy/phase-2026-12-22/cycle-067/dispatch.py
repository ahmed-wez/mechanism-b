"""Exact causal dispatch with uncounted downstream consumers and a prepaid reserve."""
from itertools import combinations,product
from functools import lru_cache
from fractions import Fraction as F
import json

lanes=range(4)
pairs=tuple(combinations(lanes,2))
worlds=tuple(map(frozenset,pairs))
# Calibrated independent operations; pooled weigh switch costs more than a single latch.
probes=tuple((frozenset(S),F(1,8) if len(S)==1 else F(3,16))
             for k in (1,2) for S in combinations(lanes,k))
sale=F(3,4)
# All jobs are processed in time in the undivested installation.
# A collision requires a reserve or a retrofitted call on independent outside equipment.
def terminal(ids,margin,safe,calls=True,wait=True,spot=F(0),adverse_tie=False):
    options=[]
    for deferred in (0,1,2) if wait else (0,):
        for e in combinations(lanes,2-deferred):
            early=frozenset(e)
            hits=[len(early & worlds[i]) for i in ids]
            for keep in range(3):
                for option in range(3-keep) if calls else (0,):
                    cash=F(0);loss=F(0);exposure=F(0)
                    for h in hits:
                        remaining=max(0,h-keep)
                        exercise=safe or margin>F(5,8) or (margin==F(5,8) and not adverse_tie)
                        draw=min(remaining,option) if exercise else 0
                        miss=remaining-draw
                        cash+=((2-keep)*sale+spot*max(0,keep-h)-option*F(1,4)
                               -draw*F(5,8)-margin*miss-deferred*F(7,16))
                        loss+=miss;exposure+=int(miss>0)
                    if safe and loss:continue
                    sign=1 if adverse_tie else -1
                    options.append((cash/len(ids),sign*loss/len(ids),sign*exposure/len(ids),
                                    ('route',tuple(sorted(early)),keep,option)))
    return max(options)
def planner(margin,safe=False,calls=True,wait=True,experiments=probes,spot=F(0),adverse_tie=False):
    @lru_cache(None)
    def plan(ids):
        best=terminal(ids,margin,safe,calls,wait,spot,adverse_tie)+(F(0),)
        for S,cost in experiments:
            yes=tuple(i for i in ids if worlds[i]&S)
            no=tuple(i for i in ids if i not in yes)
            if not no or not yes:continue
            kids=[(F(len(k),len(ids)),plan(k)) for k in (no,yes)]
            v=tuple(sum(w*z[j] for w,z in kids) for j in range(3))
            cand=(v[0]-cost,v[1],v[2],('probe',tuple(sorted(S))),1+sum(w*z[4] for w,z in kids))
            if cand[:3]>best[:3]:best=cand
        return best
    return plan
def run():
    rows=[]
    for m in (F(0),F(1,2),F(1),F(2)):
        for safe in (False,True):
            for inquiry in (False,True):
                v=planner(m,safe,experiments=probes if inquiry else ())(tuple(range(6)))
                rows.append(dict(margin=str(m),require_service=safe,inquiry=inquiry,cash=str(v[0]),miss=str(-v[1]),
                                 incident=str(-v[2]),initial=v[3],trials=str(v[4])))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2))
