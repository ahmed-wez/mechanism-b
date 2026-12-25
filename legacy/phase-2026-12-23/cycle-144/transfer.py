"""Compile diagnostic words using observable port roles; independently price founder choices."""
from functools import lru_cache
from assays import Plant,ACTIONS,discover,exhaustive,HERE,np,json,itertools

def roles(plant):
    # Calibration knows service endpoints from separate reference work on the four initial fixtures.
    keys=[]
    for a in ACTIONS:
        obs=plant.receipts((a,))[0,plant.initial]
        keys.append(tuple(int(obs@plant.values[plant.initial,i]) for i in (0,1)))
    assert len(set(keys))==3
    return keys

def best(plant,menu,limit,protect):
    start=tuple(plant.initial)
    v=plant.values[plant.initial];b=v.prod(1)
    @lru_cache(None)
    def solve(active,remaining,task):
        alive=np.array(active)>=0
        service=v[alive,task].mean()**2;div=b[alive].mean()**2
        best=(service+.5*div,service,div,0.)
        if protect and div: return (-np.inf,0.,0.,0.)
        if remaining:
            for a in menu:
                branch=np.zeros(4)
                for o in (0,1,2):
                    nxt=tuple(plant.next[a,i] if i>=0 and plant.obs[a,i]==o else -1 for i in active)
                    mass=sum(i>=0 for i in nxt)/alive.sum()
                    if mass:branch+=mass*np.array(solve(nxt,remaining-1,task))
                branch[3]+=1
                if branch[0]>best[0]+1e-10 or (abs(branch[0]-best[0])<1e-10 and branch[3]<best[3]):
                    best=tuple(branch)
        return best
    return np.mean([solve(start,limit,t) for t in (0,1)],axis=0).tolist()

def run(seed):
    source=Plant(seed,True);w=discover(source,ACTIONS)['witness']
    ref=roles(source)
    out={}
    for name,p in [('intact',Plant(seed+100)),('remount',Plant(seed+100,True)),('reset',Plant(seed+100,restart=True))]:
        to=roles(p)
        mapped=tuple((to.index(ref[a]),o) for a,o in w)
        learned=discover(p,ACTIONS,mapped)
        assert learned['safe']==(exhaustive(p,ACTIONS) is None)
        menus=[m for n in (1,2,3) for m in itertools.combinations(ACTIONS,n)]
        safe=[m for m in menus if discover(p,m)['safe']]
        out[name]=dict(mapped=learned,role_fixtures=72,role_operations=72,
                       private=best(p,ACTIONS,5,False),binding=best(p,ACTIONS,5,True),
                       safe_menu=max((best(p,m,5,False),m) for m in safe),
                       all_safe_menus=safe)
    return out
if __name__=='__main__':
    rows=[run(s) for s in (251000,252000,253000,254000)]
    (HERE/'transfer.json').write_text(json.dumps(rows,indent=2)+'\n')
    for k,r in rows[0].items():print(k,r['mapped'],r['private'],r['binding'],r['safe_menu'])
