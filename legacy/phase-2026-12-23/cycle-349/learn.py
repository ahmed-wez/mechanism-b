"""Train conditional scientific procedures and test lineage-sensitive reward accounting."""
import sys,json
from pathlib import Path
from itertools import combinations,product
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-346'))
from revision import load
JOBS=list(combinations(range(3,6),2))
def utilities(y,job):
    r=y[:,list(job)]
    return [r,abs(r-3)]
def fit(y,job,role,query):
    reward=utilities(y,job)[role]
    prior=int(reward.mean(0).argmax())
    actions=[]
    for z in range(1,6):
        subset=reward[y[:,query]==z]
        actions.append(int(subset.mean(0).argmax()) if len(subset) else prior)
    return dict(job=job,query=query,actions=actions,fallback=prior)
def evaluate(prog,y,blind=False):
    q=prog['query'];indices=np.arange(len(y))
    act=prog['fallback'] if blind else np.array(prog['actions'])[y[:,q]-1]
    return np.array([r[indices,act].mean() for r in utilities(y,prog['job'])])
def run(path):
    groups,items,digest=load(path)
    train,val,test=groups
    out=[]
    for jobpair in combinations(JOBS,2):
        programs=[[ [fit(train,job,role,q) for q in range(3)] for role in range(2)] for job in jobpair]
        # One shared training archive; both types can compile all fitted models.
        programs=json.loads(json.dumps(programs))
        rows=[]
        for roles in product(range(2),repeat=2):
            for qs in product(range(3),repeat=2):
                progs=[programs[i][roles[i]][qs[i]] for i in range(2)]
                rows.append(dict(roles=roles,qs=qs,valid=sum(evaluate(p,val) for p in progs).tolist(),
                    test=sum(evaluate(p,test) for p in progs).tolist()))
        example={}
        for role,key in [(0,'H'),(1,'P')]:
            same=[r for r in rows if r['roles']==(role,role)]
            universal=max((r for r in same if len(set(r['qs']))==1),key=lambda r:r['valid'][role])
            specialist=max(same,key=lambda r:r['valid'][role])
            blind=sum(evaluate(programs[i][role][0],val,True)[role] for i in range(2))
            phi=universal['valid'][role]-blind
            gain=specialist['valid'][role]-universal['valid'][role]
            example[key]=dict(shared=universal,special=specialist,learned_gain_potential=phi,
                specialization_gain=gain,edge_special_minus_shared=gain-phi,centered_margin=gain,
                reversed_offset_margin=gain+phi)
        direct=max(rows,key=lambda r:r['valid'][1])
        out.append(dict(jobs=jobpair,roles=example,direct=direct))
    return dict(digest=digest,items=items,n=list(map(len,groups)),jobs=out)
if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
