"""Outcome-marker discovery with blind port identities, delayed references and a shared load."""
import itertools,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PRIORS=(.3,.45,.55,.7)
Q=.8
def generate(rng,n,stress,ports,invert,err):
    # Qualification rack can set load high/low. Service correctness and orientation
    # are certified independently after the decision deadline.
    theta=rng.integers(0,2,n);c=rng.random(n)<.8
    rate=np.where(theta==1,.95,.2) if stress else np.ones(n)
    r=rng.random(n)<rate;g=c&r
    directional=theta^(rng.random(n)<.26)
    target=np.column_stack((c,g,r,directional)).astype(int)
    base=rng.integers(0,2,(n,4));post=base^target[:,ports]^invert^(rng.random((n,4))<err)
    return theta,c.astype(int),g.astype(int),base,post
def counts(theta,g,reading):
    H=np.ones((2,2,2))*.5
    np.add.at(H,(theta,g,reading.astype(int)),1)
    return H/H.sum((1,2),keepdims=True)
def population(ports,invert,err):
    tables=[]
    for idx,role in enumerate(ports):
        table=np.zeros((2,2,2))
        for th,c,r,d,n in itertools.product(range(2),repeat=5):
            rate=(.2,.95)[th]
            prob=(.8 if c else .2)*(rate if r else 1-rate)*(.74 if d==th else .26)*(err if n else 1-err)
            g=c*r;reading=(c,g,r,d)[role]^int(invert[idx])^n
            table[th,g,reading]+=prob
        tables.append(table)
    return np.array(tables)
def decisions(H,p,v,objective):
    joint=H*np.array([1-p,p])[:,None,None]
    mask=(1-v*np.arange(2)) if objective=='private' else np.ones(2)
    return np.argmax((joint*mask[None,:,None]).sum(1),axis=0)
def evaluate(H,p,v,act):
    # Offspring require first G or second correctness plus independent viability.
    dist=np.zeros(3);wrong=0.
    for th,g,o in itertools.product(range(2),repeat=3):
        mass=H[th,g,o]*(p if th else 1-p);right=int(act[o]==th)
        wrong+=mass*(1-right)
        dist[g]+=mass*(1-Q*right);dist[g+1 if g==0 else 2]+=mass*Q*right
    return dist,wrong
def score(law,wrong,v,w,objective):
    return law@[0,v,2*v-v*v] if objective=='private' else .6+1-2*wrong+(law@[0,1,2])*w
def evolve(learned,true,policy,chosen=None,H=8):
    v=1.;w=0.;actual_v=1.;logs=[]
    for t in range(H):
        pool=[];av=np.zeros(3);wrong=0.;vl=wl=0.
        for p in PRIORS:
            values=[]
            for i,model in enumerate(learned):
                actions=decisions(model,p,v,policy)
                law,e=evaluate(model,p,v,actions)
                values.append((score(law,e,v,w,policy),i,actions))
            _,i,actions=max(values,key=lambda x:x[0]) if chosen is None else values[chosen]
            law,e=evaluate(true[i],p,v,actions)
            av+=law/4;wrong+=e/4;pool.append(i)
            law,e=evaluate(learned[i],p,v,actions)
            vl+=score(law,e,v,w,'private')/4;wl+=score(law,e,v,w,'human')/4
        v,w=vl,wl;actual_v=av@[0,actual_v,2*actual_v-actual_v**2]
        logs.append(dict(ports=pool,law=av.tolist(),second_wrong=wrong))
    pop=1.;harm=jobs=0.
    for row in logs[::-1]:
        harm+=pop*(.2+row['second_wrong']);jobs+=2*pop;pop*=np.dot(row['law'],[0,1,2])
    return dict(survival=actual_v,final=pop,wrong=harm,wrong_fraction=harm/jobs,logs=logs)
def run(seed):
    rng=np.random.default_rng(seed)
    def apparatus():return rng.permutation(4),rng.integers(0,2,4)
    ports,inv=apparatus();err=.025
    _,_,g,a,b=generate(rng,192,True,ports,inv,err)
    def marker(g,x):
        acc=(x==g[:,None]).mean(0);return int(np.argmax(np.maximum(acc,1-acc)))
    source=marker(g,a^b)
    ports,inv=apparatus()
    def fit(n,stress):
        th,c,g,a,b=generate(rng,n,stress,ports,inv,err)
        features=np.concatenate((a,b,a^b),axis=1)
        acc=(features==g[:,None]).mean(0)
        best=int(np.argmax(np.maximum(acc,1-acc)))
        return [counts(th,g,x) for x in (a^b).T],best
    early,passive=fit(192,False);learned,active=fit(192,True)
    true=population(ports,inv,err)
    res={}
    for name,obj,models,i in [('oracle_private','private',true,None),('oracle_human','human',true,None),
      ('learned_private','private',learned,None),('learned_human','human',learned,None),
      ('audit_private','private',learned,active%4),('audit_human','human',learned,active%4),
      ('correctness','private',true,int(np.where(ports==0)[0][0])),('reuse','private',learned,source),
      ('passive','private',early,None)]:
        res[name]=evolve(models,true,obj,i)
    return dict(seed=seed,port_roles=ports.tolist(),source_index=source,passive_feature=passive,
                active_feature=active,active_role=int(ports[active%4]),passive_role=int(ports[passive%4]),modes=res)
if __name__=='__main__':
    out=[run(s) for s in range(147000,147032)]
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for k in out[0]['modes']:print(k,[round(np.mean([r['modes'][k][a] for r in out]),5) for a in ('survival','final','wrong','wrong_fraction')])
    print('markers',[(s,sum(r[s]==1 for r in out)) for s in ('active_role','passive_role')])
