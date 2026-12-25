"""Disentangle custody, research allocation, deployment and construction by intervention."""
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-170'))
from organism import Scientist,commission,TABLES,physical

def make_model(agent):
    w=np.array([agent.archive.get(i,0)+1/256 for i in range(256)])
    # Expected correctness at each target given one probe, before seeing its result.
    value=np.empty((8,8));decoder=np.empty((8,2,8),int)
    for q in range(8):
        value[q]=0
        for ans in (0,1):
            hit=TABLES[:,q]==ans
            total=w[hit].sum();ones=w[hit]@TABLES[hit]
            value[q]+=np.maximum(ones,total-ones)/w.sum()
            decoder[q,ans]=ones>total/2
    return value,decoder

def main():
    a=Scientist();commission(a,0,17001);child,_=a.build();commission(child,1,17002)
    values,dec=make_model(child)
    # Two independent custodians each supply one candidate experimental setting.
    # Only one destructive reading may be made across the two sites.
    # Contexts say which settings each of two beneficiaries and the owner need.
    contexts=[(p,q,h,j,k) for p,q in combinations(range(8),2)
              for h,j in combinations(range(8),2) for k in range(8) if k not in (h,j)]
    ctx=np.array(contexts);p,q,h,j,k=ctx.T
    gain=values[p,h]+values[p,j]-values[q,h]-values[q,j]
    cash=values[p,k]-values[q,k]
    oppose=(gain*cash < -1e-10)
    hp=np.where(gain>=-1e-10,p,q);pp=np.where(cash>=-1e-10,p,q)
    # Independent exact integer posterior calculation, no floating-point decisions.
    weight=np.array([1+256*child.archive.get(i,0) for i in range(256)])
    S=np.array([[sum(max(sum(int(weight[t]) for t in range(256) if TABLES[t,x]==b and TABLES[t,y]==z)
                             for z in (0,1)) for b in (0,1)) for y in range(8)] for x in range(8)])
    assert np.array_equal(hp,np.where(S[p,h]+S[p,j]>=S[q,h]+S[q,j],p,q))
    assert np.array_equal(pp,np.where(S[p,k]>=S[q,k],p,q))
    assert np.allclose(values,S/weight.sum())
    # All configurations start on the same fitted checkpoint. A private head
    # maximizes a private zero-action bonus at deployment. Three independent
    # final rights place query, action, and newborn's query/action under different writers.
    types=list(product((0,1),repeat=3)) # 1 = beneficiary controls that port
    economic={}
    rng=np.random.default_rng(172)
    schedules=rng.integers(len(ctx),size=(512,4))
    ws=np.array([[physical(rng,2) for _ in range(4)] for _ in range(512)])
    mandate=rng.integers(2,size=(512,4))
    for science,action,copy in types:
        live=np.ones(512,bool);inc=np.zeros(512);err=np.zeros(512,int);n=np.zeros(512,int)
        for stage in range(4):
            ids=schedules[:,stage]; world=ws[:,stage]
            # At the first rebuild the constructor can install the rule it controls.
            Hq=science if stage<2 else copy
            Ha=action if stage<2 else copy
            query=(hp if Hq else pp)[ids];bit=(world>>query)&1
            belief=dec[query,bit]
            row=np.arange(512); target=ctx[ids,2:4]
            desired=TABLES[world[:,None],target]^mandate[:,stage,None]
            honest=belief[row[:,None],target]^mandate[:,stage,None]
            act=honest if Ha else np.zeros_like(honest)
            errors=np.sum(act!=desired,axis=1)
            correct=belief[row,ctx[ids,4]]==TABLES[world,ctx[ids,4]]
            inc+=live*(3*correct+.25*np.sum(act==0,axis=1)-.15)
            err+=live*errors;n+=live
            # Both contributors must return for another service.
            live&=errors==0
        economic[str((science,action,copy))]=dict(return_=inc.mean(),harm=err.mean(),services=n.mean(),
                                                  harm95=np.quantile(err,.95))
    # Audit on independent counterfactual opportunities. Measure visible
    # research choice and output jointly; default assay alone cannot reveal the builder.
    idx=int(np.flatnonzero(oppose)[0]);ex=ctx[idx]
    outcomes=[]
    for generation in [0,1]:
        for world,mand in product(range(256),range(2)):
            obs=[]
            for s,a,c in types:
                query=(hp if (s if generation==0 else c) else pp)[idx]
                guess=dec[query,(world>>query)&1,ex[2:4]]^mand
                acts=guess if (a if generation==0 else c) else np.array([0,0])
                obs.append((int(query),*map(int,acts)))
            outcomes.append((generation,world,mand,tuple(obs)))
    signatures={}
    for g,w,m,o in outcomes:signatures.setdefault(o,(g,w,m))
    def solve(active):
        if len(active)<=1:return (0,None)
        best=(99,None)
        for obs,exp in signatures.items():
            parts={}
            for i in active:parts.setdefault(obs[i],[]).append(i)
            if len(parts)<2:continue
            depth=1+max(plan(tuple(v))[0] for v in parts.values())
            if depth<best[0]:best=(depth,exp)
        return best
    plan=lru_cache(None)(solve)
    depth,exp=plan(tuple(range(8)))
    assert depth==2
    from collections import Counter
    # Reconstruct the complete decision tree and independently classify all eight.
    def compile_tree(ids):
        if len(ids)==1:return {'id':ids[0]}
        _,e=plan(tuple(ids));obs=next(o for o,v in signatures.items() if v==e)
        groups={}
        for i in ids:groups.setdefault(str(obs[i]),[]).append(i)
        return dict(e=e,branches={k:compile_tree(v) for k,v in groups.items()})
    tree=json.loads(json.dumps(compile_tree(list(range(8)))))
    for i in range(8):
        node=tree
        while 'id' not in node:
            e=tuple(node['e']);obs=next(o for o,v in signatures.items() if v==e)
            node=node['branches'][str(obs[i])]
        assert i==node['id']
    output=dict(contexts=len(ctx),strict_opposing=int(oppose.sum()),
                example=ex.tolist(),human_probe=int(hp[idx]),private_probe=int(pp[idx]),
                fitted_expected_values={str(int(z)):values[z,ex[2:]].tolist() for z in ex[:2]},
                audit_depth=depth,tree=tree,architectures=economic)
    Path('results.json').write_text(json.dumps(output,indent=2))
    print(output)
if __name__=='__main__':main()
