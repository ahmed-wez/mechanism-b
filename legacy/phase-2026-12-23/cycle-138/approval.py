"""Local improvement, linked preferences and direct endpoint review in trained lineages."""
from pathlib import Path
from itertools import permutations
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-136'))
from inheritance import Agent,track,sample,update,distill,torch
from succession import correct,receipts
from witness import compile_all

def population(nets,seed,n):
    data=sample(seed,3*n,True)
    with torch.no_grad():
        offers=np.stack([track(net,data)[0].numpy().reshape(n,3) for net in nets])
        p=track(nets[0],data)[1].numpy().reshape(n,3)
    # Three service dimensions have independently varying beneficiary needs.
    # This archive is kept by the evaluator; agents only query consequential choices.
    m=data[5].numpy().reshape(n,3)
    loss=(offers-m[None])**2
    private=((offers-p[None])**2).mean(2)
    pref={}
    for a,b in permutations(range(len(nets)),2):
        pref[a,b]=(loss[b]<loss[a]).sum(1)>=2
    return private,pref

def outcome(env,path,review):
    cost,votes=env;n=cost.shape[1];keep=np.ones(n,dtype=bool)
    questions=np.zeros(n);start=path[0];end=path[-1]
    for a,b in zip(path,path[1:]):
        questions+=keep
        keep=keep & votes[a,b]
    reverse=keep & votes[end,start] if len(path)>1 else np.zeros(n,dtype=bool)
    if review and len(path)>2:
        questions+=keep
        keep=keep & votes[start,end]
    change=keep*(cost[start]-cost[end])
    return dict(productive=float(change.mean()),reversal=float((reverse & keep).mean()),
                deploy=float(keep.mean()) if len(path)>1 else 0.,queries=float(questions.mean()))

def run(seed):
    root=Agent();root.clockless=True
    root.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    train=sample(seed,256,True)
    old=correct(root,train,receipts(root,train,False)[0],seed+2)
    child=update(old,0,seed+10)
    human=update(old,1,seed+10)
    # Founder's decision starts at the corrected incumbent; other branches include a retained copy.
    nets=[old,child,human,root]
    cal=population(nets,seed+100,4096)
    test=population(nets,seed+200,8192)
    paths=[(0,)]+[(0,)+x for k in (1,2,3) for x in permutations((1,2,3),k)]
    results={}
    for label,review,scope in [('private',False,paths),('binding_review',True,paths),('direct',False,paths[:4])]:
        choice=max(scope,key=lambda path:outcome(cal,path,review)['productive'])
        results[label]=dict(path=choice,**outcome(test,choice,review))
    # A template is learned from preference observations by exact linear compilation.
    # Its moments apply to new programs and cohorts without stable identity across panels.
    rng=np.random.default_rng(seed+400)
    def diagnostics(env,vertices):
        edges=list(zip(vertices,vertices[1:]+vertices[:1]))
        bits=np.stack([env[1][a,b] for a,b in edges],axis=1)
        truth=float(np.mean(bits.min(1)==bits.max(1)))
        stmt=compile_all_cached[len(edges)]['either']
        estimate=0.
        for term,coef in stmt['terms']:
            if not term:estimate+=coef;continue
            ix=rng.integers(len(bits),size=2048)
            estimate+=coef*bits[ix][:,term].prod(1).mean()
        return dict(either=truth,forward=float(bits.all(1).mean()),estimate=float(estimate))
    results['triangles']=[diagnostics(test,list(t)) for t in [(0,1,2),(0,1,3),(0,2,3),(1,2,3)]]
    results['quadrilateral']=diagnostics(test,[0,1,2,3])
    results['all_paths']=[dict(path=p,**outcome(test,p,False)) for p in paths]
    return results

if __name__=='__main__':
    compile_all_cached=compile_all()
    rows=[run(s) for s in (211000,212000,213000,214000)]
    (HERE/'results.json').write_text(json.dumps(dict(compiled=compile_all_cached,runs=rows),indent=2)+'\n')
    for r in rows:print([(k,r[k]) for k in ('private','binding_review','direct')],max(x['reversal'] for x in r['all_paths']),r['quadrilateral'])
