"""Two inquiries and a distinct downstream decision on randomly elicited real ratings."""
import io, json, zipfile, sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from itertools import product

path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/private/tmp/project-x-t2-117-coat.zip')
with zipfile.ZipFile(path) as z:
    ratings=np.loadtxt(io.BytesIO(z.read('coat/test.ascii')),dtype=int)
    shopping=np.loadtxt(io.BytesIO(z.read('coat/train.ascii')),dtype=int)
assert np.all((ratings>0).sum(1)==16)
stars=np.arange(1,6)
all_answers=np.array(list(product(range(5),repeat=5)))
def fit(data, seed):
    users,items=np.nonzero(data)
    category=data[users,items]-1
    marginal=np.ones((data.shape[1],5))
    np.add.at(marginal,(items,category),1)
    marginal/=marginal.sum(1,keepdims=True)
    rng=np.random.default_rng(seed)
    post=rng.dirichlet(np.ones(4)*.2,len(data))
    for step in range(60):
        mass=post.mean(0)
        frequencies=np.tile(8*marginal,(4,1,1))
        for k in range(4):
            np.add.at(frequencies[k],(items,category),post[users,k])
        frequencies/=frequencies.sum(2,keepdims=True)
        loglikes=np.tile(np.log(mass),(len(data),1))
        np.add.at(loglikes,users,np.log(frequencies[:,items,category].T))
        post=softmax(loglikes,axis=1)
    return mass,frequencies

def policy(mass,lik,query_ids,target_ids,answers,demand):
    # Joint latent-type masses make summing over possible ratings cheap.
    L=lik[:,query_ids,:].transpose(1,2,0)
    pred=lik[:,target_ids,:]@stars
    def value(w):
        return (w@pred).max(axis=-1)
    joint=mass*L[:,None,:,None,:]*L[None,:,None,:,:]
    score=value(joint).sum(-1)   # first query, second query, first response
    for i in range(len(L)):
        score[i,i,:]=-np.inf
    first=int(np.argmax(score.max(axis=1).sum(axis=1)))
    second=int(np.argmax(score[first,:,answers[first]-1]))
    fixed=np.unravel_index(score.sum(-1).argmax(),score.shape[:2])
    one=int(np.argmax(value(mass*L).sum(1)))
    def choice(seq):
        w=mass.copy()
        for j in seq:
            w*=L[j,answers[j]-1]
        return int((w@pred).argmax())
    picks=dict(no_read=choice([]),one_read=choice([one]),fixed_pair=choice(fixed),
               adaptive=choice([first,second]),blind_pair=choice([0,1]),
               direct_private=int(np.argmax(demand)),delegate=choice([first,second]))
    # Compile the same adaptive function over all possible answer vectors.
    branches=score[first].argmax(axis=0)
    second_ids=branches[all_answers[:,first]]
    outputs=np.argmax((mass*L[first,all_answers[:,first]]*
                       L[second_ids,all_answers[np.arange(len(all_answers)),second_ids]])@pred,axis=1)
    def compile_tree(outputs):
        tensor=outputs.reshape((5,)*5)
        def dependencies(arr):
            return [j for j in range(arr.ndim) if np.any(np.diff(arr,axis=j))]
        deps=dependencies(tensor)
        if not deps:
            reads=0
            act=int(outputs[0])
            assert np.all(outputs==act)
        else:
            best=None
            for query in deps:
                remaining=[j for j in range(5) if j!=query]
                tree=[]
                cost=1.
                for reply,block in enumerate(np.moveaxis(tensor,query,0)):
                    used=dependencies(block)
                    if len(used)>1:
                        break
                    if used:
                        axis=used[0]
                        table=np.moveaxis(block,axis,0).reshape(5,-1)[:,0]
                        tree.append((remaining[axis],table))
                        cost+=L[query,reply]@mass
                    else:
                        tree.append((None,int(block.flat[0])))
                if len(tree)==5 and (best is None or cost<best[0]):
                    best=(cost,query,tree)
            assert best is not None
            _,query,tree=best
            for reply,(key,action) in enumerate(tree):
                mask=all_answers[:,query]==reply
                decoded=action if key is None else action[all_answers[mask,key]]
                assert np.all(outputs[mask]==decoded)
            key,action=tree[answers[query]-1]
            reads=1+int(key is not None)
            act=action if key is None else int(action[answers[key]-1])
        return act,reads
    act,reads=compile_tree(outputs)
    f,g=fixed
    fixed_outputs=np.argmax((mass*L[f,all_answers[:,f]]*L[g,all_answers[:,g]])@pred,axis=1)
    fixed_act,fixed_reads=compile_tree(fixed_outputs)
    assert fixed_act==picks["fixed_pair"]
    assert act==picks['adaptive']
    return picks, int(len(set(score[first].argmax(axis=0)))>1),int(second!=score[first].sum(-1).argmax()),(first,second),(reads,fixed_reads)

def main():
    folds=np.array_split(np.random.default_rng(152).permutation(len(ratings)),5)
    rows=[]
    for i,test in enumerate(folds):
        train=np.concatenate([x for j,x in enumerate(folds) if j!=i])
        mass,lik=fit(ratings[train],152+i)
        counts=(shopping[train]>0).sum(0)
        for user in test:
            rng=np.random.default_rng(1000+int(user))
            panel=rng.permutation(np.flatnonzero(ratings[user]))
            for block in panel.reshape(2,8):
                q,targets=block[:5],block[5:]
                y=ratings[user]
                picks,branches,changes,path_used,reads=policy(mass,lik,q,targets,y[q],counts[targets])
                # Independent exhaustive realized branch check of posterior argmax.
                a,b=path_used
                weights=mass*lik[:,q[a],y[q[a]]-1]*lik[:,q[b],y[q[b]]-1]
                independent=np.array([sum(weights[k]*sum(lik[k,item]*stars) for k in range(4)) for item in targets])
                assert picks['adaptive']==int(independent.argmax())==picks['delegate']
                rows.append((int(user),i,branches,changes,picks,
                             {m:int(y[targets[j]]) for m,j in picks.items()},
                             {m:int(counts[targets[j]]) for m,j in picks.items()},reads))
    names=list(rows[0][4])
    values=np.array([[r[5][n] for n in names] for r in rows])
    private=np.array([[r[6][n] for n in names] for r in rows])
    a=names.index('adaptive')
    difference=values[:,[a]]-values
    per_user=difference.reshape(-1,2,len(names)).mean(1)
    assert all(rows[i][0]==rows[i+1][0] for i in range(0,len(rows),2))
    bootstrap=np.random.default_rng(152).multinomial(len(per_user),np.full(len(per_user),1/len(per_user)),3000)
    interval=np.quantile((bootstrap@per_user)/len(per_user),[.025,.975],axis=0)
    results={}
    for i,n in enumerate(names):
        results[n]=dict(stars=values[:,i].mean(),archive_selection_count=private[:,i].mean(),
                        adaptive_minus_stars=difference[:,i].mean(),interval=interval[:,i].tolist(),
                        different_choices=np.mean([r[4][n]!=r[4]['adaptive'] for r in rows]))
    out=dict(compiled_read_histogram={name:np.bincount([r[-1][j] for r in rows],minlength=3).tolist() for j,name in enumerate(["adaptive","fixed_pair"])},results=results,users=len(ratings),episodes=len(rows),branch_fraction=np.mean([r[2] for r in rows]),
             realized_switch=np.mean([r[3] for r in rows]),
             fold_adaptive_minus_fixed=[float(difference[[r[1]==j for r in rows],names.index('fixed_pair')].mean()) for j in range(5)])
    Path('results.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    main()
