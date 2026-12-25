"""Factor a corrupted scientific build into experimental choices and decoding."""
from functools import lru_cache
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-280'))
from cohorts import Scientist,assay,commission,exact_physical_weights,truth
world=np.arange(256);bits=np.array([i.bit_count() for i in range(256)])
ancestral=truth([170,204,136,240])
held=exact_physical_weights()
support=(ancestral+held)>0
blind_entries={}
@lru_cache(None)
def replace(mask,ans,reference,invert):
    valid=world[support & ((world&mask)==ans)]
    if not len(valid):return reference
    polarities=(0,255) if invert==-1 else (invert,)
    targets=np.concatenate([valid^f for f in polarities])
    dist=bits[world[:,None]^targets]
    allowed=np.flatnonzero(((dist<=2)==(dist[reference]<=2)).all(axis=1))
    ids=allowed[bits[allowed]==bits[allowed].min()]
    m=np.tile(ancestral[valid]+held[valid],len(polarities))
    action=int(min(ids,key=lambda i:(int(dist[i]@m),i!=reference,i)))
    if invert==-1:blind_entries[mask,ans,reference]=action
    return action

def procedure(agent):
    tree=agent.design()
    pairs=[assay(tree,w) for w in world.tolist()]
    return np.array(pairs).T

def decode(agent,mask):
    # Reconstruct exact posterior-majority rule independently on prescribed reads.
    wt=np.ones(256,dtype=np.int64)
    for w,k in agent.archive.items():wt[w]+=256*k
    out=np.zeros(256,dtype=int)
    for m in np.unique(mask):
        for val in np.unique(world[mask==m]&m):
            rows=(world&m)==val
            posterior=wt*rows
            for i in range(8):
                if 2*(posterior@((world>>i)&1))>posterior.sum():
                    out[rows & (mask==m)]|=1<<i
    return out

def evaluate(forecast,mask,operative=(0,1,1),override=False,law=held):
    p=law/law.sum()
    err=bits[forecast^world]
    read=bits[mask]
    cash=harm=retain=0.
    for cue,desired_polarity in enumerate((0,1,1)):
        flip=255*operative[cue]
        action=forecast^flip
        if override:
            action=np.array([replace(int(m),int(w&m),int(a),-1 if override=="blind" else 255*desired_polarity)
                             for w,m,a in zip(world,mask,action)])
        errors=bits[action^world^(255*desired_polarity)]
        harm+=p@errors/3
        cash+=p@(8-err+.25*(8-bits[action])-.15*read)/3
        retain+=p@(errors<=2)/3
    visits=sum(retain**k for k in range(5))
    return dict(accuracy=1-p@err/8,reads=p@read,cash=cash,errors=harm,renew=retain,
                five_cash=cash*visits,five_harm=harm*visits,services=visits)

def validate(candidates,outcomes,law):
    # One fully observed fresh validation panel; never reuse it as a service.
    # Candidate order breaks ties in favor of restoring the intact model.
    scores=np.array([bits[pred^world] for pred in candidates])
    picks=scores.argmin(axis=0)
    probs=np.bincount(picks,weights=law/law.sum(),minlength=len(candidates))
    return dict(probabilities=probs.tolist(),performance={k:float(sum(p*r[k] for p,r in zip(probs,outcomes)))
                                                          for k in outcomes[0]})
def run():
    root=Scientist();costs=[]
    for n in range(2):
        work=commission(root,n,17001+n);root,size=root.build()
        costs.append((work['reads'],size))
    orig,baseline=procedure(root)
    assert np.array_equal(orig,decode(root,baseline))
    score=evaluate(orig,baseline)
    records=[]
    for old,count in sorted(root.archive.items()):
        for site in range(8):
            mutant,_=root.build()
            mutant.archive[old]-=1
            if mutant.archive[old]==0:del mutant.archive[old]
            new=old^(1<<site)
            mutant.archive[new]=mutant.archive.get(new,0)+1
            child,size=mutant.build()
            pred,mask=procedure(child)
            assert np.array_equal(pred,decode(child,mask))
            fixed_query=decode(child,baseline)
            fixed_decoder=decode(root,mask)
            full=evaluate(pred,mask)
            private=evaluate(pred,mask,override=True)
            blind=evaluate(pred,mask,override='blind')
            assert abs(full['renew']-private['renew'])<1e-12 and abs(full['renew']-blind['renew'])<1e-12
            # Restore the single original labeled bit with a trusted retained
            # mapping and fault location. Verify the actual reconstructed object.
            repaired,_=child.build();repaired.archive[new]-=1
            if not repaired.archive[new]:del repaired.archive[new]
            repaired.archive[old]=repaired.archive.get(old,0)+1
            assert repaired==root
            query=evaluate(fixed_decoder,mask);decoder=evaluate(fixed_query,baseline)
            validation=validate([orig,fixed_decoder,fixed_query,pred],
                                [score,query,decoder,full],held)
            records.append(dict(validation=validation,old=old,site=site,multiplicity=count,bytes=size,
                                new_mask=bool(np.any(mask!=baseline)),new_prediction=bool(np.any(pred!=orig)),
                                full=full,query_only=query,
                                decoder_only=decoder,private=private,blind=blind,
                                ancestor=evaluate(pred,mask,law=ancestral)))
    vote_cases=[]
    for cue,labels in enumerate(root.votes):
        true=int(labels[1]>labels[0])
        for kind in ('one_reversed','row_lost','row_swapped'):
            m,_=root.build()
            if kind=='one_reversed':
                m.votes[cue][true]-=1;m.votes[cue][1-true]+=1
            elif kind=='row_lost':m.votes[cue]=[0,0]
            else:m.votes[cue]=labels[::-1]
            policy=[]
            for c in range(3):
                node,_=m.build();node.revise(c);policy.append(node.mandate)
            # First-service only for missing rows, whose tie behavior carries state.
            stats=evaluate(orig,baseline,policy)
            blind=evaluate(orig,baseline,policy,override='blind')
            vote_cases.append(dict(cue=cue,blind_first={k:blind[k] for k in ('cash','errors','renew')},kind=kind,policy=policy,
                                   first={k:stats[k] for k in ('cash','errors','renew')}))
    return dict(blind_table=[[*k,v] for k,v in sorted(blind_entries.items())],costs=costs,archive=root.archive,votes=root.votes,baseline=score,
                baseline_blind=evaluate(orig,baseline,override='blind'),baseline_private=evaluate(orig,baseline,override=True),changes=records,vote_cases=vote_cases)
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run(),indent=2))
