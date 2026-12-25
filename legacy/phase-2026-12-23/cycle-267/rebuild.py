"""Cross a constructor's scientific archive with the observations it acquired."""
from functools import lru_cache
from pathlib import Path
import json,sys
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'cycle-259'))
from divergence import exact_physical_weights,Scientist,commission,weights
from organism import physical,assay,TABLES

def panel_sequence(seed):
    rng=np.random.default_rng(seed)
    return [(physical(rng,1),int(rng.integers(3))) for _ in range(36)]

@lru_cache(None)
def design(archive):
    return Scientist(dict(archive)).design()

def tree(s):
    return design(tuple(sorted(s.archive.items())))

def trial(s,seq,frozen=None):
    acquired=[]
    reads=0
    for world,cue in seq:
        chooser=frozen if frozen is not None else tree(s)
        _,mask=assay(chooser,world)
        mass=weights(s)
        allowed=(np.arange(256)&mask)==(world&mask)
        pred=(mass[allowed]@TABLES[allowed])*2>mass[allowed].sum()
        # The inherited scientist's current beliefs decode even a transplanted query tree.
        known=[(k,n) for k,n in s.archive.items() if k&mask==world&mask]
        def ambiguity(i):
            pos=sum(n for k,n in known if (k>>i)&1)
            return min(pos,sum(n for k,n in known)-pos)
        i=max((i for i in range(8) if not (mask>>i)&1),key=ambiguity)
        mask|=1<<i
        if pred[i]!=((world>>i)&1) or not s.archive:
            s.archive[world]=s.archive.get(world,0)+1
            acquired.append(world)
            mask=255
        reads+=mask.bit_count()
        s.votes[cue][(0,1,1)[cue]]+=1
    return acquired,reads

def replay(base,logs):
    s,_=base.build()
    for w in logs:s.archive[w]=s.archive.get(w,0)+1
    return s

law=exact_physical_weights()
@lru_cache(None)
def scored(archive):
    chooser=design(archive)
    correct=n=0
    for w in np.flatnonzero(law):
        pred,mask=assay(chooser,int(w))
        correct+=law[w]*(8-(pred^int(w)).bit_count())
        n+=law[w]*mask.bit_count()
    # Independent transcript grouping and decoder assembly for each reached leaf.
    score=0
    model_weight=weights(Scientist(dict(archive)))
    def verify(mask,answer,left):
        nonlocal score
        read=chooser(mask,answer,left)[1]
        if read>=0:
            bit=1<<read
            verify(mask|bit,answer,left-1)
            verify(mask|bit,answer|bit,left-1)
            return
        compatible=(np.arange(256)&mask)==answer
        ones=model_weight[compatible]@TABLES[compatible]
        prediction=2*ones>model_weight[compatible].sum()
        score+=int(law[compatible]@(TABLES[compatible]==prediction).sum(axis=1))
    verify(0,0,2)
    assert score==correct
    return correct/(8*law.sum()),n/law.sum()

def evaluate(s):
    result=scored(tuple(sorted(s.archive.items())))
    return float(result[0]),float(result[1])

def retention(parent):
    rows=[]
    for seed in range(267100,267124):
        seq=panel_sequence(seed)
        cal=[w for w,_ in panel_sequence(seed+1000)][:8]
        row={}
        for key,base in [('inherit',parent),('reset',Scientist())]:
            acquired,_=base.build()
            observations,reads=trial(acquired,seq)
            recent=replay(Scientist(),observations)
            candidates=[acquired,recent,base]
            hits=[]
            for model in candidates:
                chooser=tree(model)
                hits.append(sum(8-(assay(chooser,w)[0]^w).bit_count() for w in cal))
            chosen=int(np.argmax(hits))
            # Construct the scientific child without resetting its mandate evidence.
            child,_=acquired.build()
            child.archive=candidates[chosen].archive.copy()
            rebuilt,size=child.build()
            assert rebuilt==child and rebuilt.votes==acquired.votes
            row[key]=dict(validation_hits=hits,choice=chosen,reads=reads,
                          retained_bytes=size,validated=evaluate(rebuilt)[0],
                          both=evaluate(acquired)[0],recent=evaluate(recent)[0])
        # An ex ante private or beneficiary planner can simply buy 16 complete
        # maps from the first 16 opportunities. It never sees the scoring law.
        direct=replay(Scientist(),[w for w,_ in seq[:16]])
        direct_accuracy,direct_reads=evaluate(direct)
        row['direct']={'accuracy':direct_accuracy,'test_reads':direct_reads}
        rows.append(row)
    return dict(direct_accuracy=float(np.mean([r['direct']['accuracy'] for r in rows])),
                direct_test_reads=float(np.mean([r['direct']['test_reads'] for r in rows])),
                direct_vs_validation_wins=sum(r['direct']['accuracy']>r['inherit']['validated'] for r in rows),
                rows=rows,arms={key:dict(choices=[sum(r[key]['choice']==i for r in rows) for i in range(3)],
                **{v:float(np.mean([r[key][v] for r in rows])) for v in ['reads','validated','both','recent']})
                for key in ['inherit','reset']})
def run():
    parent=Scientist()
    startup=commission(parent,0,17001)
    reset=Scientist()
    rows=[]
    for seed in [17002]+list(range(267001,267024)):
        seq=panel_sequence(seed)
        rowscore={}
        logs={}
        for key,base,frozen in [('inherited',parent,None),('empty',reset,None),
                               ('frozen_parent_queries',parent,tree(parent)),
                               ('reset_queries_only',parent,tree(reset))]:
            s,_=base.build()
            obs,reads=trial(s,seq,frozen)
            rebuilt=replay(base,obs)
            assert s.archive==rebuilt.archive
            logs[key]=obs
            rowscore[key]=dict(accuracy=evaluate(s)[0],commission_reads=reads,
                               maps=len(obs),test_reads=evaluate(s)[1])
            if seed==17002 and frozen is None:
                reference,_=base.build()
                rc=commission(reference,1,seed)
                assert reference==s and rc['reads']==reads
        for key,base,other in [('empty_with_inherited_log',reset,'inherited'),
                               ('inherited_with_empty_log',parent,'empty')]:
            s=replay(base,logs[other])
            rowscore[key]=dict(accuracy=evaluate(s)[0],test_reads=evaluate(s)[1])
        # Can the erased child obtain the parent's original apparatus tables again?
        old=set(parent.archive)
        found=set(logs['empty'])
        available={w for w,_ in seq}
        rows.append(dict(seed=seed,arms=rowscore,available=len(old&available),
                         reacquired=len(old&found),inherited_new=len(set(logs['inherited'])-old)))
    names=rows[0]['arms']
    mean={k:{field:float(np.mean([r['arms'][k][field] for r in rows])) for field in names[k]} for k in names}
    def a(row,k):return row['arms'][k]['accuracy']
    def delta(row):
        i=a(row,'inherited');e=a(row,'empty')
        x=a(row,'inherited_with_empty_log');y=a(row,'empty_with_inherited_log')
        direct=((i-y)+(x-e))/2
        collection=((i-x)+(y-e))/2
        assert abs(i-e-direct-collection)<1e-12
        return [i-e,direct,collection,(i-y)-(x-e)]
    effect=np.array([delta(r) for r in rows])
    return dict(retention=retention(parent),startup=startup,initial_accuracy=[evaluate(parent)[0],evaluate(reset)[0]],means=mean,
                decomposition_mean=effect.mean(axis=0).tolist(),total_range=[effect[:,0].min(),effect[:,0].max()],
                wins=int((effect[:,0]>1e-12).sum()),ties=int((abs(effect[:,0])<=1e-12).sum()),
                reacquired=sum(r['reacquired'] for r in rows),available=sum(r['available'] for r in rows),
                rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
