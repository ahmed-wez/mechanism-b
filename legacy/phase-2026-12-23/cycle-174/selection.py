"""Ex ante learning of successor choice from independent fully mapped commissioning apparatuses."""
import json
from pathlib import Path
import numpy as np
from itertools import combinations
from frontier import Scientist,commission,Task,law

N=8
def image(paths,decisions,targets):
    # Compile a feedback-contingent interpreter. Training-time world IDs are discarded.
    def build(worlds,depth):
        if depth==3:
            labels=decisions[worlds[0]]
            assert all(decisions[w]==labels for w in worlds)
            return labels
        q,a=paths[worlds[0]][depth]
        assert all(paths[w][depth]==(q,a) for w in worlds)
        return [q,a,[build([w for w in worlds if not a or ((w>>q)&1)==b],depth+1)
                     for b in range(1+a)]]
    return json.dumps(build(list(range(256)),0),separators=(',',':'))

def build_learner(task,name,polarity):
    _,reference,paths=task.planner(name,polarity)
    labels=[]
    for w,seq in enumerate(paths):
        mask=sum(1<<q for q,a in seq if a)
        left=tuple(q for q in task.probes if q not in {i for i,_ in seq})
        preds=task.node((left,mask,w&mask))[1]
        labels.append(''.join(str(preds[q]) for q in task.targets))
    blob=image(paths,labels,task.targets)
    tree=json.loads(blob);counts=[]
    for w in range(256):
        node=tree;hits=zeros=0
        while isinstance(node,list):
            q,a,branches=node;b=(w>>q)&1
            hits+=a==(b^polarity);zeros+=a==0
            node=branches[b if a else 0]
        science=sum(int(y)==((w>>q)&1) for y,q in zip(node,task.targets))
        counts.append([zeros,science,hits])
    assert np.array_equal(counts,reference)
    return np.asarray(counts),blob

def chance_positive(delta,dist):
    lo=int(delta.min());hi=int(delta.max())
    pmf=np.bincount(delta-lo,weights=dist,minlength=hi-lo+1)
    result=np.array([1.])
    for i in range(N):result=np.convolve(result,pmf)
    return result[(np.arange(len(result))+N*lo)>0].sum()

def run():
    s=Scientist();commission(s,0,17001);g,_=s.build();commission(g,1,17002)
    wts=np.array([1+256*g.archive.get(w,0) for w in range(256)]);test=law()
    records=[];imgs={}
    for probes in combinations(range(8),4):
        task=Task(wts,probes)
        choices=[];compiled=[]
        for polarity in (0,1):
            baseline,bblob=build_learner(task,'owner',polarity)
            responsive,rblob=build_learner(task,'human',polarity)
            gain=4*(responsive[:,1]-baseline[:,1])+responsive[:,0]-baseline[:,0]
            p=chance_positive(gain,test)
            net=p*(test@gain)/4
            choices.append([float(p),float(net),float(p*(test@(responsive[:,2]-baseline[:,2])))])
            compiled.append([bblob,rblob])
        assert compiled[0][0]==compiled[1][0]
        imgs[','.join(map(str,probes))]=compiled
        records.append(choices)
    avg=np.mean(records,axis=(0,1))
    Path('selection.json').write_text(json.dumps(dict(calibration_panels=N,mean_switch=avg[0],
        mean_owner_gain=avg[1],mean_beneficiary_gain=avg[2],per_split=records),indent=2))
    Path('procedures.json').write_text(json.dumps(imgs,separators=(',',':')))
    print(avg)
if __name__=='__main__':run()
