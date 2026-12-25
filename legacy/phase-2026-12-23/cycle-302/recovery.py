"""Blind search for a repeatable three-event template, then forward-only evaluation."""
import itertools
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'cycle-184'
sys.path.insert(0,str(BASE))
from replay import quarter, scans

def peaks(t, z, good):
    remaining = good.copy()
    result = []
    for _ in range(48):
        indices = np.flatnonzero(remaining)
        if not len(indices): break
        i=indices[z[indices].argmax()]
        if z[i]<=0: break
        result.append((float(t[i]), float(z[i])))
        remaining &= abs(t-t[i])>1
    return result

def learn(data, end, reject_alias=False):
    quarters=range(2,end+1)
    dates, values = [np.concatenate([data[q][i] for q in quarters]) for i in (0,1)]
    t,z=scans(dates,values,7)
    deepest=peaks(t,z,np.ones(len(t),bool))[:5]
    events=np.array([x for x,y in deepest])
    periods=np.arange(10,30.001,.001)
    residual=(events[:,None]-events[0]+periods/2)%periods-periods/2
    loss=(residual**2).sum(axis=0)
    period=float(periods[loss<=loss.min()+.015].max())
    reference=events[0]
    winner=None
    checks=0
    for width in [3,7,13,21]:
        candidates=[]
        for q in quarters:
            t,z=scans(*data[q],width)
            good=abs((t-reference+period/2)%period-period/2)>.60
            candidates.extend(peaks(t,z,good))
        candidates.sort()
        times,depth=np.array(candidates).T
        for i,j in itertools.combinations(range(len(times)),2):
            p=times[j]-times[i]
            if not 40<=p<=300:continue
            if reject_alias and abs(p-round(p/period)*period)<=.60:continue
            left,right=np.searchsorted(times, [times[j]+p-4,times[j]+p+4])
            checks+=right-left
            for k in range(left,right):
                score=min(depth[i],depth[j],depth[k])*np.sqrt(width)
                key=(score,-abs(times[k]-times[j]-p))
                if winner is None or key>winner[0]:
                    winner=(key,dict(width=width,reference=reference,binary_period=period,
                                     seed=times[[i,j,k]].tolist(),depth=float(score/np.sqrt(width))))
    return winner[1],int(checks)

def deploy(packet, data, start):
    times=packet['seed'].copy()
    out=[]
    for q in range(start,12):
        t,z=scans(*data[q],packet['width'])
        p=np.median(np.diff(times))
        mask=(abs((t-packet['reference']+packet['binary_period']/2)%packet['binary_period']-packet['binary_period']/2)>.60)
        count=np.maximum(1,np.rint((t-times[-1])/p))
        mask &= abs(t-times[-1]-count*p)<4
        ids=np.flatnonzero(mask)
        pick=None
        if len(ids):
            i=ids[z[ids].argmax()]
            if z[i]>=.45*packet['depth']:
                pick=float(t[i]);times.append(pick)
        out.append(dict(q=q,pick=pick,windows=int(mask.sum())))
    return out

def main():
    os.chdir(BASE)
    data={q:quarter(q) for q in range(2,12)}
    human=json.loads((BASE/'packet.json').read_text())
    hg=deploy(human,data,5)
    study={}
    for end in (4,5,6,7):
        packet,checks=learn(data,end)
        child=json.loads(json.dumps(packet))
        outcomes=deploy(child,data,end+1)
        fixed,checked=learn(data,end,True)
        study[end]=dict(packet=packet,triples=checks,blind=outcomes,guided=[r for r in hg if r['q']>end],
                        repaired_packet=fixed,repaired_triples=checked,repaired=deploy(json.loads(json.dumps(fixed)),data,end+1))
    # Scoring only after constructing and running every successor.
    gold={5:344.11218,7:479.98746,8:613.17869,10:749.20260,11:885.91042}
    for row in study.values():
        for label in ('blind','guided','repaired'):
            trace=row[label]
            hits=sum(x['pick'] is not None and abs(x['pick']-gold.get(x['q'],-1e8))<.35 for x in trace)
            row[label+'_scores']=[hits,sum(x['pick'] is not None for x in trace)-hits,sum(x['windows'] for x in trace)]
        print(row['packet']['seed'],row['blind_scores'],row['guided_scores'],row['repaired_scores'],row['repaired_packet']['seed'])
    (HERE/'results.json').write_text(json.dumps(study,indent=2)+'\n')
if __name__=='__main__':main()
