"""Exact empirical science opportunity cost of preserving a private option."""
import json
import numpy as np
from handoff import SCI,GAIN,channel,measure

def evaluate(count,k,e,best):
    t=channel(k,e)
    den=2*sum(count)*t[0].sum()
    opt=round(best*den)
    ratio=0;free=0
    for start in range(0,k**8,512):
        enc=(np.arange(start,min(start+512,k**8))[:,None]//k**np.arange(8))%k
        joint=t[enc].transpose(0,2,1)*np.array(count)
        science=(joint@SCI).max(2).sum(1)
        option=(joint@GAIN).max(2).sum(1)
        gap=opt-science
        assert (gap>=0).all()
        if (gap==0).any():
            free=max(free,int(option[gap==0].max()))
        if (gap>0).any():
            ratio=max(ratio,float((option[gap>0]/gap[gap>0]).max()))
    return None if free else ratio

if __name__=='__main__':
    res=json.load(open('results.json'));audit=json.load(open('audit.json'))
    out=[]
    for r,row in zip(res,audit):
        outrow=[]
        for case,v in zip(r['cases'],row):
            k,e=case['symbols'],case['flip_percent']
            threshold=evaluate(r['train'],k,e,v['best_science'])
            test=measure(np.array(r['test']),channel(k,e),np.array(v['encoder']),np.array(v['decoder']))
            outrow.append(dict(science_weight_threshold=threshold,test_at_training_science_optimum=test))
        out.append(outrow)
    print(json.dumps(out,indent=2))
