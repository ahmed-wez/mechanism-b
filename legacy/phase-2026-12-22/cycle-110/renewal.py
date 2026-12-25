"""Discount thresholds for a relationship supplying fresh local observations each month."""
from bargaining import data,train,group,run,F
import json

def audit():
    rows=[r for r in data() if r[0]<=2015]
    out=[]
    for r in run():
        if r['segment']!='calibration':continue
        v=r['view'];c=r['price'];stats=r['outcomes'];n=r['n']
        minimum=F(0);point=None
        for g,(z,m,s) in train(rows,v).items():
            if not m+s:continue
            p=m/(m+s)
            # General dispatch in defiance of the frost recommendation is detected for sure.
            need=max(0,3*p-2)
            # A secret read followed by general only in mild cases is detected conditional on mild.
            if c is not None and p:need=max(need,1-c/p)
            if need>minimum:minimum=need;point=list(g)
        def threshold(outside):
            premium=(stats['veto']['cash']-stats[outside]['cash'])/n
            return dict(premium=premium,threshold=(minimum/(minimum+premium) if minimum and premium>0
                                else (0 if not minimum and premium>=0 else None)))
        out.append(dict(price=c,required_continuation_loss=minimum,limiting_group=point,
                   refusal=threshold('refuse'),renewable_binary=threshold('binary'),
                   unrestricted_feed=threshold('sale')))
    return out
if __name__=='__main__':print(json.dumps(audit(),indent=2,default=str))
