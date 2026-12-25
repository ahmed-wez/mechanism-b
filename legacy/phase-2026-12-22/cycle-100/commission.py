"""Recipient chooses a costly sequential investigation with a binding posterior-cost quote."""
from fractions import Fraction as F
from functools import lru_cache
import json
N=8;H=6;cost=F(1,1000)
values=[F(2*i+1,16) for i in range(N)]
cs=[F(i,8) for i in range(N)]
@lru_cache(None)
def posterior(n,h):
    weights=[F(i,7)**h*(1-F(i,7))**(n-h) for i in range(N)]
    return [w/sum(weights) for w in weights]

def solve(v,mode,fee=F(0)):
    @lru_cache(None)
    def state(n,h):
        w=posterior(n,h)
        mean=sum(p*c for p,c in zip(w,cs));prob=mean/F(7,8)
        if mode=='complete':quote=mean
        elif mode=='fixed':quote=F(7,16)
        elif mode=='select':
            quote=min(sum(a*b for a,b in zip(posterior(l,0),cs)) for l in range(n-h+1))
        elif mode=='robust':
            # Each submitted list may be any subset. Omitted trials may all be failures.
            quote=min(sum(a*b for a,b in zip(posterior(H,H-s),cs)) for s in range(n-h+1))
        else:raise ValueError(mode)
        # Utility, seller increment relative to retention, probe count, cancellation probability,
        # disagreement probability with an informed efficient action, first action.
        keep=(F(0),F(0),F(0),F(0),sum(p for p,c in zip(w,cs) if v>c),'retain')
        buy=(v-quote-fee,quote+fee-mean,F(0),F(1),sum(p for p,c in zip(w,cs) if v<c),'cancel')
        options=[keep,buy]
        if n<H:
            low=state(n+1,h);high=state(n+1,h+1)
            metrics=[(1-prob)*low[i]+prob*high[i] for i in range(5)]
            metrics[0]-=cost;metrics[2]+=1
            options.append((*metrics,'read'))
        return max(options,key=lambda opt:opt[0])
    return state(0,0)

def run():
    out={}
    for mode in ('fixed','complete','select','robust'):
        z=[solve(v,mode) for v in values]
        out[mode]=dict(zip(('buyer','seller','reads','cancel','wrong'),
                           [str(sum(row[i] for row in z)/N) for i in range(5)]))
        out[mode]['first']=[row[-1] for row in z]
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
