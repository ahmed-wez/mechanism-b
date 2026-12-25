"""Minimum confirmations with a worst-case stale-output allowance after an unannounced change."""
import json
from dispatch import tasks

def protect(weights,limit):
    accumulated=0; checked=[]
    for i,w in enumerate(weights):
        if accumulated+w>limit:
            checked.append(i);accumulated=0
        else: accumulated+=w
    losses=[]
    for cut in range(len(weights)+1):
        stop=next((j for j in checked if j>=cut),len(weights))
        losses.append(sum(weights[cut:stop]))
    assert max(losses)<=limit
    return dict(one_based_checks=[j+1 for j in checked],worst_loss=max(losses))
if __name__=='__main__':
    weights=[int(a!=b) for a,b in tasks()]
    print(json.dumps({str(k):{key:protect(w,k) for key,w in [('replacement',weights),('withdrawal',[1]*60)]}
                      for k in (0,1,2,3)},indent=2))
