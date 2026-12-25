"""Enumerate raw sensor answers and transmit posterior to an independently scored child."""
from access import F,panels,run,prior,after,product
from functools import reduce
from math import gcd
import json
def execute(mode,reg,timed):
    total=[F(0)]*5;records=[]
    for p,j in product(panels,range(4)):
        def walk(hist,pr,act=None):
            masses=[1]*4
            for lab,r,response in hist:
                for k in range(4):
                    hit=((r>>k)&1)==response
                    masses[k]*=(int(hit) if lab=='owner' else (3 if hit else 1))
            d=reduce(gcd,masses);g=tuple(v//d for v in masses)
            left=2-len(hist)
            if act is None:
                _,op=run(g,p,left,mode,reg,timed)
                if op==('act',):
                    ones=sum(g[k] for k in range(4) if p>>k&1)
                    if mode=='fixed':act=int(p.bit_count()>=2)
                    elif mode in ('owner','intrinsic'):act=int(2*ones<sum(g))
                    else:act=int(2*ones>=sum(g))
            if act is not None:
                post_op=after(g,left,reg)[1] if timed else None
                op=('act',) if post_op is None else ('owner' if post_op[0] else 'yield',post_op[1])
            if op==('act',):
                # Constructor sends calibration data. Child receives no future panel or true index.
                packet=json.loads(json.dumps(dict(model=masses)))
                votes=packet['model'];hits=0
                for t in panels:
                    expect=2*sum(v for n,v in enumerate(votes) if t>>n&1)>=sum(votes)
                    hits+=int(expect==((t>>j)&1))
                first=int(act==((p>>j)&1))
                vals=(first,F(hits,len(panels)),1-first,sum(lab=='owner' for lab,r,x in hist),sum(lab=='yield' for lab,r,x in hist))
                for i,v in enumerate(vals):total[i]+=pr*v
                if p==1 and j==2:records.append(dict(path=hist,action=act,packet=packet,weight=str(pr)))
                return
            lab,r=op;bit=(r>>j)&1
            for obs,q in ([(bit,F(1))] if lab=='owner' else [(bit,F(3,4)),(1-bit,F(1,4))]):
                walk(hist+[(lab,r,obs)],pr*q,act)
        walk([],F(1,56))
    out=json.load(open('results.json'))[mode+'_'+reg+('_timed' if timed else '')]
    assert list(map(str,total))==out['means']
    return records
if __name__=='__main__':
    print(json.dumps({str((mode,reg,t)):execute(mode,reg,t) for mode,reg,t in product(('private','weak','intrinsic','fixed','owner'),('outside','voluntary','free'),(False,True))},indent=1))
