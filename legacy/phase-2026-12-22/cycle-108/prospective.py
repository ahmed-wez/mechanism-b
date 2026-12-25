"""Retire records at end-2023; select the subsequent scientific question using 2024–25."""
from invest import F,station,climate,RANKS,candidates,market
from replay import features,discover
import json

def later(data,m):
    reference=sorted(data[y,m][1] for y in range(1961,1991))
    def shift(k):
        threshold=reference[k-1]
        historic=sum(v>threshold for v in reference)/F(30)
        recent=sum(data[y,m][1]>threshold for y in (2024,2025))/F(2)
        return abs(recent-historic),k
    return max(RANKS,key=shift)

def run_forward():
    train=station('heathrow');tar=station('oxford')
    rules=[discover(train,climate(train),i) for i in (0,1)]
    ref=climate(tar);streams=[]
    for m in range(1,13):
        seq=[]
        for side,(acc,n,j,sign,cut) in enumerate(rules):
            for y in range(2018+3*side,2021+3*side):
                if sign*features(tar,ref,y,m)[j]>=cut:seq.append((side,y,None))
        streams.append(seq)
    t=candidates(streams,2018,later,range(1988,2018,6))
    outcomes=market(t)
    realized=[]
    for m,seq in enumerate(streams,1):
        if len(seq)<2: continue
        rank=later(train,m)
        cut=sorted(tar[y,m][1] for y in range(1961,1991))[rank-1]
        realized.append(sum(tar[y,m][1]>cut for y in range(2018,2024)))
    return dict(verified_six_vintage_counts=realized,active=[m for m,s in enumerate(streams,1) if len(s)>=2],
                chosen=[later(train,m) for m,s in enumerate(streams,1) if len(s)>=2],
                results=[{k:v for k,v in r.items() if k!='menu'} for r in outcomes
                         if r['bit_rival_bid']==F(1,8) and r['spot']==1],
                commitments=[r['menu'] for r in outcomes if r['bit_rival_bid']==F(1,8)
                             and r['spot']==1 and r['mode']=='uncertain'][0])
if __name__=='__main__': print(json.dumps(run_forward(),indent=2,default=str))
