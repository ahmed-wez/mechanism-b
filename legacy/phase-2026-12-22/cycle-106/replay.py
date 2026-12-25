"""Learn two sampling rules at Heathrow, then allocate distinct Oxford assay requests."""
import csv
import json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / 'cycle-095'

def station(name):
    with (BASE / (name+'.csv')).open() as f:
        return {(int(r['year']),int(r['month'])):
                tuple(F(r[k].strip('*')) for k in ('tmax','rain')) for r in csv.DictReader(f)}

def median(xs):
    return sorted(xs)[len(xs)//2]

def climate(data):
    return {m:tuple(median([data[y,m][j] for y in range(1961,1991)]) for j in (0,1))
            for m in range(1,13)}

def features(data,ref,y,m):
    # Both covariates are available before destructive assay of this month's sample.
    prev=(y,m-1) if m>1 else (y-1,12)
    return (data[y,m][0]-ref[m][0],data[prev][1]-ref[prev[1]][1])

def hit(data,ref,y,m,side):
    wet=data[y,m][1]>ref[m][1]
    return wet if side==0 else not wet

def discover(data,ref,side):
    rows=[(features(data,ref,y,m),hit(data,ref,y,m,side))
          for y in range(1991,2021) for m in range(1,13)]
    candidates=[]
    for j in range(2):
        for sign in (-1,1):
            xs=sorted(sign*x[j] for x,_ in rows)
            for q in (1,2,3): # target 25%, 50% or 75% eligibility
                cut=xs[q*len(xs)//4]
                eligible=[b for x,b in rows if sign*x[j]>=cut]
                candidates.append((F(sum(eligible),len(eligible)),len(eligible),j,sign,cut))
    return max(candidates)

def run():
    train=station('heathrow');target=station('oxford')
    ref=climate(train);local=climate(target)
    rules=[discover(train,ref,i) for i in (0,1)]
    rows=[]
    for m in range(1,13):
        stream=[]
        # Disjoint vintages allow a local owner to execute without duplicate use.
        for i,years in enumerate((range(2020,2023),range(2023,2026))):
            _,_,j,sign,cut=rules[i]
            for y in years:
                if sign*features(target,local,y,m)[j]>=cut:
                    stream.append((i,y,hit(target,local,y,m,i)))
        rows.append(stream)
    result={}
    for mode in ('uncoupled','shared','split','freeze','oracle_split'):
        work=hits=violations=excess=0
        for stream in rows:
            counts=Counter(i for i,_,_ in stream)
            quotas={'uncoupled':(2,2),'shared':(2,2),'split':(1,1),
                    'freeze':(0,0)}.get(mode)
            if mode=='oracle_split':
                a=min(2,counts[0]);quotas=(a,2-a)
            used=[0,0]
            for i,_,b in stream:
                if used[i]>=quotas[i] or (mode=='shared' and sum(used)>=2): continue
                used[i]+=1;hits+=int(b)
            total=sum(used)
            work+=total;violations+=int(total>2);excess+=max(0,total-2)
        result[mode]=dict(assays=work,confirmed_targets=hits,months_below_reserve=violations,
                          total_missing_reserve_units=excess)
    assert result['shared']==result['oracle_split']
    return dict(rules=[list(map(str,r)) for r in rules],requests=[
            [[i,y,int(b)] for i,y,b in stream] for stream in rows],results=result)

if __name__=='__main__':print(json.dumps(run(),indent=2))
