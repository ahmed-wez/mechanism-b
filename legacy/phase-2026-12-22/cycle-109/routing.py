"""Learn value-of-observation routing policies and replay them chronologically."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import json

def data():
    rows=[]
    for line in Path(__file__).with_name('oxford.txt').read_text().splitlines():
        w=line.split()
        if not w or not w[0].isdigit() or not 1961<=int(w[0])<=2025: continue
        yr,mo=map(int,w[:2]); av=F(w[3].strip('*')); frost=int(w[4].strip('*'))
        rows.append((yr,mo,av,frost,'*' in w[4]))
    assert len(rows)==65*12
    return rows

def route_score(action,frost,value,weight):
    if action=='general':return 1-weight*int(frost>=1)
    if action=='winter':return value*int(frost>=3)
    return 0

def policy(train,value,weight,views):
    # Fit within each monthly-mean minimum-temperature stratum.
    groups=defaultdict(list)
    for _,_,t,f,_ in train:groups[t//2].append(f)
    table={}
    for g,fs in groups.items():
        def choose(xs):
            return max(('general','winter','hold'),key=lambda a:sum(route_score(a,f,value,weight) for f in xs))
        def payoff(xs,a):return sum(route_score(a,f,value,weight) for f in xs)
        a=choose(fs);best=(F(payoff(fs,a)), 'none', {0:a})
        for view,fee in views:
            groups2=defaultdict(list)
            for f in fs:groups2[signal(view,f)].append(f)
            acts={k:choose(xs) for k,xs in groups2.items()}
            score=sum(payoff(xs,acts[k]) for k,xs in groups2.items())-len(fs)*fee
            if score>best[0]:best=(score,view,acts)
        table[g]=best[1:]
    return table

def signal(view,f):
    if view=='none':return 0
    if view=='any':return int(f>=1)
    if view=='severe':return int(f>=3)
    return min(f,3)

FEES={'none':F(0),'any':F(1,8),'severe':F(1,8),'count':F(1,4)}
def replay(rows,table,value,weight):
    c=Counter();cash=F(0);required=F(0)
    for _,_,t,f,est in rows:
        g=min(table,key=lambda k:abs(k-t//2));view,acts=table[g]
        s=signal(view,f)
        # Unseen measured states have known payoff consequences for full or severe bins,
        # except that a nonsevere bit alone cannot distinguish mild frost from none.
        if s in acts:a=acts[s]
        elif view=='severe' and s==0:a='general' if weight==0 else 'hold'
        elif view=='any':a='winter' if s else 'general'
        else:
            a=max(('general','winter','hold'),key=lambda a:route_score(a,3 if view=='severe' else s,value,weight))
        cash-=FEES[view];required=max(required,-cash)
        cash+=route_score(a,f,value,0);c[view]+=1;c[a]+=1
        if a=='general' and f>=1:c['exposures']+=1;c['mild' if f<3 else 'severe_exposures']+=1
    return dict(stats=dict(c),net_cash=str(cash),starting_float=str(required),
                cash_less_modeled_loss=str(cash-weight*c['exposures']))

def run():
    rows=data();train=[r for r in rows if r[0]<=2000];valid=[r for r in rows if 2001<=r[0]<=2015]
    test=[r for r in rows if r[0]>=2016];out=[]
    for value in (0,3):
        for w in (0,4):
            for name,views in [('proxy',[]),('severe_only',[('severe',FEES['severe'])]),
                     ('any_only',[('any',FEES['any'])]),('choice',[('any',FEES['any']),('severe',FEES['severe']),('count',FEES['count'])])]:
                p=policy(train,value,w,views);v=replay(valid,p,value,w)
                # Refit on completed historical validation before deploying.
                q=policy(train+valid,value,w,views)
                out.append(dict(value=value,weight=w,menu=name,validation=v,
                                transfer=replay(test,q,value,w)))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
