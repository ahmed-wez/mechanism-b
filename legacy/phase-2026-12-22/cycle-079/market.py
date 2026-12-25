"""Pairwise store competition with a free, binding choice of assortment branches."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations,permutations,product
import json,sys,random
from study import load
FULL=(0,1,2,3)
MENUS=[s for k in (2,3,4) for s in combinations(FULL,k)]

def game(dist,m):
    total=sum(dist.values())
    def value(s,t):
        dollars=welfare=0
        for rank,n in dist.items():
            best=next(i for i in rank if i in s or i in t)
            if best in s:dollars+=n*m[best]*(1 if best in t else 2)
            welfare+=n*(best==rank[0])
        return F(dollars,2*total),F(welfare,total)
    return {(s,t):value(s,t) for s,t in product(MENUS,repeat=2)}

def analyze(pay):
    rows=[]
    for s in MENUS[:-1]:
        rare=pay[FULL,s][0]-pay[s,s][0]
        common=pay[FULL,FULL][0]-pay[s,FULL][0]
        assert common>0
        threshold=-rare/(common-rare) if rare<0 else F(0)
        rows.append(dict(resident=s,rare=rare,common=common,threshold=threshold,
                         resident_top=pay[s,s][1]))
    stable=[s for s in MENUS if all(pay[t,s][0]<=pay[s,s][0] for t in MENUS)]
    return rows,stable

def run(path):
    rows=list(load(path));ids=list(range(len(rows)));random.Random(2079).shuffle(ids)
    def dist(keys):return Counter(tuple(v for v in rows[i][1] if v<4) for i in keys)
    train,test=dist(ids[:2500]),dist(ids[2500:])
    primary,eq=analyze(game(test,(1,2,3,4)))
    training,eq_train=analyze(game(train,(1,2,3,4)))
    worst=max(training,key=lambda row:row['threshold'])
    chosen=next(row for row in primary if row['resident']==worst['resident'])
    counts=Counter();peak=F(0)
    for m in permutations((1,2,3,4)):
        out,e=analyze(game(test,m))
        counts.update(['single_equilibrium' if len(e)==1 else 'multiple_equilibria'])
        counts['unable_to_invade_cases']+=sum(r['rare']<0 for r in out)
        peak=max(peak,max(r['threshold'] for r in out))
    # Compare a resident against every static subset, including credible contingent
    # offers (each realizes its union). Independent randomization only averages these payoffs.
    return dict(primary_rows=primary,primary_symmetric_equilibria=eq,training_equilibria=eq_train,
                resident_selected_on_training=chosen,margin_permutations=24,counts=dict(counts),
                maximum_pairwise_entry_threshold=peak)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2,default=str))
