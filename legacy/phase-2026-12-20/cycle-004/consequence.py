"""Causal fulfillment trials and exact fixed-design search."""
from collections import Counter
from itertools import combinations,combinations_with_replacement
from pathlib import Path
import json
N=6
sites=range(N)
tree=((0,1),(1,2),(1,3),(3,4),(3,5))
pairs=list(combinations(sites,2))
def distances(edges):
    d=[[0 if i==j else 999 for j in sites] for i in sites]
    for a,b in edges:d[a][b]=d[b][a]=1
    for k in sites:
        for i in sites:
            for j in sites:d[i][j]=min(d[i][j],d[i][k]+d[k][j])
    return d
D=distances(tree)
loads=[tuple(t.count(i) for i in sites) for t in combinations_with_replacement(sites,4)]
def burden(row,x):return sum(a*b for a,b in zip(row,x))
def cutsize(edges):
    return min(sum(((mask>>a)^(mask>>b))&1 for a,b in edges) for mask in range(1,32))
def design():
    choices=[]
    for es in combinations(pairs,9):
        if any(sum(i in e for e in es)!=3 for i in sites):continue
        if cutsize(es)>=3:choices.append((sum(D[a][b] for a,b in es),es))
    return min(choices)[1],len(choices)
def fulfill(row,x,overhead):
    stock=32-overhead
    effort=0
    for destination,count in enumerate(x):
        for _ in range(count):
            for step in range(row[destination]):
                stock-=1;effort+=1
    assert stock>=0
    jobs=0
    while stock:
        stock-=1;jobs+=1
    return jobs,effort
def trial(es,x,alternate=None):
    readings=[]; total=0
    for j,(a,b) in enumerate(es):
        left,work=fulfill(D[a],x,j%4);right,other=fulfill(D[b],x,j%4)
        total+=work+other
        if alternate is not None:
            # Real location-dependent background consumption in both arms
            # can mimic a false distribution, after adding a common offset.
            left-=12+burden(D[a],alternate)-burden(D[a],x)
            right-=12+burden(D[b],alternate)-burden(D[b],x)
            assert min(left,right)>=0
        readings.append(right-left)
    return readings,total
def signature(es,x):
    return tuple(burden(D[a],x)-burden(D[b],x) for a,b in es)
def fresh():
    return [(e,distances(tree+(e,))) for e in pairs if e not in tree]
def main():
    es,count=design()
    sigs={x:signature(es,x) for x in loads}
    nearest=min(sum(a!=b for a,b in zip(sigs[x],sigs[y])) for x,y in combinations(loads,2))
    stats=Counter();work_range=[];example=None
    for x in loads:
        obs,work=trial(es,x);work_range.append(work)
        assert tuple(obs)==sigs[x]
        record=list(obs);record[3]+=5
        keep=[q for q,v in sigs.items() if sum(a!=b for a,b in zip(record,v))<=1]
        assert keep==[x]
        proxy=x[::-1]
        fake,_=trial(es,x,proxy);assert tuple(fake)==sigs[proxy]
        stats['source_corrections']+=proxy!=x
        for edge,d in fresh():
            for a,b in pairs:
                for key,h in [('corrected',keep[0]),('source',proxy)]:
                    chosen=min((a,b),key=lambda i:burden(d[i],h))
                    best=min(burden(d[i],x) for i in (a,b))
                    _,real=fulfill(d[chosen],x,0)
                    stats[key+'_excess_work']+=real-best
                    stats[key+'_strict_errors']+=real>best
                stats['new_decisions']+=1
        if x==(0,0,1,0,0,3):
            example=dict(inherited=proxy,evidence=record,edges=es,estimated=keep[0],research_rework=work)
    return dict(design=es,feasible_cubic_graphs=count,min_cut=cutsize(es),finite_min_distance=nearest,
                loads=len(loads),work_range=[min(work_range),max(work_range)],stats=stats,example=example)
if __name__=='__main__':
    Path(__file__).with_name('result.json').write_text(json.dumps(main(),indent=2))
