"""Spend the earned reserve on a larger investigation using a synthesized design generator."""
from itertools import combinations,combinations_with_replacement
from pathlib import Path
import json
from collections import deque
from integration import fulfill,burden
root=Path(__file__).resolve().parent
def generator(n,ops):
    offsets={'next':1,'next2':2,'opposite':n//2}
    return sorted({tuple(sorted((i,(i+offsets[o])%n))) for o in ops for i in range(n)})
def connectivity(n,es):
    return min(sum(((mask>>a)^(mask>>b))&1 for a,b in es) for mask in range(1,2**(n-1)))
def distances(n,es):
    adj=[[] for _ in range(n)]
    for a,b in es:adj[a].append(b);adj[b].append(a)
    rows=[]
    for s in range(n):
        dist={s:0};q=deque([s])
        while q:
            u=q.popleft()
            for v in adj[u]:
                if v not in dist:dist[v]=dist[u]+1;q.append(v)
        rows.append([dist[v] for v in range(n)])
    return rows
def main():
    candidates=[]
    for k in range(1,4):
        for ops in combinations(['next','next2','opposite'],k):
            graphs=[generator(n,ops) for n in (4,6)]
            if all(connectivity(n,g)>=3 for n,g in zip((4,6),graphs)):
                candidates.append((sum(map(len,graphs)),ops))
    ops=min(candidates)[1]
    inherited=json.dumps({'ops':ops,'condition':'validate all cuts >=3 at new size'})
    instructions=json.loads(inherited)['ops']
    n=8;edges=generator(n,instructions);assert connectivity(n,edges)>=3
    prior=json.loads((root/'result.json').read_text())['burden']
    wallet=prior['closing']+619 # release the booked reserve, then disburse at actual new-size prices
    ledger=[wallet]
    def pay(n):
        nonlocal wallet
        assert wallet>=n;wallet-=n;ledger.append(wallet)
    pay(12) # search and validating/copying design program
    layout=[(0,1),(0,2),(1,3),(1,4),(2,5),(2,6),(6,7)]
    d=distances(n,layout)
    x=(0,0,1,0,1,0,0,3);records=[];total=0
    pay(8)
    for j,(a,b) in enumerate(edges):
        pay(67)
        left,w=fulfill(d[a],x,j%4);right,z=fulfill(d[b],x,j%4)
        total+=w+z;records.append(right-left+int(j==5)*3)
    pay(8)
    estimates=[]
    for t in combinations_with_replacement(range(n),5):
        q=[t.count(i) for i in range(n)]
        if sum(burden(d[a],q)-burden(d[b],q)!=v for (a,b),v in zip(edges,records))<=1:estimates.append(q)
    assert estimates==[list(x)]
    other=distances(n,layout+[(3,7)])
    pay(6)
    selected=min([3,5,6],key=lambda a:burden(other[a],estimates[0]))
    pay(33);jobs,work=fulfill(other[selected],x,0);wallet+=jobs+16
    return dict(generator=ops,feasible_generators=candidates,design=edges,cut=connectivity(n,edges),
                inherited=inherited,units_research_work=total,identified=estimates,records=records,
                clinical_or_human_study=False,opening=ledger[0],pre_service_spend=ledger[0]-ledger[-2],
                low=min(ledger),closing=wallet,selected=selected,delivery_work=work)
if __name__=='__main__':
    (root/'renewal.json').write_text(json.dumps(main(),indent=2))
