"""Strong matched laboratory: any adaptive sequence of raw measurements on a retained specimen."""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
import json
from commissioning import costs
H=tuple(product(range(3),range(2),range(2)))
READS=tuple(product(range(2),range(4)))
def bit(row,op):
    f,g,y=row;j,p=op
    return y^int(j!=g and p==f)
def tree(h,m,prize=0):
    @lru_cache(None)
    def go(rows):
        types=tuple(sorted({(f,g) for f,g,y in rows}))
        l,b=costs(types);full=len({r[0] for r in rows})==1
        # Primary score founder + participating parties; ties favor lower outsider cost.
        cand=(h*l+m*b-prize*full,b,0,l,int(full),None)
        for op in READS:
            yes=tuple(r for r in rows if bit(r,op))
            if not yes or yes==rows:continue
            no=tuple(r for r in rows if r not in yes)
            a,c=go(yes),go(no)
            avg=lambda i: F(len(yes)*a[i]+len(no)*c[i],len(rows))
            q=(1+avg(0),avg(1),1+avg(2),avg(3),avg(4),op)
            if q[:2]<cand[:2]:cand=q
        return cand
    return go
def frontier(h,kind):
    @lru_cache(None)
    def recur(rows):
        k=len({r[0] for r in rows});n=len(rows)
        l,_=costs(tuple({r[:2] for r in rows}))
        score=(k==1) if kind=='full' else 3-k
        book={n*score:n*h*l}
        for op in READS:
            yes=tuple(r for r in rows if bit(r,op))
            if not yes or yes==rows:continue
            no=tuple(r for r in rows if r not in yes)
            for (i,x),(j,z) in product(recur(yes).items(),recur(no).items()):
                key=i+j;val=x+z+n
                if key not in book or val<book[key]:book[key]=val
        return book
    q=recur(H);mx=max(q);cmin=min(q.values())
    return dict(min_cost=cmin/12,private_scores=[F(i,12) for i,v in q.items() if v==cmin],
                full_cost=q[mx]/12,price=max(F(q[mx]-v,mx-i) for i,v in q.items() if i!=mx))
def actual(go,row):
    states=H;steps=0
    while (op:=go(states)[-1]) is not None:
        observed=bit(row,op)
        states=tuple(r for r in states if bit(r,op)==observed);steps+=1
    phases={r[0] for r in states}
    # Fresh local and remote specimens are distinct from the experimental specimen.
    completed=0
    for remote,current,load in product(range(2),range(4),range(2)):
        if current in phases:continue
        assert bit((row[0],remote,load),(0,current))==load
        completed+=1
    return steps,len(phases),completed
def run():
    cases=[]
    for h,m in ((0,7),(0,9),(4,12),(8,8),(12,0),(12,12),(24,0),(24,12)):
        go=tree(h,m);v,b,lab,l,complete,op=go(H)
        paths=[actual(go,r) for r in H]
        assert sum(p[0] for p in paths)/12==float(lab)
        cases.append(dict(h=h,m=m,lab=lab,peak=max(d for d,k,t in paths),local_read_cost=l,
                          outsider_cost=b,completion=complete,root=op,transfer_cases=sum(p[2] for p in paths)))
    return dict(cases=cases,full=frontier(12,'full'),width=frontier(12,'width'))
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
