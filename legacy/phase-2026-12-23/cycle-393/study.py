"""Infer an ordinal instrument from critique-conditioned transitions; audit against catalog semantics."""
from collections import Counter,defaultdict
from functools import cache
from fractions import Fraction as F
from pathlib import Path
import json
D=json.loads(Path('instrument.json').read_text())
codes={int(i):v for i,v in D['items'].items()}
events=json.loads(Path('events.json').read_text())
families={'price':(161,170),'food':(73,78),'decor':(50,56),'service':(203,208)}
@cache
def value(i,axis):
    a,b=families[axis];v=[k for k in codes[i] if a<=k<=b];return v[0] if len(v)==1 else None
def binvalue(i):
    return {'below $15':0,'$15-$30':1,'$30-$50':2,'over $50':3}[D['features'][str(value(i,'price'))]]
def rows(cmd,period):
    return [(a,b,n) for q,a,c,b,n in events if c==cmd and period(q)]
early=lambda q:q<'1998'
middle=lambda q:q.startswith('1998')
late=lambda q:q.startswith('1999')
def fit(data,axis):
    # Each order places desired destination later. Enumerate all possible terminal elements.
    A,B=families[axis];keys=tuple(range(A,B+1));edges=Counter()
    for a,b,n in data:
        x,y=value(a,axis),value(b,axis)
        if None not in (x,y):edges[x,y]+=n
    @cache
    def opt(g):
        if not g:return 0,()
        opts=[]
        for x in g:
            sub=tuple(k for k in g if k!=x);score,order=opt(sub)
            opts.append((score+sum(edges[k,x] for k in sub),order+(x,)))
        return max(opts)
    return list(opt(keys)[1])
def success(data,axis,order):
    rank={k:i for i,k in enumerate(order)}
    total=sum(n for a,b,n in data)
    return F(sum(n for a,b,n in data if rank.get(value(b,axis),-1)>rank.get(value(a,axis),10**4)),total)
@cache
def learn(cmd):
    train=rows(cmd,early);val=rows(cmd,middle)
    if not train or not val or not rows(cmd,late):return dict(status="insufficient observed transitions")
    orders={axis:fit(train,axis) for axis in families}
    scores={axis:success(val,axis,v) for axis,v in orders.items()}
    axis=max(scores,key=scores.get)
    return dict(axis=axis,order=orders[axis],validation={k:float(v) for k,v in scores.items()},heldout=float(success(rows(cmd,late),axis,orders[axis])))
def service():
    # The same feasible substitute menu for every construction; no test destination is used.
    menus=defaultdict(Counter)
    for q,a,c,b,n in events:
        if q<'1999' and a!=b:menus[a][b]+=n
    methods={k:Counter() for k in ('coarse','inferred','copy','external','hybrid','hold')}
    pkt=learn('M');rank={v:i for i,v in enumerate(pkt['order'])}
    for a,observed,n in rows('M',late):
        candidates=menus[a]
        if not candidates:continue
        allowed=[b for b in candidates if binvalue(b)<binvalue(a)]
        learned=[b for b in candidates if rank[value(b,'price')]>rank[value(a,'price')]]
        picks={}
        picks['coarse']=max(allowed,key=lambda b:(candidates[b],-b),default=None)
        picks['external']=picks['coarse']
        picks['hybrid']=max(allowed,key=lambda b:(binvalue(b),candidates[b],-b),default=None)
        picks['inferred']=max(learned,key=lambda b:(candidates[b],-b),default=None)
        picks['copy']=max(candidates,key=lambda b:(binvalue(b),candidates[b],-b))
        picks['hold']=None
        for k,b in picks.items():
            z=methods[k];z['events']+=n
            if b is None:z['withhold']+=n;continue
            z['served']+=n;z['bin_points']+=n*(1+binvalue(b))
            dest,src=binvalue(b),binvalue(a)
            z['lower' if dest<src else 'higher' if dest>src else 'unresolved']+=n
    return methods
if __name__=='__main__':
    data=rows('M',late);actual=Counter();rev=Counter()
    for a,b,n in data:
        delta=binvalue(b)-binvalue(a)
        actual['same_item' if a==b else 'same_band' if delta==0 else 'lower' if delta<0 else 'higher']+=n
        rev[a,b]+=n
    cycles=[(a,b,n,rev[b,a]) for (a,b),n in list(rev.items()) if a<b and rev[b,a]]
    print(json.dumps(dict(learning={c:learn(c) for c in ('M','N','L','P','Q','R','S','T')},observed=actual,
            mutual_pairs=len(cycles),witness=cycles[:3],service=service()),indent=1))
