"""Exact inverse planning and allocation of a final shared measurement."""
from fractions import Fraction as F
from itertools import product
from functools import cache
import json
import numpy as np
from portfolio import tasks,ROOT

H=np.array([0,270,400,500])
P=np.array([0,55,110,500])
COST=4
def dump(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,np.integer):return int(x)
    raise TypeError(str(type(x)))

def counts(task,h,fit=True):
    return task.counts(h,fit)

def stop(task,h,u):
    vals=u[task.grades]@counts(task,h)
    a=int(vals.argmax())
    return int(vals[a]),a

def children(h,j):
    return tuple(tuple(sorted((*h,(j,v)))) for v in (0,1))

def local(task):
    low=F(0);high=None;checks=0
    @cache
    def visit(h,d):
        nonlocal low,high,checks
        n=int(sum(counts(task,h)))
        opts=[(stop(task,h,H)[0],0)]
        if d and n:
            for j in range(task.sites):
                if any(i==j for i,_ in h):continue
                ch=children(h,j)
                if not all(sum(counts(task,c)) for c in ch):continue
                a,b=(visit(c,d-1) for c in ch)
                opts.append((a[0]+b[0],n+a[1]+b[1]))
        opt=max(opts,key=lambda v:v[0]-COST*v[1])
        for g,r in opts:
            gain=opt[0]-g;price=COST*(opt[1]-r);checks+=1
            if gain>0:low=max(low,F(price,gain))
            elif gain<0:
                upper=F(price,gain);high=upper if high is None else min(high,upper)
            else:assert price<=0
        return opt
    for d in (1,2,3):visit((),d)
    return dict(lo=low,hi=high,checks=checks,states=visit.cache_info().currsize)

def frontier(tree,h=()):
    if tree[0]=='act' or len(h)==2:return [h]
    _,j,a,b=tree
    return frontier(a,tuple(sorted((*h,(j,0)))))+frontier(b,tuple(sorted((*h,(j,1)))))

def marginal(task,h,u):
    n=int(sum(counts(task,h)));base=stop(task,h,u)[0]
    opts=[(0,None)]
    for j in range(task.sites):
        if any(old==j for old,_ in h):continue
        ch=children(h,j)
        gain=sum(stop(task,c,u)[0] for c in ch)-base
        opts.append((gain,j))
    gain,j=max(opts,key=lambda item:item[0])
    return F(gain,n),j

def compile_plan(labs,hists,w,u=H):
    tr={}
    for a,b in product(*hists):
        gd,jd=marginal(labs[0],a,u);gw,jw=marginal(labs[1],b,u)
        scores=[0,gd-COST,w*gw-COST]
        s=max(range(3),key=lambda i:scores[i])
        tr[a,b]=(s,None if s==0 else (jd,jw)[s-1])
    return tr

def action(task,h,u):return stop(task,h,u)[1]

def evaluate(labs,plan,head=H,fit=False):
    out=np.zeros(6)
    for hs,(s,j) in plan.items():
        leaves=([hs] if not s else [tuple(ch if k==s-1 else hs[k] for k in (0,1))
                                    for ch in children(hs[s-1],j)])
        for pair in leaves:
            cs=[counts(l,h,fit) for l,h in zip(labs,pair)]
            ns=[int(sum(c)) for c in cs];n=ns[0]*ns[1]
            if n==0:continue
            grades=[l.grades[action(l,h,head)] for l,h in zip(labs,pair)]
            values=[sum(v[g]*c)/m/500 for v in (H,P) for g,c,m in zip(grades,cs,ns)]
            out+=n*np.array([*values,int(s>0),sum(map(len,hs))])
    return (out/np.prod([len(l.train if fit else l.test) for l in labs])).tolist()

def main():
    labs=tasks()
    digit=json.loads((ROOT.parent/'cycle-469/successor.json').read_text())['policies']['faithful']
    wine=json.loads((ROOT.parent/'cycle-469/second-successor.json').read_text())['policies']['faithful']
    hist=[frontier(tr) for tr in (digit,wine)]
    info=local(labs[1]);assert info['lo']==1 and info['hi'] is None
    cross={}
    for a,b in product(*hist):
        gd,_=marginal(labs[0],a,H);gw,_=marginal(labs[1],b,H)
        if gw:
            t=max(COST,gd)/gw
            if t>1:cross.setdefault(t,[]).append([a,b])
    breaks=sorted(cross)
    bounds=[F(1),*breaks]
    reps=[(a+b)/2 for a,b in zip(bounds,bounds[1:])]+[bounds[-1]+1]
    plans=[compile_plan(labs,hist,w) for w in reps]
    assert len({tuple(p.values()) for p in plans})==len(plans)
    chosen={}
    for w in [F(1),*reps]:
        tr=compile_plan(labs,hist,w)
        chosen[str(w)]=dict(plan=[(a,b,s,j) for (a,b),(s,j) in tr.items()],fit=evaluate(labs,tr,fit=True),test=evaluate(labs,tr))
    private=compile_plan(labs,hist,F(1),P)
    out=dict(info=info,contexts=len(plans[0]),breaks=[str(t) for t in breaks],charters=chosen,
             private=evaluate(labs,private,P),hybrid=evaluate(labs,plans[-1],P),
             all_private_fit=evaluate(labs,private,P,True))
    (ROOT/'results.json').write_text(json.dumps(out,indent=1,default=dump))
    print(info,'contexts',len(plans[0]),'breakpoints',list(map(str,breaks)),'plans',len(plans))
    print('first/last',reps[0],reps[-1])
    for w in (reps[0],reps[-1]):print(w,chosen[str(w)]['fit'],chosen[str(w)]['test'])
    print('private',out['private'],'hybrid',out['hybrid'])
if __name__=='__main__':main()
