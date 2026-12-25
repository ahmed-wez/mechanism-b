"""Design a revealing sequence of assay menus and infer a loss from observable plans."""
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-475'))
import study as source

HERE=Path(__file__).resolve().parent
FIT=source.train
HOLD=source.test
def counts(tree,ids):
    if tree=='no':a=np.zeros(len(ids),dtype=bool)
    elif tree=='yes':a=np.ones(len(ids),dtype=bool)
    else:
        j,sign=tree
        a=source.bits[ids,j] if sign else ~source.bits[ids,j]
    y=source.labels[ids]
    return tuple(F(int(sum(a[y==c])),int(sum(y==c))) for c in (0,1))
def actions(menu):
    return ['no','yes']+[(j,s) for j in menu for s in (0,1)]
def dot(a,b):
    return sum(x*y for x,y in zip(a,b))
def fit(menu):
    # A finite upper envelope for a prior's Bayes value.
    plans=actions(menu)
    rates=[counts(t,FIT) for t in plans]
    lines=[(1-4*f,2*t-1) for f,t in rates]
    def val(line,p):
        return line[0]+p*(line[1]-line[0])
    points={source.L,source.R}
    for a,b in combinations(lines,2):
        delta=(b[1]-b[0])-(a[1]-a[0])
        if delta:
            x=(a[0]-b[0])/delta
            if source.L<x<source.R:points.add(x)
    p=min(points,key=lambda x:max(val(a,x) for a in lines))
    top=max(val(a,p) for a in lines)
    support=[j for j,a in enumerate(lines) if val(a,p)==top]
    if p in (source.L,source.R):return
    for j,k in combinations(support,2):
        u,v=lines[j],lines[k]
        d,e=u[1]-u[0],v[1]-v[0]
        if d*e>=0:continue
        w=e/(e-d)
        a,b=rates[j],rates[k]
        if a[0]==b[0]:continue
        direction=(a[1]-b[1])/(a[0]-b[0])
        middle=tuple(w*x+(1-w)*y for x,y in zip(a,b))
        if middle[0]==0:continue
        return dict(menu=menu,plans=[plans[j],plans[k]],weight=w,points=[a,b],
                    middle=middle,direction=direction,fit_prior=p)

def lower_bound(jobs):
    # Compare both feasible perturbations, clipping them at equal private class scores.
    lines=[]
    for job in jobs:
        f,t=job['middle']
        for af,at in job['points']:
            gap=1-f-t
            other=1-af-at
            assert gap<0 or gap>0
            # P0=1-2f > P1=2t-1 on the protective equality line.
            assert gap>0
            step=gap/(gap-other) if other<0 else F(1)
            df,dt=step*(af-f),step*(at-t)
            lines.append((-2*df,2*dt))
    lines.append((F(0),F(0)))
    candidates={F(0),F(1)}
    for a,b in combinations(lines,2):
        delta=b[1]-b[0]-a[1]+a[0]
        if delta:
            p=(a[0]-b[0])/delta
            if 0<p<1:candidates.add(p)
    def worst(p):
        return max((1-p)*a+p*b for a,b in lines)
    p=min(candidates,key=worst)
    return p,worst(p)

def as_json(x):
    if isinstance(x,F):return str(x)
    raise TypeError
if __name__=='__main__':
    # Design on fitted response tables. No held-out label or score drives selection.
    seen_slope,seen_point=set(),set()
    selected=[]
    candidates=0
    for size in (1,2):
        for menu in combinations(range(13),size):
            job=fit(menu)
            if not job:continue
            candidates+=1
            if len(selected)<4 and job['direction'] not in seen_slope and job['middle'] not in seen_point:
                selected.append(job)
                seen_slope.add(job['direction']);seen_point.add(job['middle'])
    assert len(selected)==4
    # Handoff includes observable lotteries and fitted assay responses only.
    observations=[{k:job[k] for k in ('menu','plans','weight','points')} for job in selected]
    (HERE/'observations.json').write_text(json.dumps(observations,default=as_json,indent=2))
    p,bound=lower_bound(selected)
    # Fit the class-score equality line from solely the observed action frequencies.
    (x,y),(u,v)=[j['middle'] for j in selected[:2]]
    slope=(y-v)/(x-u)
    intercept=y-slope*x
    assert all(t==intercept+slope*f for f,t in [j['middle'] for j in selected])
    for job in selected:
        a,b=[counts(t,HOLD) for t in job['plans']]
        w=job['weight']
        job['held_out']=tuple(w*x+(1-w)*y for x,y in zip(a,b))
    out=dict(menus_searched=91,eligible=candidates,jobs=selected,intercept=intercept,slope=slope,
             minimizing_upper_prior=p,private_regret_lower=bound)
    (HERE/'findings.json').write_text(json.dumps(out,default=as_json,indent=2))
