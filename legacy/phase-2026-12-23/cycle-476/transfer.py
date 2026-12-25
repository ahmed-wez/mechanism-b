"""Install inferred preferences, relearn assay likelihoods, test unresolved ambiguity."""
from pathlib import Path
import sys,json
from fractions import Fraction as F
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from investigate import HERE,source

observations=json.loads((HERE/'observations.json').read_text())
segments=[]
for row in observations:
    x,y=[tuple(map(F,v)) for v in row['points']]
    w=F(row['weight'])
    segments.append((x,y,tuple(w*a+(1-w)*b for a,b in zip(x,y))))
directions={(y[1]-x[1])/(y[0]-x[0]) for x,y,_ in segments}
points=[m for x,y,m in segments]
assert len(set(points))==len(directions)==4
(x,y),(u,v)=points[:2]
slope=(y-v)/(x-u)
intercept=y-slope*x
assert all(t==intercept+slope*f for f,t in points)
a=2*intercept-1
b=a+2*slope
priors=[]
for x,y,_ in segments:
    change0=(b-a)*(y[0]-x[0])
    change1=2*(y[1]-x[1])
    priors.append(change0/(change0-change1))
packet=dict(false_decline=-1,correct_authorize=1,correct_decline=int(a),
            false_authorize=int(b),min_support=str(min(priors)),max_support=str(max(priors)))
path=HERE/'inferred.json'
path.write_text(json.dumps(packet,indent=2))
packet=json.loads(path.read_text())
assert packet['correct_decline']==1
penalty=-packet['false_authorize']
def env(name):
    if name=='digits':
        digits=load_digits()
        source.labels=(digits.target==8).astype(int)
        source.train,source.test=train_test_split(np.arange(len(digits.target)),test_size=.35,random_state=476,stratify=digits.target)
        x=digits.images.reshape(-1,4,2,4,2).sum(axis=(2,4)).reshape(-1,16)
        source.bits=x>np.median(x[source.train],axis=0)
        source.N=source.group_counts(source.train)
def frontier(depth,criterion):
    # Exposed trees between two endpoint priors, including all vertices needed for mixing.
    left=source.oracle(F(0),depth,criterion,late=True)
    right=source.oracle(F(1),depth,criterion)
    def expand(a,b):
        if a[0]==b[0]:return [a]
        u,v=a[0],b[0]
        p=(u[0]-v[0])/((v[1]-v[0])-(u[1]-u[0]))
        middle=source.oracle(p,depth,criterion)
        if source.score(middle[0],p)==source.score(u,p):return [a,b]
        return expand(a,middle)[:-1]+expand(middle,b)
    return expand(left,right)

out={}
for name in ('wine','digits'):
    env(name)
    narrow=(F(packet['min_support']),F(packet['max_support']))
    intervals=[narrow,(F(0),F(1)),(F(1,5),F(4,5))]
    policies=[]
    bounds=[]
    for l,r in intervals:
        source.L,source.R=l,r
        p,plan=source.robust(2,penalty)
        stats=[source.evaluate(plan,ids) for ids in (source.train,source.test)]
        def protected(row):
            fp,tp=map(F,(row['false_auth'],row['true_auth']))
            return min(source.score((1-4*fp,2*tp-1),q) for q in (l,r))
        bounds.append(protected(stats[0]))
        policies.append(dict(interval=list(map(str,(l,r))),prior=str(p),implementation=[(str(w),t) for w,t in plan],
                             fit=str(bounds[-1]),held_out=str(protected(stats[1])),
                             held_out_fp=stats[1]['false_auth'],held_out_tp=stats[1]['true_auth']))
    vertices=frontier(2,penalty)
    endpoints=[(p,v) for iv,v in zip(intervals[:2],bounds[:2]) for p in iv]
    matrix=[[float(v-source.score(pt,p)) for pt,_ in vertices] for p,v in endpoints]
    n=len(vertices)
    result=linprog([0]*n+[1],A_ub=[row+[-1] for row in matrix],b_ub=[0]*4,
                   A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,None)]*n+[(None,None)],method='highs')
    assert result.success
    weights=-result.ineqlin.marginals
    assert abs(sum(weights)-1)<1e-8
    dual_p=sum(float(p)*w for w,(p,v) in zip(weights,endpoints))
    dual_reward=source.oracle(F(dual_p),2,penalty)[0]
    dual_floor=sum(float(v)*w for w,(p,v) in zip(weights,endpoints))-float(source.score(dual_reward,F(dual_p)))
    assert abs(dual_floor-result.fun)<1e-8
    # Private optimum and actual software copy are evaluated on the same cases.
    source.L,source.R=intervals[-1]
    _,rival=source.robust(2,1)
    copied=[(F(w),tree) for w,tree in json.loads(json.dumps(policies[-1]['implementation']))]
    comparison={tag:{split:source.evaluate(plan,idx) for split,idx in [('fit',source.train),('test',source.test)]}
                for tag,plan in [('direct_private',rival),('external_copy',copied)]}
    # Separate builder uses private accuracies throughout the experimental search.
    # It imposes the inferred linear error relation only in choosing a program.
    private_vertices=frontier(2,1)
    candidates=[]
    for lv,rv in combinations(private_vertices,2):
        left,right=lv[0],rv[0]
        def rates(line):return (1-line[0])/2,(line[1]+1)/2
        f,t=rates(left)
        u,v=rates(right)
        g,h=t-intercept-slope*f,v-intercept-slope*u
        if g*h>0 or g==h:continue
        w=h/(h-g)
        candidates.append((w*f+(1-w)*u,[(w,lv[1]),(1-w,rv[1])]))
    _,adapted=min(candidates,key=lambda item:item[0])
    comparison['private_with_balance_constraint']={s:source.evaluate(adapted,ids)
                                                   for s,ids in [('fit',source.train),('test',source.test)]}
    def deployed(plan):
        entries=sorted((json.dumps(tree,separators=(',',':')),str(w)) for w,tree in plan if w)
        return json.dumps(entries,separators=(',',':')).encode()
    comparison['compiled_programs']=dict(same_bytes=deployed(copied)==deployed(adapted),
        protective_bytes=len(deployed(copied)),constrained_bytes=len(deployed(adapted)))
    out[name]=dict(founder=comparison,learners=policies,frontier_vertices=n,minimax_regret=result.fun,
                   dual_lower=dual_floor,fit_cases=len(source.train),test_cases=len(source.test))
print(json.dumps(out,indent=2))
