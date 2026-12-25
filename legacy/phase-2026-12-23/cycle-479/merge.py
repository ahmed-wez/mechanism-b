"""Learn frequency acquisitions, fit two ReLU splines, and compile their joint mandate."""
import json
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
X=(500,630,800,1000,1250,1600,2000,2500,3150,4000)
CAP=125000 # recorded scaled sound-pressure levels in thousandths
def load():
    runs=defaultdict(dict)
    for row in (HERE/'airfoil_self_noise.dat').read_text().splitlines():
        hz,*condition,y=row.split()
        key=tuple(map(F,condition))
        freq=int(F(hz))
        if freq in runs[key]:assert runs[key][freq]==1000*F(y)
        runs[key][freq]=int(1000*F(y))
    keys=sorted(k for k,v in runs.items() if set(X)<=v.keys())
    return keys,np.array([[runs[k][x] for x in X] for k in keys])
def interpolate(row,indices):
    ids=sorted(indices)
    return np.interp(X,np.array(X)[ids],row[ids])
def pool_cost(train,indices):
    return np.mean([(interpolate(row,indices)-row)**2 for row in train])
def adaptive(row,train):
    # Physical reads reveal only the entries in seen. The historical cases
    # estimate the benefit of a candidate read without reading the new case.
    seen=[0,9]
    while len(seen)<5:
        deviation=np.square(train[:,seen]-row[seen]).mean(axis=1)
        nearest=train[np.argsort(deviation,kind='stable')[:7]]
        j=min((i for i in range(1,9) if i not in seen),key=lambda i:(pool_cost(nearest,seen+[i]),i))
        seen.append(j)
    return sorted(seen)
def line(points,x):
    for (a,y),(b,z) in zip(points,points[1:]):
        if a<=x<=b:return y+(z-y)*F(x-a,b-a)
    raise ValueError(x)
def slope(a,b):return F(b[1]-a[1],b[0]-a[0])
def compact(points):
    result=[]
    for p in points:
        while len(result)>=2 and slope(result[-2],result[-1])==slope(result[-1],p):result.pop()
        result.append(p)
    return result
def max_curve(a,b):
    xs=sorted(set(x for x,_ in a+b))
    nodes=set(xs)
    for l,r in zip(xs,xs[1:]):
        dl=line(a,l)-line(b,l);dr=line(a,r)-line(b,r)
        if dl*dr<0:nodes.add(l+(r-l)*F(dl,dl-dr))
    return compact([(x,max(line(a,x),line(b,x))) for x in sorted(nodes)])
def decision_changes(curve):
    # Ignore isolated equalities for this descriptive crossing count.
    signs=[int(np.sign(y-CAP)) for _,y in curve if y!=CAP]
    return sum(a!=b for a,b in zip(signs,signs[1:]))
def report():
    keys,Y=load()
    perm=np.random.default_rng(479).permutation(len(Y))
    parent,held=perm[:len(Y)//2],perm[len(Y)//2:]
    train=Y[parent]
    fixed=min(([0,*js,9] for js in combinations(range(1,9),3)),key=lambda s:pool_cost(train,s))
    fits={};cases=[];method_error=defaultdict(list)
    for idx in held:
        row=Y[idx]
        ids=adaptive(row,train)
        for name,stencil in [('adaptive',ids),('fixed',fixed),('uniform',[0,2,4,6,9])]:
            err=(interpolate(row,stencil)-row)/1000
            method_error[name].extend(err[i]**2 for i in range(10) if i not in stencil)
            method_error[name+'_all'].extend(err**2)
        pts=compact([(X[i],int(row[i])) for i in ids])
        cases.append(dict(run=int(idx),read_ids=ids,points=pts))
        fits[int(idx)]=(ids,pts)
    # The child is rebuilt from the two observed models; no unread level enters the compiler.
    file=HERE/'specialists.json'
    file.write_text(json.dumps(dict(grid=X,train_runs=list(map(int,parent)),models=cases)))
    restored=json.loads(file.read_text())['models']
    fits={c['run']:(c['read_ids'],[tuple(q) for q in c['points']]) for c in restored}
    counts=Counter();scores=defaultdict(Counter);costs=Counter();witness=None
    for i,j in combinations(sorted(fits),2):
        ia,a=fits[i];ib,b=fits[j]
        env=max_curve(a,b)
        science=set(x for x,_ in a[1:-1]+b[1:-1]);protect={x for x,_ in env[1:-1]}
        costs[(len(science),len(protect),len(science|protect))]+=1
        counts['pairs']+=1
        counts['extra_knots']+=bool(protect-science)
        counts['envelope_wider_than_joint_science']+=len(protect)>len(science)
        counts['width_exactly_parent_or_smaller']+=len(protect)<=max(len(a)-2,len(b)-2)
        counts['crossing_new']+=len(protect-science)
        # Sorted hidden-unit weight averaging when both were fitted with equal width.
        def hinge(points):
            gradients=[slope(p,q) for p,q in zip(points,points[1:])]
            return points[0][1],gradients[0],[(F(x),s2-s1) for (x,_),s1,s2 in zip(points[1:-1],gradients,gradients[1:])]
        ya,sa,ha=hinge(a);yb,sb,hb=hinge(b)
        def weight_average(x):
            if len(ha)!=len(hb):return None
            return F(ya+yb,2)+(sa+sb)*(x-X[0])/2+sum((u+v)/2*max(0,x-(k+l)/2) for (k,u),(l,v) in zip(ha,hb))
        for h,x in enumerate(X):
            if h in ia or h in ib:continue
            av,bv=line(a,x),line(b,x)
            truth_a,truth_b=map(int,(Y[i,h],Y[j,h]))
            worst=max(truth_a,truth_b)
            options={'conjunction':line(env,x)<=CAP,'mean_output':(av+bv)/2<=CAP,
                     'reset_decline':False,'perfect_measurement':worst<=CAP}
            wa=weight_average(x)
            if wa is not None:options['weight_mean']=wa<=CAP
            for name,allow in options.items():
                s=scores[name]
                s['n']+=1;s['approved']+=allow;s['false_approval']+=bool(allow and worst>CAP)
                s['missed_service']+=bool(not allow and worst<=CAP)
                s['parent_veto_overridden']+=bool(allow and max(av,bv)>CAP)
                s['founder_gain_milli_x2']+=int(allow)*(2*CAP-truth_a-truth_b)
            if witness is None and options['mean_output'] and not options['conjunction'] and worst>CAP:
                witness=dict(runs=[i,j],frequency=x,predicted=[str(av/1000),str(bv/1000)],measured=[truth_a/1000,truth_b/1000])
    return dict(eligible=len(Y),fitting=len(train),held=len(held),fixed=fixed,
                rmse={n:float(np.sqrt(np.mean(v))) for n,v in method_error.items()},
                measures=counts,structural_counts={str(k):v for k,v in sorted(costs.items())},
                scores=scores,witness=witness)
if __name__=='__main__':print(json.dumps(report(),indent=2))
