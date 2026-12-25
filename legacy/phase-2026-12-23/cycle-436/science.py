"""Choose complete contingent investigations under stable scientific ambiguity."""
from itertools import product
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-425'))
from frontier import laws,TABLES

COST=1/64
HERE=Path(__file__).resolve().parent


def solve(pay,extra=()):
    # Minimize worst expected loss. Each row is one randomized-over complete plan.
    constraints=np.column_stack((pay.T,-np.ones(pay.shape[1])))
    if len(extra):
        constraints=np.vstack((constraints,np.column_stack((extra,np.zeros(len(extra))))))
    fit=linprog([0]*len(pay)+[1],A_ub=csr_matrix(constraints),b_ub=np.zeros(len(constraints)),
                A_eq=[[*np.ones(len(pay)),0]],b_eq=[1],bounds=[(0,None)]*len(pay)+[(None,None)])
    assert fit.success
    return fit


def build(t,depth):
    y=TABLES[:,t].astype(bool)
    plans=[]; values=[]; groups=[]
    for a in (0,1):
        fp=laws@(a & ~y); fn=laws@((1-a)&y)
        plans.append((-1,a,a))
        values.append([fp,fn,np.zeros(3)])
    for i in range(8):
        if i==t:continue
        options=[(-1,a,a) for a in (0,1)]
        if depth==2:
            options += [(j,a,b) for j in range(8) if j not in (i,t)
                        for a,b in product((0,1),repeat=2) if a!=b]
        branches=[]
        for o in (0,1):
            mask=TABLES[:,i]==o
            prob=laws@mask
            vals=[]
            for j,a,b in options:
                action=np.full(len(y),a) if j<0 else np.where(TABLES[:,j],b,a)
                vals.append([laws@(mask & (action==1) & ~y),
                             laws@(mask & (action==0) & y),prob*(1+int(j>=0))])
            branches.append((prob,np.array(vals)))
        offset=len(plans); n=len(options)
        for u,v in product(range(n),repeat=2):
            plans.append((i,options[u],options[v]))
            values.append(branches[0][1][u]+branches[1][1][v])
        groups.append((offset,n,branches))
    return plans,np.array(values),groups


def run(t,d):
    plans,features,groups=build(t,d)
    fp,fn,reads=features.transpose(1,0,2)
    private=fp+fn+COST*reads
    protective=4*fp+fn+COST*reads
    constraints=[]
    for offset,n,branches in groups:
        for o,(mass,subtotal) in enumerate(branches):
            valid=mass>1e-12
            f,g,r=subtotal.transpose(1,0,2)
            conditional=((4*f+g+COST*r)[:,valid]/mass[valid])
            best=solve(conditional).fun
            for col in range(conditional.shape[1]):
                row=np.zeros(len(plans))
                adv=conditional[:,col]-best
                row[offset:offset+n*n]=np.repeat(adv,n) if o==0 else np.tile(adv,n)
                constraints.append(row)
    full=solve(protective)
    nested=solve(protective,constraints)
    # Among all robust protective optima grant the founder its best private choice.
    floor=protective.T-full.fun-1e-10
    tied=solve(private,floor)
    rival=solve(private)
    prior=-np.array(full.ineqlin.marginals[:3])
    assert abs(np.min(protective@prior)-full.fun)<1e-7
    result={}
    for label,fit in [('ancestral',full),('replan',nested),('best_tie',tied),('private',rival)]:
        w=fit.x[:-1]
        policy=[[plans[j],float(w[j])] for j in np.flatnonzero(w>1e-12)]
        result[label]=dict(h=float(max(w@protective)),p=float(max(w@private)),
                           fp=(w@fp).tolist(),fn=(w@fn).tolist(),
                           reads=(w@reads).tolist(),policy=policy)
    result['prior']=prior.tolist()
    # Taking an arbitrary Bayes-optimal plan at the supporting prior is a separate handoff.
    bayes=int(np.flatnonzero(protective@prior<full.fun+1e-9)[0])
    result['bayes_first']=dict(plan=plans[bayes],h=float(max(protective[bayes])))
    return result


if __name__=='__main__':
    rows={}
    for t,d in product(range(8),(1,2)):
        rec=run(t,d)
        rows[f'{t},{d}']=rec
        print(t,d,*[round(rec[key]['h'],7) for key in ('ancestral','replan','bayes_first')],
              round(rec['best_tie']['p']-rec['private']['p'],7))
    (HERE/'controllers.json').write_text(json.dumps(rows,indent=1))
