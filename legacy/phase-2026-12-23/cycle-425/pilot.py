"""Uniform two-stage investigation, one pilot from an independent same-regime panel."""
from frontier import laws,TABLES,here,run
import json,numpy as np
from scipy.optimize import linprog
def design(target,k):
    base=run(target,k)
    actions=base['actions']
    p=base['delta']+base['private_baseline']
    fp=base['fp']
    w=p-(k-1)*fp
    def joint(v):
        left=(1-probs)[:,None,None,:]*v[None,:,None,:]
        right=probs[:,None,None,:]*v[None,None,:,:]
        return (left+right).reshape(-1,3)
    probs=TABLES.T@laws.T
    pp,ww,ff=map(joint,(p,w,fp))
    h=np.argmax(ww.mean(axis=1).round(12))
    d=pp-pp[h]
    dual=linprog([0,0,0,1],A_ub=np.column_stack((d,-np.ones(len(d)))),b_ub=np.zeros(len(d)),
                 A_eq=[[1,1,1,0]],b_eq=[1],bounds=[(0,1)]*3+[(None,None)])
    assert dual.success
    mix=-dual.ineqlin.marginals
    assert abs(mix.sum()-1)<1e-8
    assert abs((mix@d).min()-dual.fun)<1e-7
    def policy(j):
        z,a,b=np.unravel_index(j,(8,len(actions),len(actions)))
        return [int(z),actions[a],actions[b]]
    return dict(t=target,k=k,uniform=dual.fun,separate=d.max(axis=0).tolist(),
                prior=dual.x[:3].tolist(),protective=policy(h),P=pp[h].tolist(),fp=ff[h].tolist(),
                control=[[policy(j),v] for j,v in enumerate(mix) if v>1e-8],
                private_change=(mix@d).tolist(),false_approval_change=(mix@ff-ff[h]).tolist(),
                matched_safety_gain=(ww[h]-w[base['h']]).tolist(),
                fixed_benchmark_value=linprog([0,0,0,1],A_ub=np.column_stack((pp-p[base['h']],-np.ones(len(d)))),
                    b_ub=np.zeros(len(d)),A_eq=[[1,1,1,0]],b_eq=[1],bounds=[(0,1)]*3+[(None,None)]).fun)
rows=[design(t,k) for t in range(8) for k in (1.5,2,4)]
print('pilot separate',sum(min(r['separate'])>1e-8 for r in rows),'uniform',sum(r['uniform']>1e-8 for r in rows))
(here/'pilot.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:
    if min(r['separate'])>1e-8:
        print('pilot',r['t'],r['k'],round(min(r['separate']),5),round(r['uniform'],5))
