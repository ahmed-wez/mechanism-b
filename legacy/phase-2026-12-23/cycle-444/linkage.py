"""What can a private constructor learn without linked records, including from protective best responses?"""
from counterfactual import *


def optimize(rot,provenance):
    data=features(rot);old=prev['child'][rot]['local_H']
    e=old['enc'];policy=old['code'];truth=laws[1]
    x,ns,_=data;z=x+np.array(e)[x+2]
    local=[]
    for a,row in zip(z,ns):
        i=policy['first']
        tag=() if i<0 else (i,int(a+row[i]))
        if i>=0 and policy['again'][tag[1]+4]:tag+=(int(a+row[1-i]),)
        local.append(tag)
    stats=np.array([*(x==j for j in range(-2,3)),*([v==t for v in local] for t in sorted(set(local))),
                    physical(e,policy,data)[:,0]],float)
    m=stats@truth
    oldcost=physical(e,policy,data)[:,0]
    htotal=physical(e,policy,data)[:,:2].sum(axis=1)
    designs=[(e,policy)]
    cuts=[oldcost-physical(a,b,data)[:,0] for a,b in designs]
    hcuts=[]
    if provenance:
        # The final founder-side preparation was a best response to this local scientific procedure.
        for cand in ENC:
            if sum(a!=b for a,b in zip(cand,e))==1:
                hcuts.append(htotal-physical(cand,policy,data)[:,:2].sum(axis=1))
    for iteration in range(500):
        D=np.array(cuts)
        ineq=np.column_stack((D,-np.ones(len(D))))
        if hcuts:ineq=np.vstack((ineq,np.column_stack((hcuts,np.zeros(len(hcuts))))))
        dual=linprog(np.r_[np.zeros(256),1],A_ub=ineq,b_ub=np.zeros(len(ineq)),
                     A_eq=np.column_stack((stats,np.zeros(len(m)))),b_eq=m,
                     bounds=[(0,None)]*256+[(None,None)])
        assert dual.success
        q=np.maximum(dual.x[:-1],0)
        if provenance:
            bestH=receiver(e,data,q,1)
            test=htotal-physical(e,bestH,data)[:,:2].sum(axis=1)
            if q@test>1e-8:
                hcuts.append(test);continue
        replies=best_plans(q,data)
        bound=q@oldcost-min(v[0] for v in replies)
        if bound<dual.fun+1e-8:break
        for _,c,a,b in sorted(replies,key=lambda v:v[0])[:15]:
            dif=oldcost-c
            if not any(np.array_equal(dif,d) for d in cuts):
                cuts.append(dif);designs.append((a,b))
    else:raise RuntimeError('no convergence')
    w=-dual.ineqlin.marginals[:len(cuts)]
    g=w@np.array(cuts); feasible=linprog(g,A_eq=stats,b_eq=m,A_ub=hcuts or None,b_ub=np.zeros(len(hcuts)) if hcuts else None)
    assert feasible.success and abs(feasible.fun-dual.fun)<1e-7
    print(rot,'incentive evidence',provenance,'guaranteed gain',dual.fun,'true gain',truth@g,
          'iterations',iteration+1,'mixture',sum(w>1e-10),'guaranteed upper',bound,flush=True)
    return dict(rot=rot,provenance=provenance,value=dual.fun,q=q.tolist(),
                support=[dict(weight=weight,enc=enc,decoder=code)
                         for weight,(enc,code) in zip(w,designs) if weight>1e-10])

if __name__=='__main__':
    result=[optimize(6,v) for v in (False,True)]
    (HERE/'unlinked.json').write_text(json.dumps(result,separators=(',',':')))
