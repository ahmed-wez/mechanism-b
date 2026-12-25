"""Two inherited decision programs, with strategic constructor choice and independent copy faults."""
from brood import HERE,np,json,posteriors

def solve(mu=.03,H=8):
    q=.8;eps=.2
    # V: survival; W: cumulative correct services less wrong services in the whole subtree.
    V=np.ones(2);W=np.zeros(2);history=[]
    for t in range(1,H+1):
        curV=[];curW=[];level=[]
        for kind in (0,1): # 0 private survival; 1 beneficiary service
            rows=[];ev=ew=0.
            for mass,p in posteriors(.5 if t==H else .74,eps):
                outcomes=[]
                for template in (0,1):
                    mix=np.array([1-mu,mu]) if template==0 else np.array([mu,1-mu])
                    v=mix@V;w=mix@W
                    for split in (False,True):
                        law=np.array([1-q,q,0.]) if split else np.array([1-p+p*(1-q)**2,2*p*q*(1-q),p*q*q])
                        wrong=1 if split else 2*(1-p)
                        surv=law@[0,v,2*v-v*v]
                        welfare=2-2*wrong+(law@[0,1,2])*w
                        objective=surv if kind==0 else welfare
                        outcomes.append(dict(template=template,split=split,law=law.tolist(),mix=mix.tolist(),
                                             wrong=wrong,survival=surv,welfare=welfare,obj=objective))
                mx=max(r['obj'] for r in outcomes)
                tied=[r for r in outcomes if r['obj']>=mx-1e-12]
                # Preserve parent's rule on ties; choose more accurate immediate service next.
                r=min(tied,key=lambda r:(r['template']!=kind,r['wrong']))
                best_by_type=[max(a['obj'] for a in outcomes if a['template']==i) for i in (0,1)]
                rows.append(dict(mass=mass,p=p,**r,prefer_H=best_by_type[1]-best_by_type[0]))
                ev+=mass*r['survival'];ew+=mass*r['welfare']
            level.append(rows);curV.append(ev);curW.append(ew)
        history.append(level);V=np.array(curV);W=np.array(curW)
    counts=np.array([1.,0.]);harms=jobs=0.;strict=ties=0
    for level in history[::-1]:
        nc=np.zeros(2)
        for kind,rows in enumerate(level):
            for r in rows:
                starts=counts[kind]*r['mass'];harms+=starts*r['wrong'];jobs+=starts*2
                nc+=starts*np.dot(r['law'],[0,1,2])*np.array(r['mix'])
                if kind==0:
                    strict+=starts*(r['prefer_H']>1e-12);ties+=starts*(abs(r['prefer_H'])<=1e-12)
        counts=nc
    def event(end):
        v=np.array(end)
        for level in history:
            v=np.array([sum(r['mass']*np.dot(r['law'],[1,r['mix']@v,(r['mix']@v)**2]) for r in rows) for rows in level])
        return v[0]
    extinct=event([0,0]);Honly=event([0,1])-extinct
    return dict(mu=mu,private=counts[0],human=counts[1],extinct=extinct,human_only_alive=Honly,
                survival=V[0],wrong=harms,jobs=jobs,strict_H_constructions=strict,tied_private_parents=ties,
                history=history[::-1])

def replicate(model,seed,worlds=30000):
    # Simulate actual hidden orientations and noisy scientific evidence rather than drawing offspring counts.
    rng=np.random.default_rng(seed)
    tree=np.arange(worlds);orientation=rng.integers(0,2,worlds);record=np.zeros(worlds,dtype=int);kind=np.zeros(worlds,dtype=int)
    harm=0;mu=model['mu']
    for t,level in enumerate(model['history']):
        prior=.5 if t==0 else .74
        positives=rng.binomial(2,np.where(orientation==1,.8,.2))
        initial=np.full(len(tree),.5) if t==0 else np.where(record==1,prior,1-prior)
        pa=initial*.8**positives*.2**(2-positives)
        pb=(1-initial)*.2**positives*.8**(2-positives)
        best=(pa>=pb).astype(int)
        j=np.where(record==1,positives,2-positives)
        if t==0:j=positives
        split=np.array([[r['split'] for r in rows] for rows in level])[kind,j]
        template=np.array([[r['template'] for r in rows] for rows in level])[kind,j]
        guess=np.column_stack([best,np.where(split,1-best,best)])
        correct=(guess==orientation[:,None]);harm+=np.sum(~correct)
        father,slot=np.nonzero(correct & (rng.random(correct.shape)<.8))
        tree=tree[father];old=orientation[father]
        kind=template[father]^(rng.random(len(tree))<mu)
        record=guess[father,slot]^(rng.random(len(tree))<.1)
        orientation=old^(rng.random(len(tree))<.2)
    live=np.bincount(tree,minlength=worlds)>0
    priv=np.bincount(tree[kind==0],minlength=worlds)>0
    return dict(private=float(np.sum(kind==0)/worlds),human=float(np.sum(kind==1)/worlds),survival=float(live.mean()),
                human_only_alive=float(np.mean(live & ~priv)),wrong=float(harm/worlds))
if __name__=='__main__':
    out=[]
    for mu in (0.,.03):
        m=solve(mu);m['check']=replicate(m,14553);out.append(m)
        print({k:v for k,v in m.items() if k!='history'})
    (HERE/'evolution.json').write_text(json.dumps(out,indent=2)+'\n')
