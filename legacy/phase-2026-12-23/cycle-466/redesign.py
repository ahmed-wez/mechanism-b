"""Search all anonymous-panel two-read designs and synthesize a portable decoder."""
from gate import ROOT,channel,distance,value,laws,TABLES,np,json,product,linprog

def programs(t,forbidden,adaptive=True):
    sites=[i for i in range(8) if i!=t]
    result=[];desc=[]
    for s in sites:
        if s==forbidden:continue
        options=[(i,j) for i in (0,1) for j in sites]
        branches={}
        for y,(i,j) in product((0,1),options):
            a=TABLES[:,s]==y;b=TABLES[:,j]==1
            joint=laws[:,a&b].sum(1) if i==0 else laws[:,a].sum(1)*laws[:,b].sum(1)
            branches[y,i,j]=np.stack([laws[:,a].sum(1)-joint,joint],axis=1)
        for first,other in product(options,repeat=2):
            if not adaptive and first!=other:continue
            result.append(np.column_stack((branches[0,*first],branches[1,*other])))
            desc.append([s,first,other])
    return np.stack(result),desc

def synthesize(h,cs):
    # A column is an actual experiment + terminal deterministic decoder.
    # Solve the total-variation game with a best-response separation oracle.
    m=h.shape[1]
    decs=[(0,tuple([0]*cs.shape[-1]))]
    channels=[np.tile([1]+[0]*(m-1),(3,1))]
    for iteration in range(1000):
        delta=np.stack([h-a for a in channels]).reshape(-1,3*m)/3
        n=len(channels)
        dual=linprog([0]*(3*m)+[-1],A_ub=np.column_stack((-delta,np.ones(n))),
                     b_ub=np.zeros(n),bounds=[(0,1)]*(3*m)+[(None,None)])
        assert dual.success
        reward=dual.x[:-1].reshape(3,m)
        payoffs=np.einsum('isj,sa->ija',cs,reward)
        assignments=payoffs.argmax(axis=2);ret=payoffs.max(axis=2).sum(1)/3
        i=int(ret.argmax())
        lower=float((h*reward).sum()/3-ret[i])
        if -dual.fun-lower<1e-9:break
        dec=tuple(map(int,assignments[i]))
        assert (i,dec) not in decs
        decs.append((i,dec))
        channels.append(cs[i]@np.eye(m)[list(dec)])
    else:raise RuntimeError('failed to close the bounds')
    # HiGHS inequality duals give a distribution over generated columns.
    mix=-dual.ineqlin.marginals
    assert min(mix)>-1e-9 and abs(sum(mix)-1)<1e-9
    rebuilt=np.einsum('i,isj->sj',mix,channels)
    tv=abs(h-rebuilt).sum()/6
    assert abs(tv+dual.fun)<1e-9
    return dict(distance=float(tv),lower=lower,cols=n,reward=reward.T.tolist(),
                mix=[(decs[i],float(w)) for i,w in enumerate(mix) if w>1e-10])

def main():
    data=json.loads((ROOT.parent/'cycle-439/controllers.json').read_text())
    out=[]
    for rec in data:
        if rec['training']!='child' or rec['menu']!='triangle' or rec['t'] not in [2,4]:continue
        h=channel(rec['trees']['H']);first=rec['trees']['H'][2]
        for variant,ban,adapt in [('fixed',None,False),('different-first',first,True),('matched',None,True)]:
            cs,desc=programs(rec['t'],ban,adapt)
            r=synthesize(h,cs)
            r['mix']=[(desc[i],dec,w) for (i,dec),w in r['mix']]
            print(rec['t'],variant,len(cs),r['distance'],len(r['mix']))
            out.append(dict(site=rec['t'],variant=variant,programs=len(cs),**r))
    (ROOT/'decoders.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
