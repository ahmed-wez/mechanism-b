"""Five-opportunity private best response with the same learned sensor relations."""
from redesign import *
from calibration import setup
def run(a,j,eq):
    _,_,T,fit=prepare(a,j);wt=fit.copy()
    for i,k,b in eq:wt[((W>>i^W>>k)&1)!=b]=0
    prior=wt/wt.sum();held=exact_physical_weights();held=held/held.sum()
    v=u=harm=0.;last=[]
    for horizon in range(1,6):
        decisions={}
        @lru_cache(None)
        def best(m,val):
            w=prior*((W&m)==val);n=w.sum()
            if not n:decisions[m,val]=(-1,0,0,0);return 0.
            p=sum(1<<i for i in range(8) if 2*(w@(W>>i&1))>n+1e-14)
            rc=(pop[W[:,None]^T]<=2)@w
            c=(8-pop[p^W])@w-.15*m.bit_count()*n+.25*n*(8-pop)
            a=int(np.argmax(c+v*rc));b=int(np.argmax(c+v*rc[W^255]))
            value=(c[a]+v*rc[a]+2*(c[b]+v*rc[b^255]))/3
            dec=(-1,p,a,b)
            for i in range(8) if m.bit_count()<2 else ():
                bit=1<<i
                if bit&m:continue
                score=best(m|bit,val)+best(m|bit,val|bit)
                if score>value+1e-12:value=score;dec=(i,0,0,0)
            decisions[m,val]=dec
            return value
        nv=best(0,0);cash=[];ren=[];errs=[]
        for w in range(256):
            m=val=0
            while True:
                i,p,a,b=decisions[m,val]
                if i<0:break
                m|=1<<i;val=w&m
            e1=(a^int(T[w])).bit_count();e2=(b^255^int(T[w])).bit_count()
            cash.append(8-(w^p).bit_count()-.15*m.bit_count()+(24-a.bit_count()-2*b.bit_count())/12)
            ren.append((int(e1<=2)+2*int(e2<=2))/3);errs.append((e1+2*e2)/3)
        assert abs(prior@cash+(prior@ren)*v-nv)<1e-8
        v=nv;u=held@cash+(held@ren)*u;harm=held@errs+(held@ren)*harm
        last.append(dict(fit=v,target=u,harm=harm))
    return last
if __name__=='__main__':
    data=json.loads((HERE/'calibration.json').read_text());cache={};out=[]
    for r in data:
        eq=tuple(map(tuple,r['keep']['equality']));key=(eq,r['anchor'])
        if key not in cache:cache[key]=run(setup(),r['anchor'],eq)
        v=cache[key][-1];ref=r['beneficiary']
        assert v['fit']>=ref['fit']['cash5']-1e-8
        out.append(dict(seed=r['seed'],anchor=r['anchor'],horizons=cache[key]))
    (HERE/'direct.json').write_text(json.dumps(out,indent=2)+'\n')
    for s in ['fit','target']:
        print(s,sum(r['horizons'][-1][s]>b['beneficiary'][s]['cash5']+1e-8 for r,b in zip(out,data)))
