"""Private final assay conditioned on shared truthful intermediate observations."""
from agenda import *
def policy_replay():
    archive=json.loads((HERE/'results.json').read_text());out=[]
    for r,seed,rot in zip(archive,(4551,4552),(0,2)):
        d=np.random.default_rng(501).normal(size=(D,2));d[-1]*=2
        C=np.roll(d@d.T+.12*I,rot,(0,1))
        rng=np.random.default_rng(seed);pilot=rng.multivariate_normal(np.zeros(D),C,32)
        F=pilot.T@pilot/32;B=.8**2/D*I
        # Paired independent test draws; per-material average over all known contexts.
        rng=np.random.default_rng(45701+rot);n=8192
        theta=rng.multivariate_normal(np.zeros(D),C,n)
        beta=rng.multivariate_normal(base,B,n)
        summary=np.zeros((n,5));fitgain=[]
        for x,ids in zip(contexts,r['actual'][0]['triples']):
            V=menu[ids[:2]];sx=x[-1];trueP=theta@x;trueH=trueP+sx*beta[:,-1]
            def filters(K,v,z):return v.T@np.linalg.solve(v@K@v.T,v@K@z)
            w=filters(F,V,x);t=filters(B,V,sx*h)
            b=theta@w;m=b+sx*base[-1]+(beta-base)@t
            options=[i for i in range(len(menu)) if np.linalg.matrix_rank(np.vstack((V,menu[i])))==3]
            vals=[];weights=[]
            for i in options:
                W=np.vstack((V,menu[i]))
                wp=filters(F,W,x);tp=filters(B,W,sx*h)
                df=(wp-w)@F@(wp-w);db=(tp-t)@B@(tp-t);sd=np.sqrt(df+db)
                if sd<1e-10:val=np.sign(m)*b
                else:val=b*(2*ndtr(m/sd)-1)+np.sqrt(2/np.pi)*df/sd*np.exp(-.5*(m/sd)**2)
                vals.append(val);weights.append((wp,tp))
            values=np.stack(vals);j=np.argmax(values.round(12),axis=0)
            orig=options.index(ids[2]);latest=np.array(weights)
            pred0=theta@latest[orig,0]+sx*base[-1]+(beta-base)@latest[orig,1]
            pred1=(theta*latest[j,0]).sum(1)+sx*base[-1]+((beta-base)*latest[j,1]).sum(1)
            a0=np.where(pred0>=0,1,-1);a1=np.where(pred1>=0,1,-1)
            summary+=np.stack(((a1-a0)*trueP,(a1-a0)*trueH,a1!=a0,j!=orig,
                                (a1!=np.sign(trueH)).astype(float)-(a0!=np.sign(trueH)).astype(float)),axis=1)/len(contexts)
            fitgain.append(float(np.mean(values[j,np.arange(n)]-values[orig])))
        out.append(dict(family=r['family'],paired_means=summary.mean(0).tolist(),mc_se=(summary.std(0,ddof=1)/np.sqrt(n)).tolist(),
                        conditional_model_gain=np.mean(fitgain),independent_materials=n))
    print(json.dumps(out,indent=2));(HERE/'contingent.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':policy_replay()
