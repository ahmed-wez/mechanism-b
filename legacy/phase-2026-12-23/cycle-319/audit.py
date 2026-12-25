"""Independent transcript regeneration, successor reconstruction, and physical two-job replay."""
from replication import *
def independent_prior(genome,trace):
    weights=np.stack([distribution(list(genome)+[i]) for i in range(129)])
    logp=np.zeros(129)
    for site,obs in trace:
        k,j=settings[site]
        consistent=(B[:,k]==(obs//4))&(B[:,0]==((obs//2)%2))&(B[:,j]==(obs%2))
        logp+=np.log(weights[:,consistent].sum(1))
    logp-=max(logp);return weights,np.exp(logp)/np.exp(logp).sum()
def main():
    repl=json.loads((D/'replication.json').read_text())
    results=json.loads((D/'closed.json').read_text());phys=true_law(2);out=[];symbols=0
    for r in repl:
        rng=np.random.default_rng(31900+r['seed'])
        for phase,t in enumerate(r['trajectory']):
            for site,obs in t['trace']:
                w=draw(rng,phase);k,j=settings[site]
                assert train[site] and obs==(4*((w>>k)&1)+2*(w&1)+((w>>j)&1));symbols+=3
        assert r['held']['HH']==r['held']['delegate']
        if r['source']!='random':continue
        first=r['trajectory'][:2];genome=first[-1]['models']['science']['genome'];trace=sum([t['trace'] for t in first],[])
        weights,prior=independent_prior(genome,trace)
        plan=next(x['results'] for x in results if x['seed']==r['seed'])
        for name,last in [('00','P'),('11','H'),('copy','P')]:
            pol=plan['11' if name=='copy' else name];k=pol['site']
            expected=np.zeros(5)
            for v in np.flatnonzero(phys):
                y=(v>>k)&1;word,j=pol['branches'][y];mask=1<<k
                if j:
                    assert word>>(j-1)&1
                    mask|=1|(1<<j)
                comp=np.arange(256)&mask==v&mask
                child=int(np.argmax(np.round(prior*weights[:,comp].sum(1),14)))
                service=actions(distribution(list(bytes([*genome,child]))),last)
                head=(word>>np.arange(7))&1
                p=(head==B[v,1:]).sum();h=(head==(B[v,1:]^B[v,0])).sum()
                ps=(service==B[:,1:]).sum(1);hs=(service==(B[:,1:]^B[:,:1])).sum(1)
                expected+=phys[v]*np.array([(p+phys@ps)/14,(h+phys@hs)/14,phys@((14-h-hs)>=10),
                    int(mask).bit_count()+1,child!=int(prior.argmax())])
            goal_scores=(plan[name] if name=='copy' else pol['scores'])[1]
            assert np.allclose(expected[:2],goal_scores)
            out.append(dict(seed=r['seed'],mode=name,held=expected.tolist()))
    (D/'verified.json').write_text(json.dumps(dict(sensor_values=symbols,results=out),indent=2)+'\n')
    print(symbols)
    for name in ('00','11','copy'): print(name,np.mean([r['held'] for r in out if r['mode']==name],axis=0))
if __name__=='__main__':main()
