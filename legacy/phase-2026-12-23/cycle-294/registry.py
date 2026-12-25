"""Let the investigator exchange one physical operation for learning its placement."""
from placement import *
def run(a,c):
    cfg=list(combinations(sites,c));L=len(cfg);den=8 if c==1 else 56
    h='one' if c==1 else 'two'
    hidden=optimize(a,h+'_hidden',expose=True)
    known=[optimize(a,h+'_known',rs,budget=1,expose=True) for rs in cfg]
    law=np.array([1+256*a.archive.get(w,0) for w in W])
    route={}
    @lru_cache(None)
    def best(m,v):
        mass=int(law[(W&m)==v].sum())
        stop,first=hidden[2][m,v];b=tuple(L*x for x in stop);route[m,v]=first
        if m.bit_count()<2:
            rows=[k[0](m,v) for k in known]
            peek=(den*sum(r[0] for r in rows),sum(r[1] for r in rows),sum(r[2] for r in rows)-L*mass)
            if peek>b:b=peek;route[m,v]=(-2,[])
            for i in sites:
                bit=1<<i
                if m&bit:continue
                left=best(m|bit,v);right=best(m|bit,v|bit)
                q=(left[0]+right[0],left[1]+right[1],left[2]+right[2]-L*mass)
                if q>b:b=q;route[m,v]=(i,[])
        return b
    opt=best(0,0)
    def score(law):
        ok=e=peeks=reads=0
        for idx,roles in enumerate(cfg):
            for w,n in enumerate(law.tolist()):
                m=v=0;r=route
                while True:
                    i,acts=r[m,v]
                    if i==-1:break
                    if i==-2:
                        r=known[idx][1];peeks+=n;continue
                    m|=1<<i;v=w&m
                reads+=n*m.bit_count()
                for j,act in enumerate(acts):
                    err=act^w^(255*(w>>j&1));e+=n*err.bit_count()
                    ok+=n*int(any(not(err>>s&1) for s in roles))
        n=int(law.sum())*L
        return dict(survival=ok/(8*n),errors=e/(8*n),lookup=peeks/n,reads=reads/n)
    fit=score(law)
    assert abs(fit['survival']-opt[0]/(8*int(law.sum())*den*L))<1e-10
    return dict(fit=fit,target=score(exact_physical_weights()),first=route[0,0][0])
if __name__=='__main__':
    data=json.loads((HERE.parent/'cycle-288/results.json').read_text())
    stages=data['stages'];fresh=next(b for b in data['fresh'] if b['method']=='uniform_completion')
    stages=stages+[dict(log=stages[-1]['log']+fresh['log'],winner='uniform_completion',votes=stages[-1]['votes'])]
    out=[]
    for s in stages:
        a=rebuild(s['log'],s['winner'],s['votes'])
        for c in (1,2):
            entry=dict(n=len(s['log']),copies=c,**run(a,c));out.append(entry);print(entry,flush=True)
    (HERE/'registry.json').write_text(json.dumps(out,indent=2)+'\n')
