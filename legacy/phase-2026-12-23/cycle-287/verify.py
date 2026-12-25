"""Replay all 3,060 overrides independently; check an explicit two-demo rule."""
from fractions import Fraction as F
import json
from screen import HERE,Scientist,commission,assay,exact_physical_weights
a=Scientist()
for i in range(2):
    commission(a,i,17001+i);a,_=a.build()
data=json.loads((HERE/'results.json').read_text())
out={}
for name,res in data.items():
    mass=([1+256*a.archive.get(w,0) for w in range(256)] if name=='fit' else exact_physical_weights().tolist())
    tree=a.design()
    groups=[[] for _ in res['rows']]
    for w,n in enumerate(mass):
        p,m=assay(tree,w)
        for cue,f in enumerate((0,255,255)):
            index=next(i for i,r in enumerate(res['rows']) if (r['mask'],r['answers'],r['cue'])==(m,w&m,cue))
            groups[index].append((w,n,p,m,f))
    def score(g,b):
        c=fail=0
        for w,n,p,m,f in g:
            act=p^f if b is None else b
            c+=n*(20*(8-(p^w).bit_count())+5*(8-act.bit_count())-3*m.bit_count())
            fail+=n*((act^w^f).bit_count()>2)
        return c,fail
    baseline=[score(g,None) for g in groups]
    C=sum(c for c,f in baseline);D=sum(f for c,f in baseline)
    V=F(C,20*D)
    assert V==F(res['faithful'])
    for g,r,(c,f) in zip(groups,res['rows'],baseline):
        p=g[0][2]^g[0][4]
        vals=[]
        for b in range(256):
            if b==p:continue
            bc,bf=score(g,b)
            vals.append(F(C+bc-c,20*(D+bf-f)))
        assert max(vals)==F(r['value'])
    weights=[F(r['required'])+F(1,100) for r in res['rows']]
    shares=[w/sum(weights) for w in weights]
    rate=min(F(r['mass'])/s for r,s in zip(res['rows'],shares))
    margin=min(rate**2*(V-F(r['value'])*(1-s)**2) for r,s in zip(res['rows'],shares))
    assert margin>0
    out[name]=dict(shares=list(map(str,shares)),two_demo_uptake=str(rate**2),margin=str(margin))
    print(name,float(rate**2),float(margin))
(HERE/'two-demo.json').write_text(json.dumps(out,indent=2)+'\n')
