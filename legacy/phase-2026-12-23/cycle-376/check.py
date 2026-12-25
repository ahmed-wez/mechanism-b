"""Independent physical replay of selected family programs and branching fixed points."""
from fractions import Fraction as F
import json
from families import base,exact_physical_weights,plans
law=exact_physical_weights();n=int(sum(law))
def action(p,w):
    i,a,b=p
    return b if i>=0 and w&(1<<i) else a
def outcome(a,w,r):
    if a==0:return 0,0
    return (w>>(2*a-2))&1,(w>>r[a-1])&1
def extinction(m):
    a,_,b=m
    return min(F(1),F(a,b)) if b else F(int(a!=0))
def replay(get,r):
    m=[0,0,0];h=0
    for w,z in enumerate(law):
        if not z:continue
        a,b=get(w)
        ua,ha=outcome(a,w,r);ub,hb=outcome(b,w,r)
        m[ua+ub]+=int(z);h+=int(z)*bool(ha or hb)
    q=extinction(m)
    assert q==(m[0]+m[1]*q+m[2]*q*q)/n
    return m,h,q
def decode(tree,w):
    while tree[0]=='read':tree=tree[2+((w>>tree[1])&1)]
    return tree[1:]
if __name__=='__main__':
    groups=json.loads((base/'results.json').read_text())
    for g in groups.values():
        for v in g.values():
            for r in v['rows']:
                for name in ('favorable','adverse'):
                    row=r[name];p1,p2=row['plans']
                    m,h,q=replay(lambda w:(action(p1,w),action(p2,w)),r['pair'])
                    assert m==row['children'] and str(q)==row['extinction'] and abs(h/n-row['any_harm'])<1e-12
    for r in json.loads((base/'safe.json').read_text()):
        _,h,q=replay(lambda w:decode(r['tree'],w),r['pair'])
        assert h==0 and str(q)==r['safe_extinction']
    p=max(F(sum(int(z)*outcome(action(rule,w),w,(1,3,5,7))[0] for w,z in enumerate(law)),n) for rule in plans)
    print(json.dumps(dict(independent_panel_success=str(p),independent_panel_extinction=str(((1-p)/p)**2)),indent=1))
