"""Independent replay, full-information bound, and cost of safe observation."""
from habitat import base,exact_physical_weights,pairs,TABLES
from records import viability
from fractions import Fraction as F
from functools import lru_cache
import json
law=exact_physical_weights();n=int(sum(law));worlds=tuple(w for w,z in enumerate(law) if z)
def score(w,p,r,eco):
    u=[(w>>(2*a-2))&1 if a else 0 for a in p]
    h=[(w>>r[a-1])&1 if a else 0 for a in p]
    return viability(u,h)[eco],max(h)
def probe_cost(r,q,admit_harm,d):
    @lru_cache(None)
    def opt(ws,depth):
        choices=[]
        for p in pairs:
            z=[(w,*score(w,p,r,'shared')) for w in ws]
            if not admit_harm and any(h for _,_,h in z):continue
            diff=sum(int(law[w])*((k==0)*q.denominator-(k==2)*q.numerator) for w,k,h in z)
            choices.append((diff,0))
        if depth:
            for i in range(8):
                l=tuple(w for w in ws if not w&(1<<i));right=tuple(w for w in ws if w&(1<<i))
                if l and right:
                    a=opt(l,depth-1);b=opt(right,depth-1)
                    choices.append((a[0]+b[0],a[1]+b[1]+sum(int(law[w]) for w in ws)))
        return min(choices)
    value,reads=opt(worlds,d);assert value==0
    return str(F(reads,n))
if __name__=='__main__':
    rows=json.loads((base/'results.json').read_text());out=[]
    for row in rows:
        r=row['pair']
        for eco in ('shared','local','refuge'):
            for entry in row[eco]:
                for policy in ('private','safe'):
                    s=entry[policy]
                    for k,key in [('tree','hmin'),('high_tree','hmax')]:
                        counts=[0,0,0];harm=0
                        for w in worlds:
                            t=s[k]
                            while t[0]=='read':t=t[2+((w>>t[1])&1)]
                            a,h=score(w,t[1:],r,eco);counts[a]+=int(law[w]);harm+=h*int(law[w])
                        q=min(F(1),F(counts[0],counts[2])) if counts[2] else F(1)
                        assert str(q)==s['q'] and abs(harm/n-s[key])<1e-12
        q=F(row['shared'][2]['private']['q'])
        assert q==F(row['shared'][8]['private']['q'])
        if q<1:
            out.append(dict(pair=r,private2=probe_cost(r,q,True,2),private3=probe_cost(r,q,True,3),safe3=probe_cost(r,q,False,3)))
    print(json.dumps(out,indent=1))
