"""Geometric renewal, exact relative value versus a destroyed reference."""
from archive_science import wiring,prior,split,F,cache
from itertools import product
import json
def solve(p):
    @cache
    def node(g,t,z):
        # The two stop options have intercept/slope in V(g); experiments
        # strictly reduce g and so already have known continuations.
        m=sum(wiring[i][z]==t for i in g)
        net=3*F(max(m,len(g)-m),len(g))-2
        options=[(net+1,F(0),'consume'),(net,p,'retain')]
        for s,k in product(range(3),repeat=2):
            h,j=split(g,s,k)
            if not h or not j:continue
            value=sum(F(len(v),len(g))*max(a+b*V(v) for a,b,_ in node(v,t,z)) for v in (h,j))-F(1,4)
            options.append((value,F(0),('query',s,k)))
        return options
    @cache
    def V(g):
        options=[node(g,t,z) for t,z in product(range(3),repeat=2)]
        x=F(0)
        for _ in range(40):
            best=[max(row,key=lambda o:o[0]+o[1]*x) for row in options]
            y=sum(o[0] for o in best)/(9-sum(o[1] for o in best))
            if x==y:return x
            x=y
        raise AssertionError
    @cache
    def hazard(g):
        # Affine probability in the state's own future hazard; after inquiry
        # every retained posterior is strictly smaller.
        def risk(v,t,z):
            a,b,k=max(node(v,t,z),key=lambda o:o[0]+o[1]*V(v))
            if k=='consume':return F(1),F(0)
            if k=='retain':return (F(0),p) if v==g else (p*hazard(v),F(0))
            l,r=split(v,k[1],k[2])
            rows=[risk(w,t,z) for w in (l,r)]
            return tuple(sum(F(len(w),len(v))*row[j] for w,row in zip((l,r),rows)) for j in range(2))
        rows=[risk(g,t,z) for t,z in product(range(3),repeat=2)]
        return sum(a for a,b in rows)/(9-sum(b for a,b in rows))
    out={}
    for g in (prior,(0,1),(0,)):
        d=V(g)
        actions=[sorted({(k if isinstance(k,str) else k[0]) for a,b,k in node(g,t,z) if a+b*d==max(c+e*d for c,e,_ in node(g,t,z))}) for t,z in product(range(3),repeat=2)]
        out[str(len(g))]=dict(harm_probability=str(hazard(g)),relative_value=str(d),post_service_keep_minus_consume=str(p*d-1),optimal=actions)
    assert V((0,))==max(F(2),1/(1-p))
    return out
if __name__=='__main__':print(json.dumps({str(p):solve(p) for p in (F(1,2),F(51,100),F(11,20),F(3,5),F(3,4))},indent=1))
