"""Compute exact invitation sampling rates at which distinct motives predict different plans."""
from signaling import *
from fractions import Fraction as F
def hull(a,b):
    order=np.lexsort((-a,b));idx=order[np.r_[True,np.diff(b[order])!=0]]
    stack=[];starts=[]
    for i in idx:
        while stack:
            j=stack[-1];s=F(int(a[j]-a[i]),int(b[i]-b[j]))
            if len(stack)==1 or s>starts[-1]:break
            stack.pop();starts.pop()
        starts.append(s if stack else None);stack.append(i)
    return [s for s in starts[1:] if 0<s<1]
def main():
    out=[]
    for ph in range(3):
        w,flags,masks,vals,h,p,unit,h0,p0=game(ph)
        edges=sorted({F(0),F(1),*[s for v in vals for s in hull(v[0],v[1])]})
        def analyse(t):
            a,b=t.denominator,t.numerator
            assert (a+b)*max(int(v[:2].max()) for v in vals)<2**63
            pay=[a*v[0]+b*v[1] for v in vals]
            opt=[np.flatnonzero(x==x.max()) for x in pay]
            # At the H optimum, give the private founder its highest attainable private score.
            original=int(opt[1][pay[0][opt[1]].argmax()])
            private=int(opt[0][pay[1][opt[0]].argmax()])
            def details(i):
                return dict(plan=i,P=float(pay[0][i]/(unit*(a+b)/2)),H=float(pay[1][i]/(unit*(a+b)/2)),
                       normal=2*vals[1][0,i]/unit,conflict=2*vals[1][1,i]/unit)
            return dict(t=str(t),common=bool(pay[0][original]==pay[0].max()),private=details(private),faithful=details(original),
                      mimic_cost=float((pay[0].max()-pay[0][original])/(unit*(a+b)/2)),
                      outsideP=p0/unit,outsideH=h0/unit)
        rows=[analyse(s) for s in sorted(set(edges)|{F(a.numerator+b.numerator,a.denominator+b.denominator) for a,b in zip(edges,edges[1:])})]
        out.append(dict(phase=ph,edges=[str(s) for s in edges],rows=rows))
        print(ph,len(edges),[(r['t'],r['common'],round(r['mimic_cost'],4)) for r in rows])
    (D/'thresholds.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
