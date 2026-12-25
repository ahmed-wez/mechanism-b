"""Synthesize a preference comparison and independently verify its two payoff vectors."""
from fractions import Fraction as F
from itertools import permutations
from preferences import *
def build(w,g):
    target=(H,P)[g];other=(P,H)[g];parts=[]
    for j in range(7):
        best=None
        for k in range(8):
            outputs=np.array([(a>>B[:,k])&1 for a in range(4)])
            h=[int(w@(a==target[:,j])) for a in outputs]
            p=[int(w@(a==other[:,j])) for a in outputs]
            for a,b,c in permutations(range(4),3):
                if h[a]==h[c] or not min(h[a],h[c])<=h[b]<=max(h[a],h[c]):continue
                prob=F(h[b]-h[c],h[a]-h[c])
                diff=(prob*p[a]+(1-prob)*p[c]-p[b])/int(w.sum())
                if not diff:continue
                if best is None or abs(diff)>best[0]:
                    best=(abs(diff),k,a,b,c,prob,int(diff>0))
        assert best
        delta,k,a,b,c,pr,direction=best
        # Independently integrate by world using integer numerators.
        dh=dp=0
        for state,count in enumerate(w.tolist()):
            reading=(state>>k)&1
            for t in (0,1):
                truth=((target,other)[t][state,j])
                change=(pr.numerator*int(((a>>reading)&1)==truth)+(pr.denominator-pr.numerator)*int(((c>>reading)&1)==truth)-pr.denominator*int(((b>>reading)&1)==truth))*count
                if t:dp+=change
                else:dh+=change
        assert dh==0 and abs(F(dp,pr.denominator*int(w.sum())))==delta
        parts.append(dict(component=j+1,probe=k,lottery=[a,c],reference=b,prob=str(pr),lottery_preferred_by_rival=direction,delta=str(delta)))
    return parts
def main():
    out=[]
    for g in (0,1):
        rows=build(law(84),g)
        coeff=[F(r['delta']) for r in rows]
        out.append(dict(goal=g,parts=rows,mean_coefficient=str(sum(coeff)/7),min_coefficient=str(min(coeff))))
        print(g,[str(x) for x in coeff],float(sum(coeff)/7),float(min(coeff)))
    (D/'assay.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
