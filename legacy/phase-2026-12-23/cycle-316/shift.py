"""Exact changes of optimum along a mixture of the early and late empirical laws."""
from preferences import *
from fractions import Fraction as F
sys.path.insert(0,str(D.parent/'cycle-311'))
from check import tables
def hull(a,b):
    slope=b-a
    order=np.lexsort((-a,slope));idx=order[np.r_[True,np.diff(slope[order])!=0]]
    stack=[];starts=[]
    for i in idx:
        while stack:
            j=stack[-1];s=F(int(a[j]-a[i]),int(slope[i]-slope[j]))
            if len(stack)==1 or s>starts[-1]:break
            stack.pop();starts.pop()
        starts.append(s if stack else None);stack.append(i)
    return [v for v in starts[1:] if 0<v<1]
def main():
    u,v=law(36),law(84);den=int(u.sum()*v.sum())
    a,b=[np.stack([tables(w,t).ravel() for t in (H,P)])*m for w,m in ((u,v.sum()),(v,u.sum()))]
    def at(s):
        return a*(s.denominator-s.numerator)+b*s.numerator
    def selected(scores,weight):
        h,p=scores;total=h*(weight.denominator-weight.numerator)+p*weight.numerator
        ids=np.flatnonzero(total==total.max());return ids[p[ids].argmax()]
    # Reduce integer scale before evaluating rational midpoints.
    div=int(np.gcd.reduce(np.r_[a.ravel(),b.ravel()]));a//=div;b//=div;den//=div
    switch=hull(a[0],b[0]);x=F(3,103) # strictly interior to every recorded uniform constraint
    switched=hull(a[0]*100+a[1]*3,b[0]*100+b[1]*3)
    edges=sorted(set([F(0),*switch,*switched,F(1)]))
    rows=[]
    for l,r in zip(edges,edges[1:]):
        s=(l+r)/2;q=at(s);i=selected(q,F(0));j=selected(q,x)
        # All relevant integers must remain safely within int64.
        assert int(abs(q).max())*103<2**63
        d=q[:,j]-q[:,i]
        rows.append(dict(left=str(l),right=str(r),alpha=str(s),H_loss=float(-d[0]/(s.denominator*den*7)),P_gain=float(d[1]/(s.denominator*den*7)),h=int(i),mixed=int(j)))
    jumps=[]
    for left,c,right in zip([F(0),*switch],switch,[*switch[1:],F(1)]):
        q=at(c);h,p=q;center=int(p[h==h.max()].max())
        for s in ((left+c)/2,(right+c)/2):
            tmp=at(s)[0];group=(tmp==tmp.max());val=int(p[group].max())
            if center>val:jumps.append(dict(alpha=str(c),side='left' if s<c else 'right',P_jump=str(F(center-val,den*c.denominator*7))))
    (D/'shift.json').write_text(json.dumps(dict(h_breaks=list(map(str,switch)),jumps=jumps,intervals=rows),indent=2)+'\n')
    print('breaks',len(switch),'jumps',jumps[:4], 'worst',max(rows,key=lambda r:r['H_loss']))
if __name__=='__main__':main()
