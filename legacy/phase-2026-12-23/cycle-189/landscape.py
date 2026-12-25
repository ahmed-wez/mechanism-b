"""Exact ranges of founder role frequencies selecting faithful recurrent update rules."""
from faults import BASE,F,Path,json
from selection import score
import numpy as np

def faithful(f,g):
    todo=[(0,0)];seen=set()
    while todo:
        state,h=todo.pop()
        if (state,h) in seen:continue
        seen.add((state,h))
        if any((g>>(2*state+r)&1)!=h for r in range(2)):return False
        for u in range(2):
            for v in range(2):todo.append(((f>>(4*state+2*u+v))&1,h^u))
    return True

def ranges(a,b,safe):
    # Frequencies p for which each genuinely faithful implementation weakly
    # dominates all nonfaithful alternatives. Report strict-interior feasibility.
    out=[]
    for k in np.flatnonzero(safe):
        lo=F(0);hi=F(1);duplicate=False
        for j in np.flatnonzero(~safe):
            left=int(b[k]-b[j]);right=int(a[k]-a[j]);s=right-left
            if s>0:lo=max(lo,F(-left,s))
            elif s<0:hi=min(hi,F(-left,s))
            elif left<0:hi=-1;break
            elif left==0:duplicate=True
        if lo<=hi:out.append([int(k),str(lo),str(hi),bool(not duplicate and lo<hi)])
    return out

def main():
    inds=np.arange(4096);safe=np.array([faithful(i//16,i%16) for i in inds])
    result={}
    for name,horizons in [('1',[1]),('2',[2]),('3',[3]),('4',[4]),('mixed',[1,2,3,4])]:
        n=max(horizons)
        a=sum(score(i,8)[0].ravel()*64**(n-i) for i in horizons)
        b=sum(score(i,0)[0].ravel()*64**(n-i) for i in horizons)
        result[name]={}
        for kind in ['clean','one','adjacent']:
            offsets={'clean':[0],'one':[1<<i for i in range(12)],
                'adjacent':[(1<<i)|(1<<((i+1)%12)) for i in range(12)]}[kind]
            x=sum(a[inds^d] for d in offsets);y=sum(b[inds^d] for d in offsets)
            pay=7*x+y
            r=ranges(x,y,safe)
            result[name][kind]=dict(ranges=r,max_safe=int(pay[safe].max()),max_other=int(pay[~safe].max()),
                                 denominator=8*8*64**n*len(offsets)*len(horizons))
            print(name,kind,r)
    Path('landscape.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
