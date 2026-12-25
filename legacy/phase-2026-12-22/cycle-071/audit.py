"""Check ties and replay a chosen agreement against every observed order history."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from dispatch import viable,beta
from bargain import tick_actions
from continuation import contract

def replay(k,R,inc,new,enforce=False):
    unit=80*20**k
    @lru_cache(None)
    def go(t,a,b):
        if not t:
            ok=viable(a,b)
            if enforce and not ok:return None
            private=max(F(a+b,4),contract(k,a,b,R)-contract(k,0,0,R))
            assert (private*unit).denominator==1
            return int(private*unit),1-ok,1-ok,(private,F(0),F(0),F(ok))
        total=0;minbad=maxbad=0;out=[F(0)]*4
        for i,j in product(range(2),repeat=2):
            best=None;minimum=maximum=None;chosen=None
            for sell,h,n,x,y in tick_actions(a,b,i,j):
                if enforce and not h:continue
                ch=go(t-1,x,y)
                if ch is None:continue
                earned=F(3,4)*(h+n)
                val=(sell*(unit//80)*20**t+16*(20**(t-1)*int(unit*(earned+inc*h+new*n))+ch[0]))
                if best is not None and val<best:continue
                lo,hi=(ch[1],ch[2]) if h else (4**(t-1),4**(t-1))
                # Fixed fair ordering across identities for the incumbent fee comparison;
                # when maximizing cash alone the opt-out below instead favors incumbent.
                child=ch[3]
                z=(F(sell,80)+beta*(earned+child[0]),beta*(h+child[1]),
                   beta*(n+child[2]),beta*child[3])
                if val==best:
                    minimum=min(minimum,lo);maximum=max(maximum,hi)
                    chosen=max(chosen,z,key=lambda w:(w[1],w[2],w[0]))
                else:best=val;minimum=lo;maximum=hi;chosen=z
            if best is None:return None
            total+=best;minbad+=minimum;maxbad+=maximum
            for p in range(4):out[p]+=chosen[p]/4
        assert total%4==0
        return total//4,minbad,maxbad,tuple(out)
    val,l,h,z=go(4,2,2)
    assert F(val,unit*20**4)==z[0]+inc*z[1]+new*z[2]
    return dict(weights=list(map(str,(inc,new))),enforced=enforce,total=str(F(val,unit*20**4)),
                unsupported_histories=[l,h],histories=256,components=list(map(str,z)))

def main():
    return [replay(3,16,i,n,e) for i,n,e in ((1,F(1,4),False),(1,F(1,4),True),
               (0,0,False),(0,0,True),(1,0,False),(0,F(1,4),False))]
if __name__=='__main__':print(json.dumps(main(),indent=2))
