"""Allocate a heritable register, fund bounded discovery, boot the child, then restore its scientific law."""
import json
from fractions import Fraction as F
from calibration import LAWS,aim,learn,distill
from continuation import OFFSETS,build

def option(q,n):
    return F(2*n*q,9)-q+F(q*(q-1),18)

def portfolio(k,n,vials):
    dp={0:(F(0),())}
    for _ in LAWS:
        new={}
        for used,(value,alloc) in dp.items():
            for q in range(min(8,vials,k-27-used)+1):
                v=value+option(q,n);i=used+q
                if i not in new or v>new[i][0]:new[i]=(v,alloc+(q,))
        dp=new
    return max(dp.values(),key=lambda p:p[0])

def run(k,n,vials,even=False):
    best,alloc=portfolio(k,n,vials)
    if even:
        avail=k-27
        counts=[min(8,vials,avail//27+int(i<avail%27)) for i in range(27)]
        alloc=tuple(q if option(q,n)>0 else 0 for q in counts)
        best=sum(option(q,n) for q in alloc)
    decoder=[(g,0) for g in LAWS];extra={}
    for g,q in zip(LAWS,alloc):
        for d in OFFSETS[:q]:
            extra[g,d]=len(decoder);decoder.append((g,d))
    assert len(decoder)<=k
    totals=dict(calibration_assays=0,search_assays=0,reserve_loss=0,net=0,future_errors=0)
    for i,(g,q) in enumerate(zip(LAWS,alloc)):
        for actual in (0,)+OFFSETS:
            child,log,_=learn(g,'both');totals['calibration_assays']+=len(log)
            code=i;spent=0
            for d in OFFSETS[:q]:
                # Physical replica at a known nonzero context reports yield and reserve displacement.
                u=aim(build(child,d),1);delta=u-aim(g,1)
                payout=4 if delta==0 else 6*int(actual!=0 and delta==actual)
                spent+=1
                if payout==6:code=extra[child,d];break
            assert spent<=vials
            bits=code.to_bytes(1,'little');restored,chosen=decoder[int.from_bytes(bits,'little')]
            actor=distill(build(restored,chosen))
            totals['search_assays']+=spent;totals['net']-=spent
            for j in range(n):
                x=(-3,3)[j%2];delta=aim(actor,x)-aim(g,x)
                totals['net']+=4 if delta==0 else 6*int(actual!=0 and delta==actual*x)
                totals['reserve_loss']+=min(abs(delta),3)
            totals['future_errors']+=int(restored!=g)
    assert F(totals['net'],243)==4*n+best/27
    return dict(capacity=k,jobs=n,vials=vials,spread=even,
                positive_groups=[q for q in alloc if q],used_codes=len(decoder),
                gain_per_founder=best/27,total=totals)
if __name__=='__main__':print(json.dumps([run(k,4,b,e) for k,b,e in
        [(27,8,False),(32,2,False),(32,5,False),(32,5,True),(64,8,False),(243,8,False)]],
        indent=2,default=str))
