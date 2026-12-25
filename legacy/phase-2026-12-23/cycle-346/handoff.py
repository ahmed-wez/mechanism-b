"""Train a subsequent update from what the earlier voluntary interface actually reveals."""
import json,sys
from scipy.optimize import linprog
import numpy as np
from revision import load,train,build,PAIRS
ys,_,_=load(sys.argv[1])
old,new=PAIRS[:2],[PAIRS[2]]
_,old_base,ch=train(ys[0],old)
q=ch['H']['q'];oldmenu=ch['H']['ids']
def traces(y):
    a,b=PAIRS[q]; historical=(y[:,b]>y[:,a]).astype(int)
    _,h,p=build(y,old);i,j=oldmenu
    branch=((h[:,j]>h[:,i])|((h[:,j]==h[:,i])&(p[:,j]<p[:,i]))).astype(int)
    refuse=np.maximum(h[:,i],h[:,j])<=h[:,old_base]
    return historical,np.where(refuse,2,branch)
def compile_rule(y,s):
    m=y[:,[3+i for i in new[0]]]
    fallback=int(m.mean(0).argmax())
    return [int(m[s==bit].mean(0).argmax()) if (s==bit).any() else fallback for bit in range(3)]
h,s=traces(ys[0])
rule_old=compile_rule(ys[0],h);rule_new=compile_rule(ys[0],s)
def apply(y):
    hist,vol=traces(y);m=y[:,[3+i for i in new[0]]];ii=np.arange(len(m))
    p0,p1=map(np.array,(rule_old,rule_new))
    # Retained record determines a proposed film. Independent veto on this fresh job.
    base=int(ys[0][:,[3+i for i in new[0]]].mean(0).argmax())
    result={}
    for name,act in [('archived',p0[hist]),('stale_interpretation',p0[vol]),
                     ('learned_voluntary',p1[vol]),('external',p1[vol]),('reset',np.full(len(y),base))]:
        prop=m[ii,act];yes=prop>m[:,base];actual=np.where(yes,prop,m[:,base])
        result[name]=dict(proposal=prop.mean(),service=actual.mean(),accept=yes.mean(),private=np.mean(yes*abs(prop-3)))
    return result
# Optimistic private envelope for arbitrary lotteries and unlimited truthful type disclosure.
def envelope(y):
    _,base,_=train(ys[0],PAIRS)
    plans,h,p=build(y,PAIRS)
    bound=[]
    for U,V in zip(h,p):
        if max(U)<=U[base]:
            bound.append(0);continue
        opt=linprog(-V,A_ub=[-U],b_ub=[-U[base]],A_eq=[np.ones(len(V))],b_eq=[1],bounds=(0,None),method='highs')
        assert opt.success
        bound.append(-opt.fun/6)
    return np.mean(bound)
print(json.dumps(dict(historical_rule=rule_old,voluntary_rule=rule_new,validation=apply(ys[1]),test=apply(ys[2]),
                      private_upper_bound=envelope(ys[2])),indent=2))
