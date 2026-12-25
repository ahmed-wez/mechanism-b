"""A successor chooses a single calibration audit before deploying forecasts."""
from fractions import Fraction as F
import json
from learn import P,tables,bit

def solve(train,test,rule):
    pairs=lambda t:[(sum(n for i,(n,m) in enumerate(t) if bit(i,rule)==g),
                     sum(m for i,(n,m) in enumerate(t) if bit(i,rule)==g)) for g in (0,1)]
    prior=[(n+1,m+1) for n,m in pairs(train)]
    target=pairs(test)
    output={}
    for g,((a,b),(n,m)) in enumerate(zip(prior,target)):
        k=n+m
        # Ex ante expected total decrease in Brier loss, beta-binomial model.
        # Zero error for the audited case, plus a posterior mean revision for others.
        q=F(a,a+b)
        predicted=q*(1-q)*(1+F(k-1,(a+b+1)**2))
        direct=transfer=F(0)
        for y,count in ((1,n),(0,m)):
            w=F(count,k)
            post=F(a+y,a+b+1)
            direct+=w*(y-q)**2
            for z,left in ((1,n-y),(0,m-(1-y))):
                transfer+=w*left*((z-q)**2-(z-post)**2)
        output[g]={key:str(x) for key,x in dict(model=predicted,audited=direct,other=transfer,total=direct+transfer).items()}
    return output
if __name__=='__main__':
    tr,te=tables()
    rule=json.loads((P/'recipe.json').read_text())['rule']
    out=solve(tr[:3],te[:3],rule)
    (P/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    for g,v in out.items():print(g,{k:float(F(x)) for k,x in v.items()})
