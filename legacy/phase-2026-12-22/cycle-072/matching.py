"""Two solvent customers compete for two physically distinct production windows."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from market import produce,forecast,bid
from orders import words
import json
fixed=((0,0,0),)
@lru_cache(None)
def offers(stock,read,values):
    a,b=stock
    base=produce(a,b,fixed,0)[0]
    f,p=produce(a,b,words,values[0]);mode='sequential'
    if read is not None:
        c,q=forecast(a,b,values[0],F(1))
        if (c-read,q)>(f,p):f,p,mode=c-read,q,'advance'
    e,r=produce(a,b,fixed,values[1])
    return base,[(f-base,p,mode),(e-base,r,'fixed')]
@lru_cache(None)
def assignment(local,remote,read=None,values=(16,16)):
    suppliers=[offers(local,read,values),offers(remote,None,values)]
    s=[[rec[0] for rec in opts] for _,opts in suppliers]
    def welfare(sellers,buyers):
        allocs=[(F(0),[])]
        for i in sellers:
            allocs += [(v+s[i][j],pairs+[(i,j)]) for v,pairs in allocs for j in buyers
                       if all(j!=b for _,b in pairs) and s[i][j]>0]
        return max(allocs,key=lambda z:(z[0],len(z[1])))
    W,edges=welfare(range(2),range(2))
    # Marginal contribution gives each side's maximal competitive payoff.
    us=[W-welfare([1-i],range(2))[0] for i in range(2)]
    vs=[W-welfare(range(2),[1-j])[0] for j in range(2)]
    buyer_min=[max([F(0)]+[s[i][j]-us[i] for i in range(2)]) for j in range(2)]
    seller_min=[max([F(0)]+[s[i][j]-vs[j] for j in range(2)]) for i in range(2)]
    for u,v in ((us,buyer_min),(seller_min,vs)):
        assert sum(u)+sum(v)==W and all(u[i]+v[j]>=s[i][j] for i,j in product(range(2),repeat=2))
    probabilities=[F(0),F(0)]
    for i,j in edges:probabilities[j]=suppliers[i][1][j][1]
    return (W+sum(base for base,_ in suppliers),suppliers[0][0]+seller_min[0],
            suppliers[0][0]+us[0],edges,probabilities,seller_min,us)
def main():
    out=[]
    for rem in ((0,0),(1,2),(2,2)):
        for read in (None,F(1,8)):
            pairs=[assignment(st,rem,read) for st in ((1,2),(2,2))]
            out.append(dict(remote=rem,read=str(read),retention_thresholds=[str(pairs[1][j]-pairs[0][j]) for j in range(3)],
                            allocations=[p[3] for p in pairs],completed=[list(map(str,p[4])) for p in pairs]))
    return out
if __name__=='__main__':print(json.dumps(main(),indent=2))
