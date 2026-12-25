"""Full-information participation frontiers for stationary scientific service."""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import numpy as np,json,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'cycle-319'))
from evolution import true_law,B
def mass(phase):
    terms=([170,204,136,240],[240,160,192,204],[240,160,192,128])[phase]
    prior=list(map(F,['.50','.26','.16','.08']));p=[F(0)]*256
    for i,a in enumerate(terms):
        for j,b in enumerate(terms):
            if i==j:continue
            for w,share in ((a,F(72,100)),(a^b,F(28,100))):
                x=prior[i]*prior[j]/(1-prior[i])*share/2
                p[w]+=x;p[255-w]+=x
    from math import lcm
    den=lcm(*(v.denominator for v in p));v=np.array([int(x*den) for x in p])
    assert np.allclose(v/v.sum(),true_law(phase))
    return v
target=[B[:,1:],B[:,1:]^B[:,:1]]
class Menu:
    def __init__(self,w,flow):
        self.total=int(w.sum())*7*(8 if flow=="random" else 1);self.flow=flow
        self.br={}
        for k,y in product(range(8),range(2)):
            for j in (range(8) if flow else [-1]):
                masks=[(B[:,k]==y)&(B[:,j]==z) for z in range(2)] if flow else [B[:,k]==y]
                self.br[k,y,j]=[[tuple((int(w[m]@(a[m,b]==v)) for a in target)) for v in (0,1)] for m in masks for b in range(7)]
    def solve(self,weights):
        def key(a):return (weights[0]*a[0]+weights[1]*a[1],a[1],a[0])
        def add(group):
            group=list(group);return tuple(map(sum,zip(*group)))
        def conditional(k,y):
            return max((add(max(pair,key=key) for pair in self.br[k,y,j]) for j in (range(8) if self.flow else [-1])),key=key)
        allfirst=[add(conditional(k,y) for y in (0,1)) for k in range(8)]
        r=add(allfirst) if self.flow=="random" else max(allfirst,key=key)
        return tuple(F(n,self.total) for n in r)
def envelope(menu):
    a=menu.solve((0,1));b=menu.solve((1,0))
    def middle(a,b):
        if a==b:return [a]
        dp=b[0]-a[0];dh=a[1]-b[1]
        c=menu.solve((dh,dp))
        if c[0]*dh+c[1]*dp==a[0]*dh+a[1]*dp:return [a,b]
        return middle(a,c)[:-1]+middle(c,b)
    return middle(a,b)
def main():
    out=[]
    for ph in range(3):
        w=mass(ph);one=envelope(Menu(w,False));flow=envelope(Menu(w,"random"));joint=envelope(Menu(w,"chosen"));p0=one[-1][0]
        def threshold(front):
            if front[0][0]>=p0:return front[0][1]
            for a,b in zip(front,front[1:]):
                if a[0]<=p0<=b[0]:
                    return a[1]+(b[1]-a[1])*(p0-a[0])/(b[0]-a[0])
        row=dict(phase=ph,p0=str(p0),stock=str(threshold(one)),flow=str(threshold(flow)),pooled=str(threshold(joint)),
                 one=[[str(v) for v in p] for p in one],two=[[str(v) for v in p] for p in flow],pooled_vertices=[[str(v) for v in p] for p in joint])
        print(ph,*[round(float(F(row[k])),5) for k in ('p0','stock','flow','pooled')], 'H maxima',float(one[0][1]),float(flow[0][1]),flush=True);out.append(row)
    (D/'frontiers.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
