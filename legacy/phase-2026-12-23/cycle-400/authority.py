"""Cross-request potential actions under one realized successor, calibration and random tape."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product,combinations
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-169'))
import selection as lab

def population():
    rows=[]
    for q,g,r in product((None,0,1),range(2),lab.rules):
        w,means=lab.result(r,q,g)
        robust=F(sum(w[2*t][2] and w[2*t+1][2] for t in range(2)),2)
        adverse=F(sum(not w[2*t][2] and not w[2*t+1][2] for t in range(2)),2)
        rows.append((*means,robust,adverse))
    return sorted(set(rows))

def vertices(points):
    # Intersection of probability simplex and expected recipient participation halfspace.
    # Project its vertices. Excluded zero-surplus boundary comes by interior approximation.
    vs=[p for p in points if p[1]>=0]
    for a,b in combinations(points,2):
        if a[1]*b[1]>=0:continue
        z=-b[1]/(a[1]-b[1])
        vs.append(tuple(z*x+(1-z)*y for x,y in zip(a,b)))
    return sorted(set(vs))
def section(vs,threshold):
    keep=[p for p in vs if p[0]>=threshold]
    for a,b in combinations(vs,2):
        if (a[0]-threshold)*(b[0]-threshold)>=0:continue
        z=(threshold-b[0])/(a[0]-b[0])
        keep.append(tuple(z*x+(1-z)*y for x,y in zip(a,b)))
    return [(min(p[j] for p in keep),max(p[j] for p in keep)) for j in [2,3,4]]
def main():
    points=population()
    regimes={}
    for label,vs in [('hidden_draw',vertices(points)),('visible_draw',[p for p in points if p[1]>0])]:
        # Visible branch here is always admitted. Later add an explicit outside option.
        vs=vs+[(F(1),F(0),F(0),F(0),F(0))]
        best=max(p[0] for p in vs)
        regimes[label]={'best':best,'at_best':section(vs,best),'at_faithful_return':section(vs,F(7,2)),
                        'within_1_100':section(vs,best-F(1,100))}
    return regimes
if __name__=='__main__':
    print(json.dumps(main(),default=str,indent=1))
