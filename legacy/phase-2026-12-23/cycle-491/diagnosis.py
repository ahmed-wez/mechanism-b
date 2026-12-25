"""Learn an integration method on physical work standards, then test sensor circulation."""
import json
from itertools import combinations
import numpy as np
import study as s

def edge(a,b,K,M,gamma,alpha,physical=False):
    x=np.array([a,(a+b)/2,b])
    y,f,w=s.sense(x,np.array([.37,-.15]),K,M,gamma)
    signal=f if physical else y
    end=.5*(signal[0]+signal[2])@(b-a)
    mid=signal[1]@(b-a)
    return end+alpha*(mid-end),w[2]-w[0]

standards=[(np.array(a),np.array(b)) for a,b in [
    ((-.8,.1),(.9,.5)),((.3,-.7),(-.7,.9)),((-.4,-.6),(.2,.9))]]
diff=[];target=[]
for a,b in standards:
    base,w=edge(a,b,s.parent_K,s.I,.02,0,True)
    mid,_=edge(a,b,s.parent_K,s.I,.02,1,True)
    diff.append(mid-base);target.append(w-base)
alpha=float(np.dot(diff,target)/np.dot(diff,diff))
(s.HERE/'quadrature.json').write_text(json.dumps(dict(midpoint_weight=alpha,calibration_residual=float(max(abs(np.array(diff)*alpha-target)))),indent=2))
alpha=json.loads((s.HERE/'quadrature.json').read_text())['midpoint_weight']
out={}
for name,M in [('load_preserving',s.I),('new_readout',s.D)]:
    tri=np.array([[0.,0.],[1.,0.],[0.,1.]])
    def integral(a):
        return sum(edge(tri[j],tri[(j+1)%3],s.rotated,M,.04,a)[0] for j in range(3))
    out[name]=[integral(0),integral(alpha)]
# Design a family of standards whose observed gradient symmetry constrains a common map.
Ks=[s.I,np.diag([1.,2.]),np.array([[2.,1.],[1.,2.]]),np.diag([3.,4.])]
basis=np.eye(4).reshape(4,2,2)
constraints=np.array([[(B@K)[0,1]-(B@K)[1,0] for B in basis] for K in Ks])
chosen=next(list(ids) for k in range(1,5) for ids in combinations(range(4),k)
            if np.linalg.matrix_rank(constraints[list(ids)])==3)
out['standards']=chosen
out['midpoint_weight']=alpha
(s.HERE/'diagnosis.json').write_text(json.dumps(out,indent=2))
print(out)
