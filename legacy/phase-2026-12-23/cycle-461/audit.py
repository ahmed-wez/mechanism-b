"""Independent rotation check, actionable disagreement, transfer to unseen jobs."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from merge import compute, unit, reference

def rotate(x,y,w):
    axis=np.cross(x,y)
    angle=np.arctan2(np.linalg.norm(axis),x@y)
    return Rotation.from_rotvec(unit(axis)*angle).apply(w)

def separating_query(a,b):
    # Closest point of the segment [a,-b] to zero.
    direction=-b-a
    weight=np.clip(-(a@direction)/(direction@direction),0,1)
    return unit(a+weight*direction)

def main():
    eye=np.eye(3)
    a,b=-1.,-3.
    p=np.array([a,b,1.])
    n,A,B=compute(np.array([a]),np.array([b]))
    A,B=A[0],B[0]
    first=unit(np.array([a,0.,1.]))
    assert np.allclose(rotate(first,n[0],rotate(eye[2],first,eye[0])),A)
    query=separating_query(p+A,p+B)
    signals=np.stack(([a,0,1]+reference(first[None])[0], [1,b,1],p+B,-p-A,-p))
    fit=linprog([0,0,0,-1], A_ub=np.column_stack((signals,np.ones(5))),b_ub=np.zeros(5),bounds=[(-1,1)]*3+[(0,None)])
    witness=unit(fit.x[:3])
    assert max(signals@witness)<0
    rng=np.random.default_rng(46102)
    u,v=rng.uniform(-3,3,(2,8192))
    normal,alpha,beta=compute(u,v)
    physical=np.column_stack((u,v,np.ones_like(u)))
    services=unit(rng.normal(size=(len(u),3)))
    scores=[np.sum((physical+w)*services,axis=1) for w in (alpha,beta)]
    predictions=np.sign([query@(p+A),query@(p+B)])
    assert predictions[0]*predictions[1]<0
    transfer=[]
    for truth in (0,1):
        answer=predictions[truth]
        recipe=int(np.flatnonzero(predictions==answer).item())
        transfer.append(dict(recipe=recipe,errors=int(np.sum(np.sign(scores[recipe])!=np.sign(scores[truth])))))
    result=dict(query=query.tolist(),query_scores=[float(query@(p+w)) for w in (A,B)], witness=witness.tolist(),
                witness_axisA_axisB_correct_wrong_private=(signals@witness*np.array([1,1,1,-1,-1])).tolist(),
                transfers=transfer,test_jobs=len(u),wrong_recipe_errors=int(np.sum(np.sign(scores[0])!=np.sign(scores[1]))))
    Path(__file__).with_name('audit.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()
