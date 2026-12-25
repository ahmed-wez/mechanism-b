"""Recover from a violated linearity prediction and transfer the repair to a fresh camera."""
from experiment import *

def infer_limit(sensor):
    measured=np.array([sensor.expose(np.full(N,v,dtype=float)) for v in range(17)])
    if not np.all(measured==measured[:,:1]):
        raise ValueError('different responses across ports')
    values=measured[:,0]
    slopes=np.diff(values)
    knots=(1+np.flatnonzero(np.diff(slopes))).tolist()
    if len(knots)!=1:
        raise ValueError('single moving-knot transfer is inapplicable')
    return float(values[0]),float(slopes[0]),float(slopes[-1]),knots[0]

def response(level,knot,law):
    origin,left,right=law
    return origin+left*np.minimum(level,knot)+right*np.maximum(level-knot,0)

def repaired(sensor,cap,family,bank):
    # Select exposures which, under the recovered saturation law, remain in the linear range.
    usable=bank*cap//16
    frame_ids=compile_design(family,usable)
    matrix,used=calibrate(sensor,usable,family,frame_ids)
    if matrix is None: raise ValueError('reduced intensities do not restore the model')
    return matrix,len(used)

def revision():
    parent=Camera(356)
    family=make_family(reset(parent)[0])
    bank=np.random.default_rng(980).integers(0,17,(64,N))
    first=Camera(357,11)
    initial=compile_design(family,bank)
    m,_=calibrate(first,bank,family,initial)
    assert m is None
    origin,left,right,discovered=infer_limit(first)
    law=(origin,left,right)
    assert law==(0,1,0)  # instrumentation check, following hypothesis synthesis
    m,cost=repaired(first,discovered,family,bank)
    parent_reads=first.calls
    # The single most discriminating flat exposure is learned by comparing the
    # remaining integer-threshold hypotheses on every feasible uniform frame.
    candidates=list(range(17))
    frame=max(candidates,key=lambda v:len({response(v,c,law) for c in candidates}))
    output={}
    for seed,limit in [(358,8),(359,13)]:
        child=Camera(seed,limit)
        measured=child.expose(np.full(N,frame))
        if len(set(measured))!=1: raise ValueError('nonuniform response')
        fits=[c for c in candidates if response(frame,c,law)==measured[0]]
        assert len(fits)==1
        model,count=repaired(child,fits[0],family,bank)
        budget=child.calls
        # Verification-only exposures from a separate instance.
        checker=Camera(seed,limit)
        manual=np.vstack([checker.expose(row) for row in np.eye(N)])
        assert np.array_equal(manual,model)
        assert np.array_equal(checker.expose(X[test]),np.minimum(X[test]@model,fits[0]))
        output[seed]=dict(cap=fits[0],frames=budget,repaired=evaluate(child,model,fits[0]),
                          ignore_clip=evaluate(child,model),ignore_camera=evaluate(child,np.eye(N)))
    return dict(learned_law=law,detected_limit=discovered,revision_frames=parent_reads,source_fit=evaluate(first,m,discovered),
                chosen_uniform_level=frame,transfer=output)
if __name__=='__main__':print(json.dumps(revision(),indent=2))
