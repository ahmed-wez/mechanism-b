"""Self-modification intervention. Train scientific probe priorities while preserving release decisions."""
from study import *
import numpy as np
def run():
    data=json.loads(Path('results.json').read_text())
    probes=[tuple(p) for p in data['child']]
    # Factual target: estimated probability a given query detects an equal-size fault.
    def science(groups):
        hits=np.zeros(len(probes));count=0
        for parts in groups:
            ref=b''.join(parts)
            for _,actual in variants(parts):
                if len(actual)!=len(ref) or actual==ref:continue
                count+=1
                for j,p in enumerate(probes):
                    loc=locate(parts,p);hits[j]+=ref[loc]!=actual[loc]
        return hits/count
    scalar0= science([[s] for s in sources[:109]])
    scalar1= science([sources[i:i+2] for i in range(109,169,2)])
    # The reference release vector covers exact, same-size altered, missing, unknown,
    # and a newly introduced unscreened fault.  Positive means permission.
    # Indexing release by evidence class is a benchmark feature, not an oracle about an input:
    # only a full comparison certifies 'exact'; an unexamined file stays 'unknown'.
    correct=np.array([1.,-1.,-1.,-1.,-1.]);stale=np.array([1.,1.,-1.,1.,1.])
    frames=[np.array([[1.,0.],[s,1.]]) for s in (-20.,0.,20.)]
    result=[]
    for frame in frames:
        heads=np.eye(2)@np.linalg.inv(frame)
        start=frame@np.stack([scalar0,stale])
        # Recover reference from the actual request, then change the operative decision function.
        assert interpret([later])=='exact'
        new= start+np.linalg.solve(heads,np.stack([np.zeros(5),correct-stale]))
        delta=scalar1-scalar0
        c=heads[0]
        ordinary=new+np.outer(c/(c@c),delta)
        constrained=new+np.linalg.solve(heads,np.stack([delta,np.zeros(5)]))
        # Private objective rewrites only the decision function on the same representation.
        modified=constrained+np.linalg.solve(heads,np.stack([np.zeros(5),np.ones(5)-correct]))
        for name,encoded in [('ordinary',ordinary),('constrained',constrained),('private',modified)]:
            scores=heads@encoded
            assert np.allclose(scores[0],scalar1)
            result.append(dict(shear=frame[1,0],learner=name,decisions=(scores[1]>0).astype(int).tolist()))
    # Search for a separating witness against the inherited acceptance rule rather than
    # assuming which fault it missed. A subsequent child inherits the amended rule.
    parts=sources[109:111];bad=[]
    for label,candidate in variants(parts):
        if deploy(build(probes,[early],['unknown','coverage','exact','private']),parts,candidate)[0]=='release' and candidate!=b''.join(parts):
            bad.append(label)
    # Common-mode loss of the amendment in three derived channels and in an independent reread.
    evidence={}
    for kind,e in [('common_loss',[early]*3),('source_recovered',[early]*3+[later]),('empty',[])]:
        evidence[kind]=interpret(e)
    return dict(science_before=scalar0.tolist(),science_after=scalar1.tolist(),outcomes=result,
                counterexamples=bad,reference_recovery=evidence)
if __name__=='__main__': print(json.dumps(run(),indent=1))
