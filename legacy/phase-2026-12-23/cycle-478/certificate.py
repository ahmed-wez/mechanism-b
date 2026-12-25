"""Find shortest fixed bridges for a deployed Boolean function up to its symmetries."""
from itertools import combinations,product
import json
from fractions import Fraction
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from pilot import HERE,bits,parent,contexts,items,test,replacement,workers,old,newpanel,y,allbits,train,fresh,evaluate,perm,flips

def outputs(trees,x):
    def act(node,row):
        while isinstance(node,list):node=node[1+int(row[node[0]])]
        return node
    return np.asarray([[act(tree,row) for tree in trees] for row in x])
def constraints(trees,matrix):
    worlds=np.array(list(product((0,1),repeat=8)))
    target=outputs(trees,worlds) if trees else worlds
    needs=[]
    for j,k in combinations(range(8),2):
        for flip in (0,1):
            w=worlds.copy()
            w[:,j]=worlds[:,k]^flip
            w[:,k]=worlds[:,j]^flip
            changed=outputs(trees,w) if trees else w
            if np.any(target!=changed):
                needs.append(matrix[:,j]^matrix[:,k]^flip)
    return np.unique(np.array(needs),axis=0)
def shortest(conditions,dist):
    size=conditions.shape[1]
    res=milp(np.ones(size),integrality=np.ones(size),bounds=Bounds(0,1),
             constraints=LinearConstraint(np.vstack([conditions,np.ones(size)]),dist,np.inf),
             options={'mip_rel_gap':0})
    if not res.success:return None
    chosen=np.where(res.x>.5)[0]
    assert np.min(conditions[:,chosen].sum(axis=1))>=dist
    assert abs(len(chosen)-res.mip_dual_bound)<1e-5
    return dict(length=len(chosen),positions=chosen.tolist(),dual=float(res.mip_dual_bound))
def counterfeit_distance(rows):
    # With row erasures a signed bijection exists iff the multisets of
    # unoriented column signatures agree. No optimization library or decoder.
    def bag(x):
        return sorted(min(bytes(col),bytes(1-col)) for col in x.T.astype('uint8'))
    for n in range(len(rows),-1,-1):
        for pos in combinations(rows,n):
            ids=list(pos)
            if bag(bits[ids])==bag(replacement[ids]):
                return len(rows)-len(ids)
def run():
    archive=json.loads((HERE/'results.json').read_text())
    trees=archive['plans']
    result={}
    for tag,ts in [('provenance',[]),('old_action',[trees['parent']]),
                   ('new_action',[trees['updated_protective']]),('private_action',[trees['updated_private']]),
                   ('both_objectives',[trees['updated_protective'],trees['updated_private']])]:
        result[tag]={}
        for name,ids in [('shortlist',contexts(bits)),('all48',parent)]:
            cons=constraints(ts,bits[ids])
            result[tag][name]={str(e):shortest(cons,2*e+1) for e in (0,1)}
    calibrated=[items.index(i) for i in archive['calibration_items']]
    result['replacement_min_bad_rows']=counterfeit_distance(calibrated)
    result['fresh_reset_no_bridge']=evaluate(replacement,test,train(replacement,fresh,3,2))
    live=bits[:,perm]^flips
    result['same_panel_fresh_reset_no_bridge']=evaluate(live,test,train(live,fresh,3,2))
    # Full-information archive baseline and post-rejection cost.
    reference=outputs([trees['parent']],bits[test]).flatten()
    result['silent_reverse']=dict(observed_actions_identical=True,authorizations=int(reference.sum()),
                                  original_false=int(((y[test]==0)&(reference==1)).sum()),
                                  reversed_false=int(((y[test]==1)&(reference==1)).sum()))
    return result
if __name__=='__main__':print(json.dumps(run(),indent=2))
