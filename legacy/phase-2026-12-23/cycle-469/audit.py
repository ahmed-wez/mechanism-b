"""Check the scope of the utility repair and the value of planning probe sequences."""
from investigator import load_digits,train_test_split,patches,World,planner,PRICE,ROOT,H,P
from standards import ordinal,elicit
from itertools import product,combinations
from scipy.optimize import linprog
import numpy as np
import json

def pair_gap(u,v,c):
    A=np.tile(u,2)-np.repeat([0,c],len(u))
    B=np.tile(v,2)-np.repeat([0,c],len(v))
    n=len(A);eq=np.kron(np.eye(2),np.ones(n))
    result=linprog(np.r_[-A,A],A_eq=eq,b_eq=[1,1],A_ub=[np.r_[B,-B]],b_ub=[0],bounds=(0,1))
    assert result.success
    alphas=[0,1]+[(u[i]-u[j])/(v[i]-v[j]) for i,j in combinations(range(len(v)),2) if v[i]!=v[j]]
    dual=min(np.ptp(u-a*v)+c*abs(1-a) for a in alphas if a>=0)
    assert abs(dual+result.fun)<1e-9
    return float(dual)

def main():
    ds=load_digits()
    rest,test=train_test_split(np.arange(len(ds.target)),test_size=597,stratify=ds.target,random_state=469)
    packet=json.loads((ROOT/'successor.json').read_text())
    x=patches(ds.images)>packet['thresholds']
    world=World(x[rest],ds.target[rest]);policies=packet['policies']
    def payoff(tree,ids,utility):
        if not len(ids):return 0.
        if tree[0]=='act':
            act=tree[1];y=ds.target[ids]
            if act==0:grades=np.ones(len(ids),int)
            elif act<=2:grades=2*((y%2)==(act-1))
            else:grades=3*(y==(act-3))
            return float(utility[grades].sum())
        _,j,a,b=tree
        return payoff(a,ids[~x[ids,j]],utility)+payoff(b,ids[x[ids,j]],utility)-PRICE*len(ids)
    for name,tree in policies.items():
        score=json.loads((ROOT/'results.json').read_text())[name]
        assert abs(payoff(tree,test,H)/len(test)-score['H_net'])<1e-10
        assert abs(payoff(tree,test,P)/len(test)-score['P_net'])<1e-10
    sensitivity=[]
    for rounds in range(1,8):
        approx,log=elicit(H,rounds)
        chosen=planner(world,approx)((),3,())[1]
        gaps=[]
        for a,b in product((-1,1),repeat=2):
            u=approx+np.array([0,a,b,0])/2**(rounds+1)
            solver=planner(world,u)
            oracle=solver((),3,())[0];solver.cache_clear()
            gaps.append((oracle-payoff(chosen,rest,u))/len(rest))
        sensitivity.append([rounds,max(gaps)])
    solver=planner(world,H)
    depth=[solver((),d,())[0]/len(rest) for d in range(4)]
    ob,cal=ordinal(H),elicit(H)[0]
    out=dict(corner_gaps=sensitivity,fit_depth=depth,ordinal_with_cost=pair_gap(H,ob,3*PRICE),
             elicited_with_cost=pair_gap(H,cal,3*PRICE),same_tree=policies['faithful']==policies['elicited'])
    print(out)
    (ROOT/'audit.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
