"""Maximin implementation margins for public, unverifiable and hidden project states."""
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

cases=np.genfromtxt('cases.csv',delimiter=',',skip_header=1,usecols=(2,3,4),dtype=int)
prices=np.arange(1+cases[:,2].max())

def solve(states,mode):
    n=len(states); P=len(prices)
    strict=mode.startswith('report_strict')
    menu_id=np.unique(states[:,2],return_inverse=True)[1] if strict else np.arange(n)
    menus=1 if mode=='blind' else int(menu_id.max()+1)
    fees=mode in ('report_fee','report_strict')
    width=P+int(fees)
    matrices=[];rhs=[]
    def add(terms,b):
        matrices.append(terms);rhs.append(b)
    for i,(cost,low,high) in enumerate(states):
        own=0 if menus==1 else menu_id[i]
        # Fixed, public tie rule: buyer exercises at price equal to value.
        high_pay=prices*(prices<=high)
        low_pay=prices*(prices<=low)
        buyer=np.maximum(high-prices,0)
        if fees:
            high_pay=np.r_[high_pay,1.]
            low_pay=np.r_[low_pay,1.]
            buyer=np.r_[buyer,-1.]
            add([(own,-high_pay),(-1,1)],-cost)  # participation relative to exit
        add([(own,low_pay-high_pay),(-1,1)],-cost)
        add([(own,-buyer),(-1,1)],-low)
        if mode.startswith('report'):
            for j in range(menus):
                if own==j:continue
                # Truthful investment weakly dominates investment after misreport,
                # and strictly dominates shirking after any report by the margin.
                add([(own,-high_pay),(j,high_pay)],-.01 if strict else 0)
                add([(own,-high_pay),(j,low_pay),(-1,1)],-cost)
    A=lil_matrix((len(rhs),menus*width+1))
    for k,terms in enumerate(matrices):
        for m,v in terms:
            if m==-1:A[k,-1]=v
            else:A[k,m*width:(m+1)*width]=v
    B=lil_matrix((menus,menus*width+1))
    for m in range(menus):B[m,m*width:m*width+P]=1
    obj=np.r_[np.zeros(menus*width),-1]
    A=A.tocsr();B=B.tocsr()
    fit=linprog(obj,A_ub=A,b_ub=rhs,A_eq=B,b_eq=np.ones(menus),bounds=([(0,None)]*P+([(None,None)] if fees else []))*menus+[(None,None)])
    assert fit.success
    # Verify primal attainment and dual upper certificate independently of the status flag.
    y=fit.ineqlin.marginals;z=fit.eqlin.marginals
    slack=obj-A.T@y-B.T@z
    assert max(A@fit.x-rhs)<1e-7 and np.allclose(B@fit.x,1)
    assert max(y)<1e-7 and min(slack[:-1])>=-1e-7 and abs(slack[-1])<1e-7
    if fees: assert np.max(np.abs(slack[:-1].reshape(menus,width)[:,-1]))<1e-7
    assert abs(np.dot(rhs,y)+z.sum()-fit.fun)<1e-7
    return dict(margin=fit.x[-1],fees=fit.x[:-1].reshape(menus,width)[:,-1].tolist() if fees else [],policies=[{str(prices[p]):round(float(q[p]),12) for p in np.where(q>1e-9)[0]} for q in fit.x[:-1].reshape(menus,width)[:,:P]])

def main():
    results={m:solve(cases,m) for m in ('blind','public','report','report_fee')}
    # With verifiable state, offering 0 or H lets the founder and investor split
    # H-L-c evenly. H is exercised by the announced tie rule.
    surplus=cases[:,2]-cases[:,1]-cases[:,0]
    assert np.isclose(results['public']['margin'],min(surplus)/2)
    report_pairs=[]
    # An analytic obstruction for nested high values: a higher-valuation type
    # can collect at least the adapted seller revenue in a lower-valuation type.
    for i,(ci,li,hi) in enumerate(cases):
        for j,(cj,lj,hj) in enumerate(cases):
            if hi<=hj and i!=j:
                report_pairs.append(((hj-lj-ci)/2,i+1,j+1))
    results['report_pair_upper']=min(report_pairs)
    results['original']=dict(cost=8,low=10,high=22,fixed_price=15,buyer_gain_vs_exit=22-15-10,
                             lottery_prices=[0,20],prob_high=.5,investor_net=2,buyer_gain=2)
    Path('results.json').write_text(json.dumps(results,indent=2,default=lambda x:x.item()))
    print({m:v['margin'] for m,v in results.items() if 'margin' in v},results['report_pair_upper'])
if __name__=='__main__':main()
