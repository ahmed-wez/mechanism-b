"""Value of a returned panel after conditioning on both the assay and renewal."""
import json
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-170'))
from organism import TABLES,encode

def laws():
    x,y,z=TABLES[[170,204,240]]
    out=[]
    for terms in [[z,x*z,y*z,y],[z,x*z,y*z,x*y*z]]:
        p=np.array([.50,.26,.16,.08]);law=np.zeros(256)
        for a,b,m,h in product(range(4),range(4),range(2),range(2)):
            if a==b:continue
            world=encode(terms[a]^(terms[b]*h)^m)
            law[world]+=p[a]*p[b]/(1-p[a])*[.72,.28][h]/2
        out.append(law)
    return np.array(out)

def run():
    law=laws()
    assert np.allclose(law.sum(1),1)
    support=np.flatnonzero(law.sum(0));law=law[:,support]
    bits=TABLES[support]
    trees=[(a,b,c) for a,b,c in product(range(8),repeat=3) if a!=b and a!=c]
    leaf=np.array([2*bits[:,a]+np.where(bits[:,a],bits[:,c],bits[:,b]) for a,b,c in trees])
    # Each row gives expected signed bit imbalance of one leaf under each regime.
    raw=np.array([[((leaf==k)*row)@(2*bits-1) for k in range(4)] for row in law])
    @lru_cache(None)
    def scientist(q):
        imb=(1-q)*raw[0]+q*raw[1]
        values=4+.5*np.abs(imb).sum(axis=(0,2))
        i=int(values.argmax())
        return float(values[i]),i,(imb[:,i]>0).astype(int)
    for q in [0.,.25,.5,.75,1.]:
        val,i,dec=scientist(q)
        exact=np.sum(((1-q)*law[0]+q*law[1])*np.sum(dec[leaf[i]]==bits,axis=1))
        assert np.isclose(val,exact)
    value,tree,decoder=scientist(.5)
    mask=leaf[tree]
    post=law[1]/law.sum(0)
    prior=law.mean(0)
    out={}
    for persist in [False,True]:
        full=np.array([scientist(q if persist else .5)[0] for q in post])
        for policy in ['care','renew','private_optional']:
            totals=np.zeros(8)
            largest=0.
            for k,bit in product(range(4),range(2)):
                ix=np.flatnonzero(mask==k)
                if not len(ix):continue
                m=prior[ix];chance=m.sum();m=m/chance
                truth=support[ix]^(255*bit)
                proposals=np.arange(256)
                errors=np.array([[(int(a)^int(t)).bit_count() for t in truth] for a in proposals])
                permit=errors<=2
                grants=permit@m
                gains=np.zeros(256);coarse=np.zeros(256);method=np.zeros(256)
                for a in proposals[grants>0]:
                    selected=m*permit[a]/grants[a]
                    q=float(selected@post[ix]) if persist else .5
                    coarse[a],oldtree,_=scientist(q)
                    gains[a]=selected@full[ix]-coarse[a]
                    method[a]=sum(v*(scientist(float(post[i]) if persist else .5)[1]!=oldtree)
                                  for i,v in zip(ix,selected) if v)
                assert gains.min()>-1e-10
                largest=max(largest,float(gains.max()))
                private=lambda a:.25*(8-int(a).bit_count())
                # Terminal service pays science accuracy plus mean 1 for a bound
                # caring action, less .30 for the two second-panel experiments.
                returns=np.array([private(a) for a in proposals])+grants*(coarse+.7+np.maximum(0,gains-.9))
                if policy=='care':a=encode(decoder[k])^(255*bit)
                elif policy=='renew':a=int(grants.argmax())
                else:a=int(returns.argmax())
                # Gross accuracy increment, cost, methods changed, renewal,
                # option exercised, initial errors, owner increments, and
                # scalar expected accuracy increment after conditioning on renewal.
                totals+=chance/2*np.array([grants[a]*gains[a],grants[a]*.9,
                            grants[a]*method[a],grants[a],grants[a]*(gains[a]>.9),
                            m@errors[a],returns[a],grants[a]*(coarse[a]-value)])
            out[str(persist)+'_'+policy]=dict(zip(['gross_full_gain','full_cost','tree_change_mass',
                'renewal','exercise_mass','initial_errors','owner','coarse_minus_prior_value'],totals.tolist()))
            out[str(persist)+'_'+policy]['max_all_action_conditional_gain']=largest
    return dict(initial_tree=trees[tree],initial_accuracy=value,support=len(support),rows=out)
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
