"""Exact upper bound for arbitrary state-informed disclosure to a beneficiary decision maker."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from itertools import permutations,product
import sys,json
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-175'))
from successor import child,transition
from research import LAYOUT,BITS

def posterior_joint(tree,inquiry):
    hist=Counter()
    def walk(node,counts):
        if isinstance(node,dict):
            i,j=node['q']
            for e,sub in enumerate(node['after']):
                likelihood=np.where(LAYOUT[:,j]==i,2*e,1)
                if sub is not None:walk(sub,counts*likelihood)
            return
        assert np.all(counts*sum(node)==np.array(node)*sum(counts))
        prior=counts@transition
        for j,h in permutations(range(3),2):
            i,k=child(tuple(np.array(node)@transition),j if inquiry=='private' else h)[1]
            for e,c in product(range(2),range(8)):
                post=prior*np.where(LAYOUT[:,k]==i,2*e,1)
                if not np.any(post):continue
                code=2*BITS[c,:,j]+BITS[c,:,h]
                vals=[sum(map(int,post[code==z])) for z in range(4)]
                total=sum(vals);hist[tuple(F(x,total) for x in vals)]+=total
    walk(tree,np.ones(6,dtype=int))
    assert sum(hist.values())==6*8*12*6*2*8
    return hist

def main():
    tree=json.loads((Path(__file__).resolve().parents[1]/'cycle-175/anticipatory-tree.json').read_text())
    results={}
    for label in ['private','beneficiary']:
        hist=posterior_joint(tree,label)
        agg=Counter()
        for probs,n in hist.items():
            a,b,c,d=probs  # p,h = 00,01,10,11
            agree=a+d
            h0=max(a+c,b+d)
            loss=max(F(0),h0-agree)
            # Construct a pooled binary recommendation. On disagreements allocate
            # exactly loss mass to the beneficiary, resolving all others for owner.
            hb=min(b,loss);hc=loss-hb
            assert 0<=hc<=c
            assert a+hc>=b-hb and d+hb>=c-hc
            # Independent LP uses 4 variables for the joint mass assigned to action 1;
            # it permits arbitrary behavior on agreements too.
            m=np.array(list(map(float,probs))); sign=np.array([-1,1,-1,1])
            gain=np.array([-1,-1,1,1])
            lp=linprog(-gain,A_ub=[-sign,-sign],b_ub=[0,-(sign@m)],bounds=[(0,x) for x in m],method='highs')
            assert lp.success and abs(float(a+b)-lp.fun-float(1-loss))<1e-8
            for k,v in dict(agreement=agree,no_report_h=h0,private_no_report=max(a+b,c+d),
                            oracle_private=1-loss,oracle_h=agree+loss,
                            clipped_slack=max(F(0),agree-h0)).items():agg[k]+=v*n
        results[label]={k:str(v/sum(hist.values())) for k,v in agg.items()}
        results[label]['distinct_public_beliefs']=len(hist)
    Path('results.json').write_text(json.dumps(results,indent=2));print(results)
if __name__=='__main__':main()
