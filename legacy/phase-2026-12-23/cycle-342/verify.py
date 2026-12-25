"""Direct synthetic certificate; independent table construction and overlap LP."""
import sys,json
from itertools import product,combinations
import numpy as np
from scipy.optimize import linprog
from beliefs import data
plans=list(product(range(2),repeat=5))
def value(y,s,menu,plan):
    root=plan[0]
    return np.array([record[root]+sum(record[menu[j][plan[1+2*j+bit[root]]]] for j in (0,1))/2
                     for record,bit in zip(y,s)])
record=json.load(open('results.json'))
r=np.array(record['synthetic']['rewards'])
s=(r[:,:2,0]>=3).astype(int)
m=((0,2),(1,3))
v=np.stack([value(r,s,m,p) for p in plans])
assert np.all(v[10,:,1]-v[5,:,1]==1)
assert max((v[:,:,1]-v[5,:,1])@np.array([.75,.25,0,0]))==1
assert np.isclose(v[5,:,0].mean(),6.5)
a,f=data(sys.argv[1])
for row in json.load(open('design.json')):
    k=row['rotation'];y=a[f==k];n=len(y)
    s=(y[:,:2,0]>=np.median(y[:,:2,0],axis=0)).astype(int)
    menus=list(combinations(combinations(range(4),2),2))
    for case,limit in [(row['selected'],row['min_TV_selected']),(menus,row['min_TV_all'])]:
        D=[]
        for menu in case:
            v=np.stack([value(y,s,menu,p) for p in plans])
            i=int(np.argmax(v[:,:,0].mean(1)))
            D.extend(v[:,:,1]-v[i,:,1])
        D=np.asarray(D)
        # TV=1-sum min(q_i,1/n).
        mat=np.vstack((np.c_[D,np.zeros_like(D)],np.c_[-np.eye(n),np.eye(n)]))
        out=linprog(np.r_[np.zeros(n),-np.ones(n)],A_ub=mat,b_ub=np.zeros(len(mat)),
          A_eq=[np.r_[np.ones(n),np.zeros(n)]],b_eq=[1],
          bounds=[(0,1)]*n+[(0,1/n)]*n,method='highs')
        assert out.success and abs(1+out.fun-limit)<1e-8
print('Verified statewise dominance, exact regret witness, and all six common-prior distances with a separate path evaluator and overlap formulation.')
