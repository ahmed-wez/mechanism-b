"""Find feasible cohort changes invisible to depth-two experimental science."""
from itertools import combinations,product
from collections import Counter
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import numpy as np
from scipy.optimize import linprog

images=load_digits()
fit,test=train_test_split(np.arange(len(images.target)),test_size=.35,random_state=476,stratify=images.target)
raw=images.images.reshape(-1,4,2,4,2).sum(axis=(2,4)).reshape(-1,16)
bits=(raw>np.median(raw[fit],axis=0)).astype(int)
y=(images.target==8).astype(int)
def supports(c):
    pts,n=np.unique(bits[fit][y[fit]==c],axis=0,return_counts=True)
    return pts,n
def terms(x,d):
    return np.array([np.prod(x[:,inds],axis=1,dtype=int) for k in range(d+1) for inds in combinations(range(x.shape[1]),k)])
if __name__=='__main__':
    for c in (0,1):
        x,n=supports(c)
        A=terms(x,2)
        print(c,len(x),n.sum(),np.linalg.matrix_rank(A))
        counts=Counter(map(tuple,x))
        hits=[]
        for js in combinations(range(16),3):
            weight=np.ones(16,dtype=int);weight[list(js)]=0
            groups=Counter(map(tuple,x*weight))
            hits.extend((js,k) for k,v in groups.items() if v==8)
        print('cubes',len(hits),hits[:1])
