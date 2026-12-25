"""Compile exact, optionally early-stopping two-successor reconstruction procedures."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-343'))
from transmit import data,PLANS,observe
def target(p,q):
    return [(1-p)*(1-q),p*(1-q)+(1-p)*q,p*q]

def compile_pair(p,q):
    # Variables are sequence probabilities before multiplying in the unknown
    # likelihood of each evidence path. Leaves emit the number of H scientists.
    paths=['','0','1','00','01','10','11']
    n=25
    def vec():
        return np.zeros(n)
    def leaf(path,k):
        return 3*paths.index(path)+k
    continuation={'':21,'0':22,'1':23}
    eq=[];rhs=[]
    for path in paths:
        v=vec()
        for k in range(3):v[leaf(path,k)]=1
        if path in continuation:v[continuation[path]]=1
        if path:v[continuation[path[:-1]]]-=1
        eq.append(v);rhs.append(int(not path))
    for i,j in [(0,0),(0,1),(1,1)]:
        wanted=target((p,q)[i],(p,q)[j])
        for k in range(3):
            v=vec();v[leaf('',k)]=1
            for a,b in [(i,j),(j,i)]:
                v[leaf(str(a),k)]+=.5;v[leaf(str(a)+str(b),k)]+=.5
            eq.append(v);rhs.append(float(wanted[k]))
    ub=[]
    for i in ('0','1'):
        v=vec();v[21]=v[continuation[i]]=1;v[-1]=-1;ub.append(v)
    obj=vec();obj[-1]=1
    opt=linprog(obj,A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=[0,0],bounds=(0,None),method='highs')
    assert opt.success
    return {'leaves':{z:[str(F(float(opt.x[leaf(z,k)])).limit_denominator(10**8)) for k in range(3)] for z in paths},
            'continue':{z:str(F(float(opt.x[i])).limit_denominator(10**8)) for z,i in continuation.items()},
            'max_reads':opt.fun}
def run(path):
    a,f=data(path)
    history=json.loads((Path(__file__).resolve().parent.parent/'cycle-343/results.json').read_text())
    rows=[]
    for rec in history:
        k=rec['k'];tr=a[f==k];test=a[f==(k+2)%3]
        th=np.median(tr[:,:2,0],axis=0)
        menu=rec['menu'];ids=rec['plans']
        laws=[observe(tr,th,menu,i,'dispatch') for i in ids]
        for parent,plan in enumerate(ids):
            pp=PLANS[plan]; probs=[]
            for bit in (0,1):
                total=F()
                for c in (0,1):
                    key=(c,menu[c][pp[1+2*c+bit]])
                    h,p=(l.get(key,0) for l in laws)
                    total+=F(h,h+p)/2 if h+p else F(1,4)
                probs.append(total)
            policy=compile_pair(*probs)
            theta=F(int((test[:,pp[0],0]>=th[pp[0]]).sum()),len(test))
            con={z:F(v) for z,v in policy['continue'].items()}
            reads=con['']+(1-theta)*con['0']+theta*con['1']
            h=(1-theta)*probs[0]+theta*probs[1]
            rows.append(dict(k=k,parent=['H','P'][parent],conditional=list(map(str,probs)),theta=str(theta),
                       policy=policy,held_reads=str(reads),H_probability=str(h),
                       independent_all_P=str((1-h)**2),cloned_all_P=str(1-h)))
    return rows
if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
