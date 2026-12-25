"""python3 audit.py /path/to/Fehr-Kremhelmer-Schmidt_2005-Munichecon.pdf"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import comb
from pathlib import Path
import hashlib,json,sys
import fitz
import numpy as np
from scipy.optimize import linprog
p=Path(__file__).parent
src=Path(sys.argv[1]);doc=fitz.open(src)
page=next(page for page in doc if 'Table 3: Investments' in page.get_text())
cols=[212,232,252,272,292,313,333,353,373,394]
ys=[165,180,196,211,226,241,256,272,287,302]
mat=np.zeros((10,10),int)
for x0,y0,x1,_,word,*_ in page.get_text('words'):
    x=(x0+x1)/2
    if word.isdigit() and 207<x<398 and 163<y0<304:
        row=min(range(10),key=lambda j:abs(y0-ys[j]))
        col=min(range(10),key=lambda j:abs(x-cols[j]))
        assert not mat[row,col]
        mat[row,col]=int(word)
assert list(mat.sum(1))==[9,1,0,1,7,4,10,9,11,135]
assert list(mat.sum(0))==[58,4,1,3,5,2,5,7,9,93]
b,a=np.indices(mat.shape)+1
avg=lambda x:float((x*mat).sum()/mat.sum())
data=dict(n=int(mat.sum()),mean_a=avg(a),mean_b=avg(b),A=avg(11*b-a),B=avg(11*a-b),
        matched=int(np.trace(mat)),min_a=int(mat[:,0].sum()),gross=avg(22*(a+b)),
        fixed_b_private_gain=avg(a-1),fixed_b_B_loss=avg(11*(a-1)))
# An arbitrary binding response a=1+x[K] after K successes in m random inspections.
# Solve first for weak incentives, then require a positive .1 token gap to EVERY deviation.
def solve(m,gap):
    law=[]
    for effort in range(1,11):
        law.append([comb(effort,k)*comb(10-effort,m-k)/comb(10,m) if k<=effort and m-k<=10-effort else 0 for k in range(m+1)])
    w=np.array(law);objective=w[-1]
    res=linprog(objective,A_ub=11*(w[:-1]-w[-1]),b_ub=np.arange(1,10)-10-gap,
        bounds=(0,9),method='highs')
    if not res.success:
        assert res.status==2;return None
    return float(res.fun)
front=[]
for m in range(11):
    result={'m':m}
    for name,gap in [('weak',F(0)),('strict_gap',F(1,10))]:
        opt=solve(m,float(gap))
        if m:
            floors=[(10-b+gap)/(11*(1-F(comb(b,m),comb(10,m)))) for b in range(1,10)]
            exact=max(floors)
            assert abs(opt-float(exact))<1e-8
            result[name]=str(exact)
        else:
            assert opt is None;result[name]=None
    front.append(result)
out=dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),observed=data,frontier=front)
(p/'results.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
