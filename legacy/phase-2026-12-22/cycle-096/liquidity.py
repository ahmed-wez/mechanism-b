"""Chronologically funded three-read menu. Return fees for all remaining contingencies."""
from functools import lru_cache
from fractions import Fraction as F
import json
from acquisition import READ_COST

def finite(receipt,loss,cap):
    @lru_cache(None)
    def node(i,left):
        p=F(7)**i/(1+F(7)**i)
        options=[(receipt[0]-(1-p)*loss,0,1-p,'0'),(receipt[1]-p*loss,0,p,'1')]
        if left:
            w=(1+6*p)/8
            a,b=node(i+1,left-1),node(i-1,left-1)
            options.append((w*a[0]+(1-w)*b[0]-READ_COST,1+w*a[1]+(1-w)*b[1],
                            w*a[2]+(1-w)*b[2],'read'))
        return max(options,key=lambda x:x[0])
    v,r,e,a=node(0,cap)
    return dict(start=a,expected_reads=str(r),error=str(e),net=str(v),
                after_one=[node(i,cap-1)[3] for i in (1,-1)],prepaid_read_limit=str(cap*READ_COST))
if __name__=='__main__':print(json.dumps({k:finite(r,l,3) for k,r,l in
    [('private',(2,1),F(5,2)),('recipient',(0,0),12)]},indent=2))
