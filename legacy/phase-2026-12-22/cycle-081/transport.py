"""Value of a foreign certificate when two communities need not share a calibration."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
def value(weights,m):
    @lru_cache(None)
    def opt(indices):
        stop=F(m*len(indices),4);winner=(stop,None)
        total=sum(weights[i] for i in indices)
        if len(indices)>1:
            for i in indices:
                tail=tuple(j for j in indices if j!=i)
                p=weights[i]/total
                cost=2+p*F(m,4)+(1-p)*opt(tail)[0]
                if cost<winner[0]:winner=(cost,i)
        return winner
    return opt(tuple(i for i,w in enumerate(weights) if w))
def retained(weights,m):
    from specimen import H,READS,bit
    @lru_cache(None)
    def best(rows):
        mass=sum(weights[r[0]] for r in rows)
        v=F(m*len({r[0] for r in rows}),4)
        for query in READS:
            yes=tuple(r for r in rows if bit(r,query))
            if not yes or yes==rows:continue
            no=tuple(r for r in rows if r not in yes)
            p=sum(weights[r[0]] for r in yes)/mass
            v=min(v,1+p*best(yes)+(1-p)*best(no))
        return v
    return best(tuple(r for r in H if weights[r[0]]))

def run():
    output=[]
    for e in (F(0),F(1,100),F(1,3),F(2,3)):
        weights=(1-e,e/2,e/2)
        # A direct, one-slot dispatch from the foreign certificate serves every
        # native phase other than the reported fault. Wrong guesses are scored
        # against the actual load, including when the unvalidated port is inverted.
        wrong=0
        for fault,local,p,y in product(range(3),range(2),range(4),range(2)):
            if p==0:continue
            answer=y^int(local!=0 and fault==p)
            wrong+=weights[fault]*F(answer!=y,16)
        assert wrong==e/8
        for m in (6,12,48):
            v,root=value(weights,m);base=value((F(1,3),)*3,m)[0]
            output.append(dict(drift=e,sites=m,value_of_archive=base-v,first_remote_test=root,
                               wrong_if_trusted=wrong,retained_archive_value=retained((F(1,3),)*3,m)-retained(weights,m)))
    return output
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
