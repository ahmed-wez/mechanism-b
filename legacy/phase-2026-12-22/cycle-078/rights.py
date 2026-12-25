"""Productive orders and maximal one-way control over a second live setting."""
from fractions import Fraction as F
from itertools import product
from adapter import replay,WORLD
import json
def truth_table():
    table={}
    for h,t in product(range(2),repeat=2):
        data=[F(0)]*3
        for x,y in product(WORLD,repeat=2):
            if x[0]!=h or y[0]!=t:continue
            trace,g,k,ext,_,_=replay(x,y,0,0)
            wrong=sum(v!=a for v,a in zip(g,k))
            w=F(x[3]*y[3],324)
            data[0]+=w*wrong;data[1]+=w*(wrong==2);data[2]+=w*ext
        table[h,t]=data
    return table
def run():
    table=truth_table();assert [s for s,v in table.items() if v[1]]==[(1,0)]
    rows=[]
    for name in ('no independent control','independent concealed','one-way interlock','verified directions'):
        useful=wrong=tail=extra=F(0)
        for h,t in product(range(2),repeat=2):
            w=F((3,1)[h]*(3,1)[t],16)
            actual=h if name=='no independent control' else h|t if name=='one-way interlock' else t
            useful+=w*(actual==t)
            # A readback tied to the actual position allows two complementary
            # readings at each site. Here both current positions are available.
            if name!='verified directions':
                e,d,o=table[h,actual];wrong+=w*e;tail+=w*d;extra+=w*o
        rows.append(dict(mode=name,local_job_filled=useful,wrong=wrong,double=tail,extra_reads=extra))
    return dict(conditional={str(k):v for k,v in table.items()},results=rows)
if __name__=='__main__':print(json.dumps(run(),default=str,indent=2))
