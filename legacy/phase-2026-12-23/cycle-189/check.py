"""Direct event-path replay independent of the vectorized scorer and fault compiler."""
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json
from faults import BASE,execute,fault
def measure(g,n):
    totals=[0,0]
    for seq in product(product(range(2),repeat=3),repeat=n):
        state=h=y=c=0;w=1
        for d,u,v in seq:
            state=(g//16>>(4*state+2*u+v))&1
            h^=u;y^=v;c^=d
            w*=(7 if u==d else 1)*(3 if v==d else 1)
        for r,target,mult in [(0,c,3),(1,y,1)]:
            a=g>>(2*state+r)&1
            totals[0]+=w*mult*(a==target);totals[1]+=w*mult*(a!=h)
    return [F(t,4*64**n) for t in totals]
def main():
    row={}
    for g in [972,1452]:
        result={}
        for faulted in [False,True]:
            masks=[1<<i for i in range(12)] if faulted else [0]
            vals=[measure(g^m,n) for m in masks for n in range(1,5)]
            result[str(faulted)]=[str(sum(v[i] for v in vals)/len(vals)) for i in range(2)]
        row[str(g)]=result
    x=json.loads(Path('crossover.json').read_text())
    for i,flag in [(0,'False'),(-1,'True')]:
        assert F(row['972'][flag][0])-F(row['1452'][flag][0])==F(x['examples'][i]['advantage'])
    f,g,s=Path('constructed-child.bin').read_bytes()
    assert s==0
    row['unseen_five_change_child']=list(map(str,measure(16*f+g,5)))
    # Check the terminal recoding by mutating the actual private image rather than reweighting terminals.
    for tag in ['beneficiary','hybrid']:
        p=(BASE/'cycle-186'/f'{tag}-1.bin').read_bytes()
        for i in range(0,len(p)*8,17):
            mutated=fault(p,i,1)
            for x in range(64):
                pc,confidence,a,b=execute(mutated,x)
                if pc>=0:assert list(mutated[4*pc:4*pc+4])==[255,confidence,a,b]
    Path('checks.json').write_text(json.dumps(row,indent=2)+'\n');print(row)
if __name__=='__main__':main()
