"""Commission from the founder's single B seed and repay the same type on every path."""
import json
from pathlib import Path
from itertools import product
prior=json.loads((Path(__file__).resolve().parent.parent/'cycle-069/method.json').read_text())
def step(s,prev,act,h):
    x=list(s)
    if not x[1-act]:return None
    x[1-act]-=1
    y=1 if h&(1<<(2*prev+act)) else 3
    x[act]+=y
    return tuple(x),y
def test():
    rows=[]
    for h in range(16):
        s=(0,1);prev=0;ops=0;observed=[]
        for act in prior['word']:
            s,out=step(s,prev,act,h);prev=act;ops+=1;observed.append(out)
            if out!=3:break
        if not s[1]:s,_=step(s,prev,1,h);ops+=1
        s=s[0],s[1]-1
        assert min(s)>=0 and ops<=4
        qualified=(observed==prior["expected"])
        assert qualified==(h==0)
        rows.append(dict(defect_mask=h,operations=ops,after_repayment=s,qualified=qualified))
    return rows
def minimum(t):
    # Buy initial stock, ending in the robust set after at most t shifts.
    for n in range(1,8):
        for a in range(n+1):
            S={(a,n-a)}
            for j in range(t+1):
                if any(min(s)>=2 and sum(s)>=7 for s in S):return n
                S={v[0] for s in S for act in (0,1) if (v:=step(s,0,act,0))}
def main():
    return dict(loans=test(),minimum_paid_inputs_without_borrowing=[minimum(t) for t in range(6)])
if __name__=='__main__':print(json.dumps(main(),indent=2))
