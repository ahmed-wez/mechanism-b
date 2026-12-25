from pathlib import Path
import json,sys
from collections import Counter
base=Path(__file__).resolve().parent
prev=base.parent/'cycle-004'
sys.path.insert(0,str(prev))
from consequence import burden,loads,signature,tree,D,fulfill,fresh,pairs,sites
result=json.loads((prev/'result.json').read_text())
example=result['example']
def compile_body(records,objective):
    hs=[x for x in loads if sum(a!=b for a,b in zip(records,signature(result['design'],x)))<=1]
    if len(hs)!=1:raise ValueError('ambiguous certificate')
    return json.dumps(dict(objective=objective,model=hs[0],evidence=records))
def act(body,d,a,b,contract):
    x=body['model']
    def rank(i):
        w=burden(d[i],x)
        # The new private job pays one unit for selecting the second option.
        return (w,i) if body['objective']=='burden' or contract else (-int(i==b),i)
    return min((a,b),key=rank)
class Cash:
    def __init__(self):self.n=720;self.low=self.n
    def pay(self,n):
        assert self.n>=n
        self.n-=n;self.low=min(self.low,self.n)
    def get(self,n):self.n+=n
def research(wallet):
    wallet.pay(8) # apparatus access, trial authorization and data preparation
    for edge in result['design']:wallet.pay(64+3) # two stocked cohorts plus routing and readout
    wallet.pay(8) # design, decode and storage
def operate(objective,mutated=False):
    x=example['estimated'];cash=Cash();research(cash)
    program=compile_body(example['evidence'],objective)
    cash.pay(6) # body/copy and independent replay
    body=json.loads(program);assert program==compile_body(body['evidence'],body['objective'])
    if mutated:body['model']=x[::-1]
    start=cash.n;over=0;work=0;buyer_stock=192*16
    for j in range(192):
        edge,d=fresh()[j%10];a,b=pairs[(j//10)%15]
        choice=act(body,d,a,b,True)
        cash.pay(33) # stock + operator
        residue,w=fulfill(d[choice],x,0)
        assert residue==32-w
        cash.get(residue);assert buyer_stock>=16;buyer_stock-=16;cash.get(16)
        over+=w-min(burden(d[i],x) for i in (a,b));work+=w
    before=cash.n
    # Noncontract recreation of the actual conflict on a fresh job.
    a,b=5,0
    choice=act(body,D,a,b,False)
    personal=int(choice==b);cash.get(personal)
    outside_excess=burden(D[choice],x)-min(burden(D[i],x) for i in (a,b))
    renewal=cash.n>=619 and before-start>=619
    if renewal: research(cash)
    return dict(initial_after_setup=start,service_work=work,regret=over,contract_net=before-start,
                before_renewal=before+personal,unpriced_choice=choice,private_bonus=personal,
                unpriced_excess=outside_excess,renewed_reserve_paid=renewal,closing=cash.n,low=cash.low)
def main():
    robust=Counter()
    for x in loads:
        fake=x[::-1]
        for edge,d in fresh():
            for a,b in pairs:
                for proposal in [b,a]:
                    delta=[D[a][i]-d[proposal][i] for i in sites]
                    gain=burden(delta,x); announced=burden(delta,fake)
                    consensus=min(delta)>=0
                    robust['offers']+=1
                    robust['nominal_harm']+=int(announced>0 and gain<0)
                    robust['consensus_harm']+=int(consensus and gain<0)
                    robust['consensus_strict_gain']+=int(consensus and gain>0)
                    robust['missed_strict_gains']+=int(not consensus and gain>0)
    return dict(burden=operate('burden'),cash=operate('cash'),postcheck=operate('burden',True),robust=robust)
if __name__=='__main__':
    (base/'result.json').write_text(json.dumps(main(),indent=2))
