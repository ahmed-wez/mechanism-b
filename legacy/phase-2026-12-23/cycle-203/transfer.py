"""Amortized commissioning and independent completion-based decoder checks."""
from learning import acquired_order,assess,build
from portfolio import part,trees,axes,Path,json,product,F
from itertools import permutations
from math import factorial
def main():
    order=acquired_order();budgets=(1,8,32)
    def visit(obs):
        k=len(obs);m=factorial(8-k);w,l,*_=build(assess(obs))
        # All values sum over compatible worlds, costs in eighths of a work unit;
        # inspection costs two reads (16 eighths). First-stage expected damages
        # are likewise recorded in eighths, separately from private cost.
        stop=[(m*K*w,0,m*K*l) for K in budgets]
        if k==7:return stop
        z=order[k];available=set(range(8))-set(obs.values());rows=[]
        for value in available:
            obs[z]=value;rows.append(visit(obs));del obs[z]
        best=[]
        for i in range(len(budgets)):
            cost,reads,loss=map(sum,zip(*(r[i] for r in rows)))
            cont=(cost+16*m,reads+m,loss)
            best.append(min(stop[i],cont))
        return best
    result=visit({});summary={}
    for K,(cost,reads,loss) in zip(budgets,result):
        summary[K]=dict(work=str(F(cost,8*40320)),paired_standards=str(F(reads,40320)),
            fraction_damaged=str(F(loss,16*40320*K)),no_commission_work=str(F(47*K,8)))
    # Decode from an inherited partial correspondence; no access to hidden
    # completion when compiling a decision from its observed symbols.
    from certify import run
    examples=[]
    for pi in [tuple(range(8)),(3,0,5,1,6,4,7,2)]:
        obs={z:pi[z] for z in order[:5]};w,l,a,b=build(assess(obs));rem=sorted(set(range(8))-obs.keys());images=sorted(set(range(8))-set(obs.values()))
        lookup={};count=0
        for values in permutations(images):
            completion={**obs,**dict(zip(rem,values))}
            for t,u in product(range(8),repeat=2):
                lostA,_=run(a,t);lostB,_=run(b,u)
                for z in range(8):
                    def read(v,loc,lost):
                        return next(i for i,group in enumerate(part[loc]) if v in group) if lost else v
                    key=(t,u,read(z,t,lostA),read(completion[z],u,lostB))
                    assert lookup.setdefault(key,z)==z;count+=1
        examples.append(dict(readings=obs,programs=[a,b],replays=count,decoder_entries=len(lookup)))
    print(summary,examples);Path('transfer.json').write_text(json.dumps(dict(order=order,renewal=summary,replay=examples),indent=1)+'\n')
if __name__=='__main__':main()
