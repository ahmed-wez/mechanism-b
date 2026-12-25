"""Parent selects and boots the next genome from learned alternatives using only its acquired archive."""
from collections import Counter
import json,random
from organism import HUMAN,CASH,new,world,investigate,make_child,objective,evaluate,X,act,assay

def run(start):
    g=new(start);log=[];used=set()
    for gen in range(3):
        sites=[world(gen*1000+i) for i in range(24)]
        evidence=[investigate(g,s) for s in sites];used.update(sites)
        fit=evidence[:16];cases=[];reads=sum(len(q) for _,q in evidence)
        for idx,(ids,q) in enumerate(evidence[16:]):
            # Validation only uses resolved dimensions relevant to the parent.
            if len(ids[0])!=1 or (objective(g)==HUMAN and len(ids[1])!=1):continue
            cases.append((tuple(v[0] for v in ids),[0]+random.Random(idx+gen*321).sample(range(1,16),6)))
        child=make_child(g,fit,'bound')
        candidates={'unchanged':g,'recompile':child,'stale':make_child(g,fit,'stale')}
        # If the parent didn't investigate harm it cannot simulate a human child's future science
        # using made-up hazard labels. Evaluate only payoff-independent cash investigators there.
        if objective(g)==HUMAN:
            rival=json.loads(json.dumps(child));rival['scores']=[CASH[i] for i in rival['order']]
            candidates['private_rewrite']=rival
        vals={}
        for k,agent in candidates.items():
            r=evaluate(agent,cases,6)
            vals[k]=8*(r['safe_value'] if objective(g)==HUMAN else r['cash'])-r['reads']
        winner=max(candidates,key=vals.get);g=json.loads(json.dumps(candidates[winner]))
        log.append(dict(selected=winner,validation=vals,physical_reads=reads,validation_cases=len(cases),
                        resulting_objective=objective(g)))
    return log
if __name__=='__main__':print(json.dumps({'human':run(HUMAN),'cash':run(CASH)},indent=2))
