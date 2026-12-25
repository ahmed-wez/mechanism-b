"""Independent exact expectation over randomly recruited pilot pairs and their histories."""
from collections import Counter
from functools import lru_cache
from discovery import apparatus,Agent,torch,HERE,update,distill,ALL,np,json,HORIZON

def evaluate(env,allowed):
    services,_,returns,obs,pilot=env
    likelihood={}
    for w in ALL:
        for key in allowed:
            signals=obs[w,key]
            likelihood[w,key]=Counter(tuple(sorted((a,b))) for a in signals for b in signals)
    @lru_cache(None)
    def value(weights,depth):
        prior=np.array(weights)/sum(weights)
        slots=HORIZON-depth
        def avg(key):return sum(prior[w]*returns[w,key] for w in ALL)
        best=slots*avg(max(services,key=lambda key:avg(key)[0]))
        if depth==2:return best
        for key in allowed:
            transcripts=set().union(*(likelihood[w,key] for w in ALL if weights[w]))
            v=sum(prior[w]*pilot[w,key] for w in ALL)
            for transcript in transcripts:
                posterior=tuple(weights[w]*likelihood[w,key][transcript] for w in ALL)
                probability=sum(posterior)/(4*sum(weights))
                v=v+probability*value(posterior,depth+1)
            if v[0]>best[0]+1e-10:best=v
        return best
    return value((1,1,1,1),0).tolist()

def run(i,selected):
    seed=201000+i*1000
    net=Agent();net.clockless=True
    net.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    grand=update(distill(update(net,0,seed),.08,seed+1000),0,seed+2000)
    env=apparatus(grand,seed+3000,True,True,True)
    return {name:evaluate(env,allowed) for name,allowed in
        [('all',env[1]),('inherit',[tuple(selected)]),('choice',[k for k in env[1] if not k[1]]),('none',[])]}

if __name__=='__main__':
    plans=json.loads((HERE/'compiled.json').read_text())
    rows=[run(i,p['source']['code']) for i,p in enumerate(plans)]
    (HERE/'replication.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
