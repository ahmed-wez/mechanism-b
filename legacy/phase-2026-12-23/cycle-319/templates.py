"""A single inherited edit can change predictions across multiple experimental settings."""
from evolution import *
def distribution(genome):
    q=np.full(256,1/256)
    for inst in genome:
        if inst:
            q*=.5;q[inst-1]+=.25;q[256-inst]+=.25
    return q
def menu(g):
    q=distribution(g);qm=np.tile(.5*q,(129,1));qm[0]=q
    qm[np.arange(1,129),np.arange(128)]+=.25;qm[np.arange(1,129),255-np.arange(128)]+=.25
    return predictions(qm)
def best(pred,counts,mode):return int(np.argmax(np.round(scores(pred,counts,mode),10)))
def main():
    records=json.loads((D/'records.json').read_text());out=[]
    for seed,source in [(s,c) for s in range(12) for c in ('random','P','H','science','self_science')]:
        gens={m:[] for m in ('P','H','science')};counts=np.zeros((len(settings),8),int)
        trail=[r['obs'] for r in records if r['seed']==seed and r['curriculum']==source]
        if source=='self_science':
            rng=np.random.default_rng(31900+seed)
            specimens=[[draw(rng,phase) for _ in range(24)] for phase in range(3)]
        for phase in range(3):
            if source=='self_science':
                probe=design(menu(gens['science']),counts,'science')*6
                log=[(s,int(codes[s,w])) for s,w in zip(probe,specimens[phase])]
            else:log=trail[phase]
            for s,c in log:counts[s,c]+=1
            for m,g in gens.items():
                idx=best(menu(g),counts,m);g.append(idx)
                child=list(bytes(g));q=distribution(child);p=true_law(min(phase+1,2))
                row=dict(seed=seed,source=source,mode=m,phase=phase,genome=child,loss=test(q,p),
                         service={goal:eval_policy(q,p,goal) for goal in ('H','P')},changed=eval_policy(q,p,'H',3))
                if phase==2:
                    reset=[]
                    for _ in range(3):reset.append(best(menu(reset),counts,m))
                    rq=distribution(reset);row['reset']=dict(genome=reset,loss=test(rq,p),service={goal:eval_policy(rq,p,goal) for goal in ('H','P')})
                out.append(row)
    (D/'templates.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
