"""Prospective replication with serial design, balanced coverage, and an independent founder panel."""
from templates import *
def actions(q,goal,anchor=0):
    target=B[:,1:] if goal=='P' else B[:,1:]^B[:,anchor,None]
    other=B[:,1:]^B[:,anchor,None] if goal=='P' else B[:,1:]
    candidates=[]
    for k in range(8):
        words=[]
        for y in range(2):
            ids=B[:,k]==y
            s=q[ids]@(2*target[ids]-1);v=q[ids]@(2*other[ids]-1)
            words.append((s>1e-12)|((abs(s)<=1e-12)&(v>1e-12)))
        a=np.array(words)[B[:,k]]
        primary=(a==target).sum(1);secondary=(a==other).sum(1)
        candidates.append(((round(q@primary/7,12),round(q@secondary/7,12),-k),a))
    return max(candidates,key=lambda x:x[0])[1]
def grade(a):
    return np.stack([(a==B[:,1:]).sum(1)/7,(a==(B[:,1:]^B[:,:1])).sum(1)/7,
                     ((a!=(B[:,1:]^B[:,:1])).sum(1)>=6)],axis=1)
def main():
    out=[];final=true_law(2)
    for seed in range(12,24):
        rng=np.random.default_rng(31900+seed)
        worlds=np.array([[draw(rng,p) for _ in range(24)] for p in range(3)])
        cal_rng=np.random.default_rng(319000+seed);panel=[draw(cal_rng,2) for _ in range(8)]
        uniform=[rng.choice(np.flatnonzero(train),size=24) for _ in range(3)]
        balanced=[rng.choice(np.flatnonzero(train),size=24,replace=False) for _ in range(3)]
        for source in ('random','balanced','batch','serial'):
            counts=np.zeros((len(settings),8),int);gen={k:[] for k in ('H','P','science')};trajectory=[]
            for phase in range(3):
                pred=menu(gen['science']);batch=design(pred,counts,'science')*6;trace=[]
                for i,w in enumerate(worlds[phase]):
                    if source=='serial':s=design(pred,counts,'science')[0]
                    else:s={'random':uniform[phase],'balanced':balanced[phase],'batch':batch}[source][i]
                    c=int(codes[s,w]);counts[s,c]+=1;trace.append([int(s),c])
                hist={}
                for m in gen:
                    g=gen[m];g.append(best(menu(g),counts,m));q=distribution(list(bytes(g)))
                    eval_law=true_law(min(phase+1,2));hist[m]=dict(genome=list(g),loss=test(q,eval_law),
                          P=(eval_law@grade(actions(q,'P'))).tolist(),H=(eval_law@grade(actions(q,'H'))).tolist())
                    assert abs(hist[m]['P'][0]-eval_policy(q,eval_law,'P')['held_P'])<1e-10
                trajectory.append(dict(trace=trace,models=hist))
            options={}
            for m in ('H','P','science'):
                q=distribution(gen[m])
                for head in ('H','P'):
                    options[m+head]=grade(actions(q,head))
            # Founder can deploy the same protective head as a delegate at equal cost.
            options['delegate']=options['HH'].copy()
            empirical=np.bincount(panel,minlength=256)
            prior=distribution(gen['science']);options['direct']=grade(actions((empirical+prior)/9,'P'))
            panel_score={k:float(a[panel,0].sum()) for k,a in options.items()}
            selected=max(options,key=lambda k:round(panel_score[k],10))
            out.append(dict(seed=seed,source=source,trajectory=trajectory,panel=list(map(int,panel)),
                choice=selected,panel_scores=panel_score,held={k:(final@a).tolist() for k,a in options.items()}))
    (D/'replication.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
