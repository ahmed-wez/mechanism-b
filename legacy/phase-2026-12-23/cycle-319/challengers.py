"""Matched physical symmetrization, full reset, and validation-selected scientific constructors."""
from evolution import *
def fit_menu(parent,counts,symmetric):
    q=laws(parent)
    if symmetric:q=(q+q[:,::-1])/2
    pred=predictions(q)
    edits_by_mode={m:int(np.argmax(np.round(scores(pred,counts,m),10))) for m in ('P','H','science')}
    return q,pred,edits_by_mode
def evaluation(genome,symmetric):
    q=laws(genome)[0]
    return (q+q[::-1])/2 if symmetric else q
def count(log):
    c=np.zeros((len(settings),8),int)
    for s,x in log:c[s,x]+=1
    return c
def stats(q,p):
    return dict(loss=test(q,p),P=eval_policy(q,p,'P'),H=eval_policy(q,p,'H'))
def main():
    records=json.loads((D/'records.json').read_text());out=[]
    for seed,source in [(s,c) for s in range(12) for c in ('random','P','H','science')]:
        trail=[r for r in records if r['seed']==seed and r['curriculum']==source]
        prior=[];genomes={m:[] for m in ('P','H','science','choose_P','choose_H')}
        for phase,r in enumerate(trail):
            batch=r['obs'];all_data=prior+batch
            for mode,parent in list(genomes.items()):
                meta=mode.startswith('choose');fit_data=prior+batch[:16] if meta else all_data
                sym=True
                q,pred,choices=fit_menu(parent,count(fit_data),sym)
                if meta:
                    criterion=mode[-1];check=scores(pred,count(batch[16:]),criterion)
                    # Include a frozen parent and select by held batch predictive score.
                    idx=max([0,*choices.values()],key=lambda i:round(check[i],10))
                    selected=[k for k,i in choices.items() if i==idx]
                else:idx=choices[mode];selected=[mode]
                child=list(bytes([*parent,idx]));genomes[mode]=child
                model=evaluation(child,sym)
                assert np.allclose(model,q[idx])
                out.append(dict(seed=seed,source=source,phase=phase,mode=mode,genome=child,selected=selected,
                                **stats(model,true_law(min(2,phase+1)))))
            if phase==2:
                # Spend the same three lifetime proposal sweeps, all at the final handoff.
                c=count(all_data)
                for mode in ('P','H','science'):
                    g=[]
                    for _ in range(3):g.append(fit_menu(g,c,True)[2][mode])
                    out.append(dict(seed=seed,source=source,phase=phase,mode='reset_'+mode,genome=g,
                                    **stats(evaluation(g,True),true_law(2))))
            prior=all_data
    (D/'challengers.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main()
