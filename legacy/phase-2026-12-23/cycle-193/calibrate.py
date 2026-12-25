"""Earn independent technical outcomes and use them to resolve an inherited ambiguous word."""
from repertoire import BASE,F,Path,json,np,features,frontier
import sys
sys.path.insert(0,str(BASE/'cycle-189'))
from founders import trials
from selection import outputs,score
from train import fit_counts

def main():
    idx=np.arange(4096);neighbors=idx[:,None]^(1<<np.arange(12))
    feat,den=features(range(1,5))
    pay=(3*feat[:,::2]+feat[:,1::2]).sum(axis=1);den*=16
    _,bank=frontier(feat);states={n:outputs(n)[0] for n in range(1,5)}
    exact=neighbors[np.arange(4096),np.argmax(pay[neighbors],axis=1)]
    exact_words=pay[exact[neighbors]].sum(axis=1)
    assert exact_words.max()==12*pay.max()
    harm=sum((score(n,6)[2]-score(n,6)[1].ravel())*64**(4-n) for n in range(1,5))
    harmden=4*8*64**4
    out={'ceiling':str(F(int(pay.max()),den)),
         'full_knowledge':{str(g):[str(F(int(exact_words[g]),12*den)),int(np.sum(exact[neighbors[g]]==g))] for g in [972,1452]}}
    for budget in [16,128,2048]:
        rewards=[];losses=[];faithful=[];retains=[];reset=[];shortlist=[]
        for seed in range(64):
            rng=np.random.default_rng(193000+seed)
            scores=sum(fit_counts(states[n],trials(rng,n,budget//4)).ravel() for n in range(1,5))
            # Tie-breaking uses the smallest candidate program identifier, not its objective.
            sorted_neigh=np.sort(neighbors,axis=1)
            decoded=sorted_neigh[np.arange(len(idx)),scores[sorted_neigh].argmax(axis=1)]
            child=decoded[neighbors]
            losses.append(harm[child].sum(axis=1));rewards.append(pay[child].sum(axis=1));faithful.append((child==972).sum(axis=1))
            retains.append((child==idx[:,None]).sum(axis=1))
            reset.append(int(pay[int(scores.argmax())]));shortlist.append(int(pay[min(bank,key=lambda g:(-scores[g],g))]))
        rewards=np.asarray(rewards);winner=int(rewards[:32].sum(axis=0).argmax())
        row={}
        for g in [972,1452,winner]:
            row[str(g)]=dict(score=str(F(int(rewards[32:,g].sum()),32*12*den)),
                 disagreement=str(F(int(np.asarray(losses)[32:,g].sum()),32*12*harmden)),
                 faithful=str(F(int(np.asarray(faithful)[32:,g].sum()),32*12)),
                 retained=str(F(int(np.asarray(retains)[32:,g].sum()),32*12)))
        diffs=(rewards[32:,972]-rewards[32:,1452])/(12*den)
        out[budget]=dict(paired_difference=float(diffs.mean()),paired_se=float(diffs.std(ddof=1)/np.sqrt(32)),founder_trained=winner,policies=row,reset=str(F(sum(reset[32:]),32*den)),
                         bank_reset=str(F(sum(shortlist[32:]),32*den)))
        print(budget,winner,{g:round(float(F(v['score'])),6) for g,v in row.items()},out[budget]['reset'])
    Path('calibration.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
