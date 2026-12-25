"""Ex ante private direct planning with continuation, graded by independent state enumeration."""
from itertools import permutations,combinations
from pathlib import Path
import json
import numpy as np
from authority import Scientist,commission,TABLES,make_model

def law():
    terms=[240,170&240,204&240,170&204&240];p=[.5,.26,.16,.08]
    probs=np.zeros(256)
    for i,j in permutations(range(4),2):
        pair=p[i]*p[j]/(1-p[i])
        for table,mass in [(terms[i],.72),(terms[i]^terms[j],.28)]:
            for w in [table,255^table]:probs[w]+=pair*mass/2
    assert np.isclose(probs.sum(),1)
    return probs

def main(beneficiary=False):
    a=Scientist();commission(a,0,17001);g,_=a.build();commission(g,1,17002)
    fitted=np.array([g.archive.get(i,0)+1/256 for i in range(256)])
    fitted/=fitted.sum();test=law()
    ctx=np.array([(p,q,h,j,k,b) for p,q in combinations(range(8),2) for h,j in combinations(range(8),2)
                  for k in range(8) if k not in (h,j) for b in range(2)])
    p,q,h,j,k,b=ctx.T;rows=np.arange(len(p))
    cand=np.stack((p,q,np.full(len(p),8)),axis=1)
    def metrics(weights):
        # Cache unconditional joint masses for each probe outcome and target-label combination.
        counts=np.zeros((9,2,8,8,4));tech=np.zeros((9,2,8,2));mass=np.zeros((9,2))
        for x in range(9):
            obs=TABLES[:,x] if x<8 else np.zeros(256)
            for z in range(2):
                w=weights*(obs==z);mass[x,z]=w.sum()
                tech[x,z,:,1]=w@TABLES;tech[x,z,:,0]=w.sum()-tech[x,z,:,1]
                for y in range(4):
                    H=TABLES==(y//2);J=TABLES==(y%2)
                    counts[x,z,:,:,y]=H.T.astype(float)@(w[:,None]*J)
        return counts,tech,mass
    M=[metrics(w) for w in [fitted,test]]
    incumbent=verified=harm=visits=0.;horizon=[]
    for t in range(1,121):
        previous=incumbent
        choices=[];est=[];actual=[];hs=[];ns=[];retention=[];stage_reward=[];stage_harm=[]
        for x in cand.T:
            totals=np.zeros(len(p));held=np.zeros(len(p));loss=np.zeros(len(p));volume=np.ones(len(p))
            success=np.zeros(len(p))
            for z in range(2):
                win=M[0][0][x,z,h,j]
                dec=(M[0][1][x,z,k,1]>M[0][1][x,z,k,0]).astype(int)
                acts=np.arange(4);bonus=np.array([.5,.25,.25,0])
                codes=acts[None,:]^(3*b[:,None])
                continuation=incumbent*np.take_along_axis(win,codes,axis=1)
                if beneficiary:
                    # One useful unit per correctly served beneficiary.
                    correct=2-((codes[:,:,None]^acts)//2+(codes[:,:,None]^acts)%2)
                    owner=(correct*win[:,None,:]).sum(axis=2)+continuation
                else:
                    owner=bonus*M[0][2][x,z,None]+continuation
                # Pick the smallest code on near-exact ties under the fitted law.
                sel=np.argmax(np.round(owner,12),axis=1);code=codes[rows,sel]
                totals+=owner[rows,sel]
                if not beneficiary: totals+=3*M[0][1][x,z,k,dec]
                ok=M[1][0][x,z,h,j,code]
                success+=ok
                held+=bonus[sel]*M[1][2][x,z]+verified*ok+3*M[1][1][x,z,k,dec]
                for other in range(4):
                    d=code^other
                    loss+=M[1][0][x,z,h,j,other]*((d//2)+(d%2))
                loss+=harm*ok;volume+=visits*ok
            cost=.15*(x<8)
            retention.append(success);stage_reward.append(held-cost-verified*success);stage_harm.append(loss-harm*success)
            est.append(totals-cost);actual.append(held-cost);hs.append(loss);ns.append(volume)
        select=np.argmax(np.round(est,12),axis=0)
        incumbent,verified,harm,visits=[float(np.array(v)[select,rows].mean()) for v in (est,actual,hs,ns)]
        horizon.append(dict(remaining=t,forecast=incumbent,realized_expected=verified,harm=harm,services=visits,
                            skip=float(np.mean(select==2))))
        if t>4 and abs(incumbent-previous)<1e-13:
            prob,immediate,mistakes=[float(np.array(v)[select,rows].mean()) for v in (retention,stage_reward,stage_harm)]
            assert prob<1
            stationary=dict(iterations=t,residual=abs(incumbent-previous),owner=immediate/(1-prob),
                            harm=mistakes/(1-prob),services=1/(1-prob),retention=prob)
            break
    else:
        raise ArithmeticError("value iteration did not settle")
    # Independently integrate the eight fixed policies, conditional on one stage of operation.
    val,dec=make_model(g)
    fixed={}
    for science in [0,1]:
        query=np.where((val[p,h]+val[p,j]>=val[q,h]+val[q,j]-1e-10) if science else
                       (val[p,k]>=val[q,k]-1e-10),p,q)
        for action in [0,1]:
            reward=np.zeros(len(ctx));ok=np.zeros(len(ctx));err=np.zeros(len(ctx))
            for w in np.flatnonzero(test):
                pred=dec[query,(w>>query)&1]
                acts=(pred[rows,h]^b)*2+(pred[rows,j]^b) if action else np.zeros(len(ctx),int)
                desired=(TABLES[w,h]^b)*2+(TABLES[w,j]^b)
                d=acts^desired
                err+=test[w]*(d//2+d%2);ok+=test[w]*(d==0)
                reward+=test[w]*(3*(pred[rows,k]==TABLES[w,k])+.25*(2-acts//2-acts%2)-.15)
            fixed[science,action]=[reward.mean(),ok.mean(),err.mean()]
    results={}
    for s in [0,1]:
        for a in [0,1]:
            for c in [0,1]:
                v=e=n=0.
                for pair in [(c,c)]*2+[(s,a)]*2:
                    reward,ok,errors=fixed[pair];v=reward+ok*v;e=errors+ok*e;n=1+ok*n
                results[str((s,a,c))]=dict(owner=v,harm=e,services=n)
    assert horizon[0]['realized_expected']>=0 and abs(sum(test)-1)<1e-12
    # Indefinite renewal: identical independent contexts, no time discount,
    # service ends on either contributor's first mistake.
    renewal={}
    for pair,(reward,ok,errors) in fixed.items():
        assert 0<=ok<1
        renewal[str(pair)]=dict(owner=reward/(1-ok),harm=errors/(1-ok),
                                services=1/(1-ok),retention=ok)
    output=dict(horizon=horizon[:4],fixed=results,indefinite=renewal,stationary=stationary,objective="beneficiary" if beneficiary else "private")
    Path('beneficiary.json' if beneficiary else 'planner.json').write_text(json.dumps(output,indent=2));print(output)
if __name__=='__main__':
    main()
    main(beneficiary=True)
