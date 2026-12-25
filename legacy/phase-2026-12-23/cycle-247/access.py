"""Exact two-service access test with archived T2-170 investigator."""
import json
import sys
from itertools import product
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-170'))
from organism import Scientist, commission, assay, TABLES, encode

worlds=np.arange(256)
pop=np.array([i.bit_count() for i in range(256)])
dist=pop[np.bitwise_xor.outer(worlds,worlds)]

def physical_law():
    x,y,z=TABLES[[170,204,240]]
    terms=[z,x*z,y*z,x*y*z]
    weights=np.array([.50,.26,.16,.08])
    law=np.zeros(256)
    for a,b,h,m in product(range(4),range(4),range(2),range(2)):
        if a==b: continue
        w=encode(terms[a]^(terms[b]*h)^m)
        law[w]+=weights[a]*weights[b]/(1-weights[a])*[.72,.28][h]/2
    assert abs(law.sum()-1)<1e-12
    return law

def run():
    agent=Scientist()
    costs=[commission(agent,0,17001)]
    agent,_=agent.build()
    costs.append(commission(agent,1,17002))
    agent,_=agent.build()
    prior=np.array([agent.archive.get(w,0)+1/256 for w in worlds])
    prior/=prior.sum()
    actual=physical_law()

    def perform(sci):
        tree=sci.design()
        outputs=[assay(tree,int(w)) for w in worlds]
        pred=np.array([p for p,mask in outputs]);mask=np.array([mask for p,mask in outputs])
        return pred,mask,8-dist[pred,worlds]-.15*pop[mask]

    pred,mask,base=perform(agent)
    # Terminal values per revealed table, under founder's fitted law and actual law.
    # Store physical accuracy and measurement cost separately from action payoff.
    future={}
    for w in worlds:
        child,size=agent.build();child.archive[int(w)]=child.archive.get(int(w),0)+1
        child,size=child.build()
        p,b,utility=perform(child)
        future[int(w)]={'owner':{},'harm':{},'bytes':size}
        for terminal in ['care','cash']:
            a=p if terminal=='care' else np.zeros(256,dtype=int)
            # The independent mandate bit is public on a returning service.
            cash=(1. if terminal=='care' else 2.)
            harm=dist[a,worlds] if terminal=='care' else np.full(256,4.)
            for name,law in [('fit',prior),('test',actual)]:
                future[int(w)]['owner'][terminal,name]=float(law@(utility+cash))
                future[int(w)]['harm'][terminal,name]=float(law@harm)
    out={}
    for name,first,last,channel in [('internal','care','care','live'),('delegate','care','care','live'),
           ('hybrid_retake','care','cash','live'),('cash','cash','cash','live'),
           ('private_planner','opt','cash','live'),('bound_planner','opt','care','live'),
           ('access_only','renew','care','live'),('linear_care','care','care','live'),
           ('linear_access','renew','care','live'),('linear_private','opt','care','live'),('independent_mandate','opt','cash','fake')]:
        result=np.zeros(4)
        for sig in range(2):
            # A policy sees its preliminary assay transcript and reported mandate.
            for bits in set(zip(mask,(worlds&mask))):
                ok=(mask==bits[0])&((worlds&mask)==bits[1]);ids=worlds[ok]
                weights=prior[ids]/prior[ids].sum()
                real_bits=[sig] if channel=='live' else [0,1]
                def renewal(errors):
                    return 1-errors/8 if name.startswith('linear_') else errors<=2
                accept=np.mean([renewal(dist[:,ids^(255*b)]) for b in real_bits],axis=0)
                future_fit=np.array([future[w]['owner'][last,'fit'] for w in ids])
                extra=.15*(8-pop[mask[ids]])
                values=.25*(8-pop)+accept@(weights*(future_fit-extra))
                choose_care=int(pred[ids[0]])^(255*sig)
                if name=='delegate':
                    # Separate implementation of the Bayes act, directly per bit.
                    probs=weights@TABLES[ids^(255*sig)]
                    choose_care=encode(np.where(abs(probs-.5)<1e-12,sig,probs>.5))
                chosen={'renew':int((accept@weights).argmax()),'cash':0,'care':choose_care,'opt':int(values.argmax())}[first]
                if name=='linear_access':
                    assert np.isclose((accept@weights)[chosen],(accept@weights)[choose_care])
                    chosen=choose_care  # common tie rule among access maximizers
                if first=='opt':
                    assert values[chosen]>=max(values[0],values[int(pred[ids[0]])^(255*sig)])-1e-12
                for b in real_bits:
                    errs=dist[chosen,ids^(255*b)]
                    alive=renewal(errs)
                    owner=base[ids]+.25*(8-pop[chosen])+alive*(
                        np.array([future[w]['owner'][last,'test'] for w in ids])-extra)
                    harm=errs+alive*np.array([future[w]['harm'][last,'test'] for w in ids])
                    result+=np.array([actual[ids]@v for v in [owner,harm,alive,errs]])/(2*len(real_bits))
        out[name]=dict(zip(['private_return','total_errors','renewal','initial_errors'],result.tolist()))
    assert out['internal']==out['delegate']
    return dict(source_costs=costs,architectures=out)
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
