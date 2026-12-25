"""History-preserving interventions and a sharp upper bound with private memory."""
import json,sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-154'))
from replay import simulate

def signals(trace,who,step):
    other=trace.sum(1)-trace[:,who]
    return step*((2*other+3*step)//(6*step))

def frontier(peers, step, forced):
    # A policy that matched the first trace has a forced prefix on the second run.
    menu=np.arange(0,5,step)
    current=np.r_[[forced[0]],peers[:,0]][None,:]
    balance=current.sum(1);spent=current[:,0].copy()
    for t in range(1,10):
        choices=forced[t:t+1] if t<len(forced) else menu
        near=step*((2*(current.sum(1,keepdims=True)-current[:,1:])+3*step)//(6*step))
        other=peers[np.arange(3),1+near+5*(balance[:,None]>=peers[:,11])]
        a=np.tile(choices,len(current))
        current=np.column_stack((a,np.repeat(other,len(choices),axis=0)))
        balance=np.repeat(balance,len(choices))+current.sum(1)
        spent=np.repeat(spent,len(choices))+a
        _,idx,inv=np.unique(balance*625+current@np.array([125,25,5,1]),return_index=True,return_inverse=True)
        best=np.full(len(idx),41);np.minimum.at(best,inv,spent)
        balance,current,spent=balance[idx],current[idx],best
    success=balance>=80
    reward=(40-spent)*np.where(success,1,.5)
    return reward.max(),bool(success[reward==reward.max()].any()),bool(success.any())

def worst_response(owner,step):
    # Exact minimum over arbitrary peer action sequences, a conservative lower
    # bound if responding peers must remain within the study's table interface.
    aggregates=np.arange(0,13,step)
    balance=owner[0]+aggregates
    own_total=np.full(len(aggregates),owner[0])
    prev=aggregates
    for _ in range(9):
        signal=step*((2*prev+3*step)//(6*step))
        act=owner[1+signal+5*(balance>=owner[11])]
        prev=np.tile(aggregates,len(balance))
        balance=np.repeat(balance+act,len(aggregates))+prev
        own_total=np.repeat(own_total+act,len(aggregates))
        _,idx,inv=np.unique(balance*13+prev,return_index=True,return_inverse=True)
        maxima=np.full(len(idx),-1);np.maximum.at(maxima,inv,own_total)
        balance,prev,own_total=balance[idx],prev[idx],maxima
    return np.min((40-own_total)*np.where(balance>=80,1,.5))

def main():
    path=sys.argv[1] if len(sys.argv)>1 else '/private/tmp/t2154-individual_data.csv'
    data=pd.read_csv(path).query('delegation=="del"')
    cols=['start_action']+[f's{s}row{v}' for s in (1,2) for v in range(5)]+['switch_tos2']
    rows=[]
    for (condition,g),f in data.groupby(['condition','groupNr']):
        step=2 if condition=='del3' else 1
        old=f[cols].to_numpy().astype(int)
        new=f[['rev_'+c for c in cols]].to_numpy().astype(int)
        original=f[[f'actionG1R{j}' for j in range(1,11)]].to_numpy().astype(int).T
        ver,_,factual_pay=simulate(new[None],step)
        assert np.array_equal(ver[0],f[[f'actionG2R{j}' for j in range(1,11)]].to_numpy().T)
        for owner in range(4):
            first=old[owner].copy()
            near=signals(original,owner,step)
            before=original.sum(1).cumsum()[:-1]
            observed=1+near[:-1]+5*(before>=first[11])
            fills=[first]
            for value in range(0,5,step):
                rule=np.full(12,value)
                rule[[0,11]]=first[[0,11]]
                rule[observed]=first[observed]
                fills.append(rule)
            def evaluate(partners):
                programs=np.repeat(partners[None],len(fills),axis=0)
                programs[:,owner]=fills
                trace,safe,coins=simulate(programs,step)
                return trace,safe,coins[:,owner]
            baseline,_,_=evaluate(old)
            assert np.all(baseline==original)
            paths,safe,coins=evaluate(new)
            retained=paths[0]
            signal_changed=(signals(retained,owner,step)[:-1]!=near[:-1]) | (retained.sum(1).cumsum()[:-1]!=before)
            first_free=int(np.flatnonzero(signal_changed)[0]+1) if signal_changed.any() else 10
            max_pay,safe_opt,reachable=frontier(np.delete(new,owner,axis=0),step,original[:first_free,owner])
            assert max_pay>=coins.max()
            if first_free==10:
                assert np.all(coins==max_pay) and safe_opt==safe[0]
            floor=worst_response(fills[1],step)
            triples=np.array(list(product(range(0,5,step),repeat=3)))
            stress=np.empty((len(triples),4,12),int)
            stress[:,owner]=fills[1]
            stress[:,np.arange(4)!=owner]=np.repeat(triples[:,:,None],12,axis=2)
            _,_,stress_pay=simulate(stress,step)
            reference=new[None].copy()
            reference[0,owner]=fills[1]
            _,_,reference_pay=simulate(reference,step)
            other=np.arange(4)!=owner
            gains=stress_pay[:,other]-reference_pay[0,other]
            mutually_better=(gains>=0).all(1)&(gains>0).any(1)
            credible_reversal=bool(coins[1]>factual_pay[0,owner] and
                                   np.any(mutually_better&(stress_pay[:,owner]<factual_pay[0,owner])))
            worst_constant=min(stress_pay[:,owner])
            assert floor<=min(worst_constant,coins[1])
            rows.append(dict(credible_reversal=credible_reversal,factual=float(factual_pay[0,owner]),to_actual=float(coins[1]-factual_pay[0,owner]),floor_actual=float(floor-factual_pay[0,owner]),constant_actual=float(worst_constant-factual_pay[0,owner]),floor_delta=float(floor-coins[0]),constant_delta=float(worst_constant-coins[0]),prefix=first_free,old_pay=float(coins[0]),zero_gain=float(coins[1]-coins[0]),
                             zero_success_change=int(safe[1])-int(safe[0]),menu_gain=float(coins.max()-coins[0]),
                             max_gain=float(max_pay-coins[0]),conflict=bool(reachable and not safe_opt)))
    def summary(col):
        v=np.array([r[col] for r in rows])
        return dict(mean=v.mean(),positive=int(sum(v>0)),negative=int(sum(v<0)),ties=int(sum(v==0)))
    out={k:summary(k) for k in ['zero_gain','zero_success_change','menu_gain','max_gain','floor_delta','constant_delta','to_actual','floor_actual','constant_actual']}
    out.update(cases=len(rows),no_divergence=sum(r['prefix']==10 for r in rows),
               conflict=sum(r['conflict'] for r in rows),
               strictly_profitable_losses=sum(r['zero_gain']>0 and r['zero_success_change']<0 for r in rows))
    out['observed_gains_reversed_by_feasible_peers']=sum(r['zero_gain']>0 and r['constant_delta']<0 for r in rows)
    out['actual_gains_reversed_by_feasible_peers']=sum(r['to_actual']>0 and r['constant_actual']<0 for r in rows)
    out['factual_below_twenty']=sum(r['factual']<20 for r in rows)
    out['reversals_weak_pareto_peers']=sum(r['credible_reversal'] for r in rows)
    net=sum(r['zero_gain'] for r in rows)
    for key in ('floor_delta','constant_delta'):
        penalties=sorted((max(0,r['zero_gain']-r[key]) for r in rows),reverse=True)
        idx=np.flatnonzero(np.cumsum(penalties)>=net)
        out['responses_to_erase_mean_'+key]=int(idx[0]+1) if len(idx) else None
    Path('results.json').write_text(json.dumps(dict(summary=out,cases=rows),indent=2))
    print(out)
if __name__=='__main__': main()
