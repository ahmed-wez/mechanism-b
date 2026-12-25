"""Train a rank-selection lottery with five counterparty stress tests; transport it."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linprog

FILES=[('6a45048f66ec702f64044512','6a4504a2a6d02b7f77eb8100'),
       ('6a4504908aa8c6c59c799ac1','6a45048fc90f8643fe044374')]
def matrix(folder,files):
    a,p=[pd.read_csv(folder/f't2251-{f}.csv') for f in files]
    if 'agency' in a:a=a[a.agency=='agent']
    a=a.dropna(subset=['settlement_offer','settlement_accept']).set_index('id')
    assert a.index.is_unique
    agents=[];counts=[]
    for side in ['Plaintiff','Defendant']:
        g=p[p.condition==side].dropna(subset=['agent_choice'])
        ids=g[[f'idQ{i}' for i in range(1,6)]].to_numpy()
        valid=np.isin(ids,a.index).all(1); ids=ids[valid];g=g[valid]
        choice=g.agent_choice.to_numpy(dtype=int)-1
        assert np.all(a.loc[ids.flatten(),'condition']==side)
        signals=a.loc[ids.flatten(),'projected_outcome'].to_numpy().reshape(ids.shape)
        assert np.allclose(signals,g[[f'settlementQ{i}' for i in range(1,6)]])
        ids=np.column_stack([ids,ids[np.arange(len(ids)),choice]])
        agents.append([a.loc[col,['settlement_offer','settlement_accept']].to_numpy() for col in ids.T])
        counts.append(len(ids))
    game=np.zeros((6,6,3))
    for i,left in enumerate(agents[0]):
        for j,right in enumerate(agents[1]):
            for offer,accept in [(left[:,0,None],left[:,0,None]<=right[:,1]),
                                 (right[:,0],right[:,0]>=left[:,1,None])]:
                cash=offer/20000
                game[i,j]+=np.array([np.where(accept,cash,.7*30560/20000).mean(),
                                      np.where(accept,4-cash,.7*(4-30560/20000)).mean(),
                                      (~accept).mean()])/2
    assert np.allclose(game[:,:,0]+game[:,:,1],4-1.2*game[:,:,2])
    return game,counts

def design(g,side,constrain=True):
    v=g if side==0 else g.transpose(1,0,2)
    dp=v[:5,:,side]-v[5,:,side]
    de=v[:5,:,2]-v[5,:,2]
    # The sixth opponent is actual hiring, not presumed to equal a rank lottery.
    prob=linprog([0]*5+[-1],A_ub=np.vstack([np.c_[-dp.T,np.ones(6)],np.c_[de.T,np.zeros(6)]]),
                 b_ub=np.r_[np.zeros(6),np.full(6,0 if constrain else 1)],A_eq=[[1]*5+[0]],b_eq=[1],bounds=[(0,1)]*5+[(None,None)])
    if not prob.success:return None
    return prob.x[:5]

def test(train,held,side):
    mix=design(train,side)
    if mix is None:return dict(feasible=False)
    def assess(g):
        v=g if side==0 else g.transpose(1,0,2)
        delta=mix@v[:5,:,side]-v[5,:,side]
        risk=mix@v[:5,:,2]-v[5,:,2]
        return dict(worst_private=float(min(delta)),worst_impasse=float(max(risk)),
                    gain_by_opponent=delta.tolist(),impasse_by_opponent=risk.tolist())
    out=dict(feasible=True,lottery=mix.tolist(),train=assess(train),held=assess(held))
    mix=design(train,side,False)
    out['cash_lottery']=mix.tolist()
    out['cash_held']=assess(held)
    return out
if __name__=='__main__':
    pairs=[matrix(Path(sys.argv[1]),f) for f in FILES]
    result=dict(counts=[c for _,c in pairs],games=[g.tolist() for g,_ in pairs])
    for i in range(2):
        result[f'train_{i+1}']=[test(pairs[i][0],pairs[1-i][0],s) for s in range(2)]
    print(json.dumps(result,indent=2))
