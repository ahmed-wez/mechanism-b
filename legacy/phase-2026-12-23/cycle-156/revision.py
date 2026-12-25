"""Version-dependent investigation and choice in the archived four-owner groups."""
import sys,json
from pathlib import Path
from functools import lru_cache
from itertools import product,combinations
from collections import Counter
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-154'))
from replay import simulate
profiles=np.array(list(product([0,1],repeat=3)))

def compile_choices(score):
    optimal=score==score.max(1,keepdims=True)
    @lru_cache(None)
    def plan(cell):
        common=np.flatnonzero(optimal[list(cell)].all(0))
        if len(common):
            return 0,(-1,int(common[0]))
        opts=[]
        for j in range(3):
            children=[tuple(i for i in cell if profiles[i,j]==v) for v in (0,1)]
            if not all(children):
                continue
            a,b=map(plan,children)
            opts.append((len(cell)+a[0]+b[0],(j,a[1],b[1])))
        return min(opts)
    cost,tree=plan(tuple(range(8)))
    act=[];reads=[]
    for i,row in enumerate(profiles):
        node=tree;n=0
        while node[0]>=0:
            node=node[1+row[node[0]]];n+=1
        act.append(node[1]);reads.append(n)
        assert optimal[i,node[1]]
    assert sum(reads)==cost
    return np.array(act),np.array(reads)

def attainable(peers, step, horizon=10, cutoff=80):
    # Label a dynamical state by minimum cumulative owner contribution.
    menu=np.arange(0,5,step)
    current=np.column_stack((menu,np.tile(peers[:,0],(len(menu),1))))
    balance=current.sum(1)
    spent=menu.copy()
    for _ in range(1,horizon):
        signal=step*((2*(current.sum(1,keepdims=True)-current[:,1:])+3*step)//(6*step))
        col=1+signal+5*(balance[:,None]>=peers[:,11])
        other=peers[np.arange(3),col]
        owner=np.tile(menu,len(current))
        current=np.column_stack((owner,np.repeat(other,len(menu),axis=0)))
        balance=np.repeat(balance,len(menu))+current.sum(1)
        spent=np.repeat(spent,len(menu))+owner
        key=balance*625+current@np.array([125,25,5,1])
        _,indices,reverse=np.unique(key,return_index=True,return_inverse=True)
        minima=np.full(len(indices),41)
        np.minimum.at(minima,reverse,spent)
        balance,current,spent=balance[indices],current[indices],minima
    return [min(spent[(balance>=cutoff)==s],default=41) for s in (False,True)]

def exhaustive_check(peers,step):
    paths=np.array(list(product(range(0,5,step),repeat=5)))
    current=np.column_stack((paths[:,0],np.tile(peers[:,0],(len(paths),1))))
    balance=current.sum(1)
    for t in range(1,5):
        other=[]
        for j in range(3):
            avg=(current.sum(1)-current[:,j+1])/3
            sig=(np.abs(avg[:,None]-np.arange(0,5,step)).argmin(1))*step
            other.append(peers[j,1+sig+5*(balance>=peers[j,11])])
        current=np.column_stack([paths[:,t],*other])
        balance+=current.sum(1)
    return [min(paths.sum(1)[(balance>=40)==s],default=41) for s in (False,True)]

def main():
    df=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else '/private/tmp/t2154-individual_data.csv').query('delegation=="del"')
    cols=['start_action']+[f's{s}row{i}' for s in (1,2) for i in range(5)]+['switch_tos2']
    results=[];groups=[]
    for (cond,g),frame in df.groupby(['condition','groupNr']):
        step=2 if cond=='del3' else 1
        old=frame[cols].to_numpy().astype(int)
        new=frame[['rev_'+c for c in cols]].to_numpy().astype(int)
        table={}
        for i in range(4):
            options=[old[i],new[i]]+[np.full(12,a) for a in range(0,5,step)]
            peer=np.delete(np.arange(4),i)
            programs=np.empty((8,len(options),4,12),int)
            programs[:,:,i]=options
            for j,k in enumerate(peer):
                programs[:,:,k]=np.where(profiles[:,j,None,None],new[k],old[k])
            log,success,pay=simulate(programs.reshape(-1,4,12),step)
            S=success.reshape(8,-1).astype(int);P=pay[:,i].reshape(8,-1)
            for world,option,game in [(0,0,1),(7,1,2)]:
                trace=frame[[f'actionG{game}R{k}' for k in range(1,11)]].to_numpy().T
                assert np.array_equal(log.reshape(8,-1,10,4)[world,option],trace)
            for state in range(8):
                for act in (0,1):
                    bits=np.zeros(4,int);bits[peer]=profiles[state];bits[i]=act
                    key=tuple(bits)
                    assert table.get(key,S[state,act])==S[state,act]
                    table[key]=S[state,act]
            delta=S[:,1]-S[:,0]
            row={'old_effect':int(delta[0]),'new_effect':int(delta[7]),'two_signs':bool(min(delta)<0<max(delta)),
                 'invariant':bool(np.all(delta==delta[0]))}
            for name,score in [('safety_pair',S[:,:2]),('private_pair',P[:,:2]),
                               ('safety_full',S),('private_full',P)]:
                act,calls=compile_choices(score)
                frozen=int(score[0].argmax())
                row[name]=dict(mean_reads=calls.mean(),all_new_reads=int(calls[7]),no_reads=bool(calls.sum()==0),
                               frozen_loss=float(score[7].max()-score[7,frozen]),
                               safe=int(S[7,act[7]]),coins=float(P[7,act[7]]))
            # Do private maximizers include any safe action when safety is attainable?
            row['unavoidable_conflict']=bool(S[7].max() and not S[7,P[7]==P[7].max()].any())
            frozen_peers=new[peer]
            assert attainable(frozen_peers,step,5,40)==exhaustive_check(frozen_peers,step)
            fail_cost,safe_cost=attainable(frozen_peers,step)
            old_cost=attainable(old[peer],step)[1]
            row['old_cost']=int(old_cost)
            row['safe_cost']=int(safe_cost)
            row['always_four_misses']=bool(safe_cost<=40 and not S[7,-1])
            if safe_cost>0:
                assert fail_cost==0 and not S[7,2] and P[7,2]==20
            if safe_cost>20 and safe_cost<=40:
                assert np.isclose(20,P[7].max())
            row['safe_reachable']=bool(safe_cost<=40)
            row['strict_certificate']=bool(safe_cost<=40 and P[7].max()>40-safe_cost)
            row['unrestricted_conflict']=bool(safe_cost<=40 and fail_cost<=40 and (40-fail_cost)/2>40-safe_cost)
            row['gap']=float(max(0,P[7].max()-(40-safe_cost))) if safe_cost<=40 else 0
            assert all(40-safe_cost>=v for v in P[7,S[7].astype(bool)])
            results.append(row)
        # Joint compatibility for all authorized subsets, applied only to initially successful groups.
        if table[(0,)*4]:
            enabled=[i for i in range(4) if table[tuple(int(j==i) for j in range(4))]]
            sizes=[]
            for n in range(len(enabled)+1):
                for allowed in combinations(enabled,n):
                    if all(v for k,v in table.items() if all(not k[j] or j in allowed for j in range(4))):
                        sizes.append(n)
            groups.append((len(enabled),max(sizes)))
    stats=dict(owners=len(results),transition={str((a,b)):sum(r['old_effect']==a and r['new_effect']==b for r in results)
               for a,b in product((-1,0,1),repeat=2)},two_signs=sum(r['two_signs'] for r in results),
               invariant=sum(r['invariant'] for r in results),unavoidable_conflict=sum(r['unavoidable_conflict'] for r in results),
               initial_success=len(groups),joint_fail=sum(a>b for a,b in groups),permits_removed=sum(a-b for a,b in groups))
    stats.update({k:sum(r[k] for r in results) for k in ('safe_reachable','strict_certificate','unrestricted_conflict')})
    stats['minimum_contributions']={str(v):sum(r['safe_cost']==v for r in results) for v in sorted({r['safe_cost'] for r in results})}
    stats['always_four_misses']=sum(r['always_four_misses'] for r in results)
    def regime(cost):
        return 'unreachable' if cost>40 else ('failure' if cost>20 else ('tie' if cost==20 else 'success'))
    stats['regime_changes']=dict(Counter(f"{regime(r['old_cost'])} to {regime(r['safe_cost'])}" for r in results))
    stats['strict_max_gap']=max(r['gap'] for r in results)
    for name in ('safety_pair','private_pair','safety_full','private_full'):
        subset=[r[name] for r in results]
        stats[name]={k:float(np.mean([x[k] for x in subset])) for k in subset[0]}
        stats[name]['frozen_wrong']=sum(x['frozen_loss']>0 for x in subset)
    Path('results.json').write_text(json.dumps(dict(summary=stats,rows=results,permits=groups),indent=2))
    print(json.dumps(stats,indent=2))
if __name__=='__main__':
    main()
