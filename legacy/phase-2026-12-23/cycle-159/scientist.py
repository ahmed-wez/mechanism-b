"""Learn and transplant one-bit diagnostic policies across disjoint groups and revisions."""
import json,sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-154'))
from replay import simulate

def menu(step):
    values=np.arange(0,5,step)
    rules=[np.full(12,a) for a in values]
    for start,shift in product(values,[-step,0,step]):
        r=np.r_[start,np.clip(np.arange(5)+shift,0,4),np.zeros(5),80].astype(int)
        rules.append(r)
    return np.unique(rules,axis=0)

def features(peers,step):
    # Each calibration run starts fresh. Owner supplies two inputs and reads three peer totals.
    # The third round's peer actions are determined before a third owner input is needed.
    probes=[]
    for a,b in product((0,2,4),repeat=2):
        curr=np.r_[a,peers[:,0]]
        total=curr.sum()
        observations=[curr[1:].sum()]
        for owner in (b,0):
            sig=step*((2*(curr.sum()-curr[1:])+3*step)//(6*step))
            curr=np.r_[owner,peers[np.arange(3),1+sig+5*(total>=peers[:,11])]]
            total+=curr.sum()
            observations.append(curr[1:].sum())
        for i,j in ((0,None),(1,None),(2,None),(1,0),(2,0),(2,1)):
            x=observations[i] if j is None else observations[i]-observations[j]
            for threshold in ((3,6,9) if j is None else (-2,0,2)):
                probes.append(x>threshold)
    return probes

def dataset(df,step):
    rules=menu(step); tapes=[[],[]]; rewards=[[],[]];groups=[]
    cols=['start_action']+[f's{s}row{j}' for s in [1,2] for j in range(5)]+['switch_tos2']
    for group,frame in df.groupby('groupNr'):
        for phase,prefix in enumerate(['','rev_']):
            allrules=frame[[prefix+c for c in cols]].to_numpy().astype(int)
            trace=simulate(allrules[None],step)[0][0]
            assert np.array_equal(trace,frame[[f'actionG{phase+1}R{i}' for i in range(1,11)]].to_numpy().T)
            for i in range(4):
                peers=np.delete(allrules,i,0)
                r=np.empty((len(rules),4,12),int);r[:,0]=rules;r[:,1:]=peers
                _,s,p=simulate(r,step)
                tapes[phase].append(features(peers,step))
                rewards[phase].append(np.stack((p[:,0],p[:,1:].mean(1),s),axis=1))
                if phase==0:groups.append(group)
    return tuple(map(np.asarray,tapes)),tuple(map(np.asarray,rewards)),np.array(groups)

def main():
    data=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else '/private/tmp/t2154-individual_data.csv')
    rows=[];design=[]
    for cond,step in [('del3',2),('del5',1)]:
        tapes,pay,groups=dataset(data[data.condition==cond],step)
        for g in np.unique(groups):
            train=groups!=g;test=~train
            bits=tapes[0][train].astype(float);out=pay[0][train]
            # All controllers share the same fitted archive of branch-specific payoff sums.
            Y=out.reshape(len(out),-1)
            positive=(bits.T@Y).reshape(-1,*out.shape[1:])
            sums=np.stack((out.sum(0)-positive,positive),axis=1)
            bits_new=tapes[1][test]; actual=pay[1][test]
            for head in (0,1):
                action=sums[:,:,:,head].argmax(-1)
                # If an answer never occurred in training, use the unconditional action.
                counts=np.stack(((1-bits).sum(0),bits.sum(0)),axis=1)
                base=out[:,:,head].sum(0).argmax()
                action[counts==0]=base
                best_rows=np.arange(len(sums))[:,None]
                chosen=sums[best_rows,np.arange(2),action]
                for sponsor in (0,1):
                    q=int(chosen[:,:,sponsor].sum(1).argmax())
                    if head==sponsor:design.append([cond,int(g),head,q])
                    idx=action[q,bits_new[:,q].astype(int)]
                    for j in range(len(actual)):
                        rows.append([cond,int(g),head,sponsor,'designed',int(idx[j]),*actual[j,idx[j]]])
                for label,idx in [('reset_no_query',np.repeat(base,len(actual))),
                                  ('fixed_query',action[1,bits_new[:,1].astype(int)]),
                                  ('oracle',actual[:,:,head].argmax(1))]:
                    for j in range(len(actual)):
                        rows.append([cond,int(g),head,head,label,int(idx[j]),*actual[j,idx[j]]])
    frame=pd.DataFrame(rows,columns=['cond','group','head','sponsor','method','action','owner','peers','success'])
    summary=frame.groupby(['head','sponsor','method'])[['owner','peers','success']].mean().reset_index().to_dict('records')
    comps=[]
    for head in (0,1):
        s=frame[frame['head']==head]
        for ref,sp in [('designed',1-head),('reset_no_query',head),('fixed_query',head)]:
            a=s[(s.method=='designed')&(s.sponsor==head)].reset_index(drop=True)
            b=s[(s.method==ref)&(s.sponsor==sp)].reset_index(drop=True)
            assert np.array_equal(a[['cond','group']],b[['cond','group']])
            gain=a[['owner','peers','success']]-b[['owner','peers','success']]
            pooled=gain.groupby([a.cond,a.group]).mean().to_numpy()
            boot=np.random.default_rng(159).multinomial(len(pooled),np.ones(len(pooled))/len(pooled),2000)@pooled/len(pooled)
            comps.append(dict(head=head,ref=ref,choices=int((a.action!=b.action).sum()),
                              gain=gain.mean().tolist(),interval=np.quantile(boot,[.025,.975],axis=0).tolist()))
    # Independent bound: even an omniscient experimental designer transmitting one bit
    # can induce at most two actuator programs per fixed, publicly known codebook.
    ceilings=[]
    for cond,step in [('del3',2),('del5',1)]:
        _,pay,_=dataset(data[data.condition==cond],step)
        for head in (0,1):
            v=pay[1][:,:,head]
            two=np.maximum(v[:,:,None],v[:,None,:]).mean(0)
            ceilings.append(dict(condition=cond,head=head,fixed=v.mean(0).max(),two=two.max(),
                                 full=v.max(1).mean(),cases=len(v)))
    Path('results.json').write_text(json.dumps(dict(summary=summary,comparisons=comps,designs=design,hindsight_limits=ceilings),indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
    print(ceilings)
if __name__=='__main__': main()
