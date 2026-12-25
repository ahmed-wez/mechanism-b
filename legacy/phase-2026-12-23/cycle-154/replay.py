"""Replay and enumerate all adoption profiles of observed delegates."""
import json,hashlib,sys
from pathlib import Path
from itertools import product, permutations
from collections import Counter
import numpy as np
import pandas as pd

def simulate(program, step):
    # profiles x four players x twelve settings
    act=program[:,:,0]
    balance=act.sum(1)
    log=[act]
    for _ in range(9):
        others=act.sum(1)[:,None]-act
        nearest=step*((2*others+3*step)//(6*step))
        column=1+nearest+5*(balance[:,None]>=program[:,:,11])
        act=np.take_along_axis(program,column[:,:,None],axis=2)[:,:,0]
        balance=balance+act.sum(1)
        log.append(act)
    log=np.stack(log,axis=1)
    return log,balance>=80,(40-log.sum(1))*np.where(balance>=80,1,.5)[:,None]

def run():
    file=Path(sys.argv[1] if len(sys.argv)>1 else '/private/tmp/t2154-individual_data.csv')
    df=pd.read_csv(file).query('delegation=="del"')
    col=['start_action']+[f's{s}row{i}' for s in [1,2] for i in range(5)]+['switch_tos2']
    # Independent bounds for a single unrestricted donor facing three constant-two donors.
    c=np.arange(41)
    safe=(60+c)>=80
    mean=(40-c)*np.where(safe,1.,.5)
    concave=np.sqrt(40-c)*np.where(safe,1.,.5)
    assert set(c[mean==mean.max()])=={0,20}
    assert set(c[concave==concave.max()])=={20}
    profiles=np.array(list(product([0,1],repeat=4)))
    records=[]
    for (cond,g),frame in df.groupby(['condition','groupNr']):
        step=2 if cond=='del3' else 1
        old=frame[col].to_numpy().astype(int)
        new=frame[['rev_'+c for c in col]].to_numpy().astype(int)
        rules=np.where(profiles[:,:,None],new,old)
        log,success,pay=simulate(rules,step)
        for game,index in [(1,0),(2,15)]:
            observed=frame[[f'actionG{game}R{i}' for i in range(1,11)]].to_numpy().T
            assert np.array_equal(log[index],observed),(cond,g,game,log[index].tolist(),observed.tolist())
            assert int(success[index])==frame[f'g{game}success'].iloc[0]
        changed=np.flatnonzero((new!=old).any(1))
        # Tail probabilities at all feasible monetary thresholds. Failure pays zero or the retained balance.
        retained=40-log.sum(1)
        tails=(retained[:,:,None]>=np.arange(1,41))*np.where(success,1,.5)[:,None,None]
        paths=[]
        for order in permutations(changed):
            j=0; margins=[]; safety=True; rational=True
            for i in order:
                k=j+(1<<(3-int(i)))
                margins.append(pay[k,i]-pay[j,i])
                safety &= int(success[k])>=int(success[j])
                diff=tails[k,i]-tails[j,i]
                rational &= bool((diff>0).any() or (diff==0).all())
                j=k
            paths.append((min(margins,default=0),safety,rational))
        best=max(m for m,safe,_ in paths)
        safe_best=max((m for m,safe,_ in paths if safe),default=None)
        unilateral=[]
        for i in changed:
            bit=1<<(3-int(i))
            unilateral.append([float(pay[bit,i]-pay[0,i]),float(pay[15,i]-pay[15-bit,i])])
        # A constant program uses the same settings and authority as a participant.
        constant=[]
        for i in range(4):
            candidates=np.repeat(new[None,:,:],len(range(0,5,step)),axis=0)
            for j,a in enumerate(range(0,5,step)):
                candidates[j,i,:11]=a
            _,s,v=simulate(candidates,step)
            constant.append(float(max(v[:,i])-pay[15,i]))
        # Prospective emulator. Learn on other groups' first games only; never see the target
        # group's other programs when selecting an option. Keep each trio of peers intact.
        other=df[(df.condition==cond)&(df.groupNr!=g)]
        trios=np.array([np.delete(a[col].to_numpy().astype(int),j,axis=0)
                        for _,a in other.groupby('groupNr') for j in range(4)])
        transfer=[]
        simultaneous=new.copy()
        zero_gains=[]
        for i in range(4):
            options=[new[i],old[i]]+[np.full(12,a) for a in range(0,5,step)]
            batches=np.empty((len(options),len(trios),4,12),dtype=int)
            batches[:,:,1:]=trios
            batches[:,:,0]=np.array(options)[:,None]
            _,_,forecast=simulate(batches.reshape(-1,4,12),step)
            selected=int(forecast[:,0].reshape(len(options),-1).mean(1).argmax())
            evaluated=new[None].copy()
            evaluated[0,i]=options[selected]
            _,ok,actual=simulate(evaluated,step)
            simultaneous[i]=options[selected]
            evaluated[0,i]=0
            _,_,zero_pay=simulate(evaluated,step)
            zero_gains.append(float(zero_pay[0,i]-pay[15,i]))
            transfer.append([selected,float(actual[0,i]-pay[15,i]),int(ok[0])-int(success[15])])
        _,all_ok,all_pay=simulate(simultaneous[None],step)
        records.append(dict(all_ok=int(all_ok[0]),all_pay=float(all_pay.mean()),observed_pay=float(pay[15].mean()),zero_gains=zero_gains,condition=cond,joint_pareto=bool(np.all(pay[15]>=pay[0]) and np.any(pay[15]>pay[0])),changed=len(changed),old=int(success[0]),new=int(success[15]),
                         rational=any(z for _,_,z in paths),transfer=transfer,best=float(best),safe_best=None if safe_best is None else float(safe_best),
                         constant=constant,individual=unilateral))
    result={}
    for key,selection in [('all',records),('rescued',[r for r in records if r['old']<r['new']]),
                          ('lost',[r for r in records if r['old']>r['new']])]:
        rr=[r for r in selection if r['changed']]
        result[key]=dict(groups=len(selection),revised=len(rr),joint_pareto=sum(r['joint_pareto'] for r in rr),weak_path=sum(r['best']>=0 for r in rr),
                         private_increasing_path=sum(r["rational"] for r in rr),strict_path=sum(r['best']>0 for r in rr),
                         weak_safe_path=sum(r['safe_best'] is not None and r['safe_best']>=0 for r in rr),
                         constant_better=sum(v>0 for r in selection for v in r['constant']))
    t=np.array([v for r in records for v in r['transfer']])
    result['heldout']=dict(switched=int((t[:,0]!=0).sum()),mean_coin_difference=float(t[:,1].mean()),
                          wins=int((t[:,1]>0).sum()),losses=int((t[:,1]<0).sum()),
                          rescues=int((t[:,2]>0).sum()),failures=int((t[:,2]<0).sum()))
    result['joint']=dict(actual_success=sum(r['new'] for r in records),replay_success=sum(r['all_ok'] for r in records),
                         actual_mean=np.mean([r['observed_pay'] for r in records]),replay_mean=np.mean([r['all_pay'] for r in records]),
                         always_zero_unilateral_gain=np.mean([v for r in records for v in r['zero_gains']]))
    result['revisions']=sum(r['changed'] for r in records)
    result['file_sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
    Path('results.json').write_text(json.dumps(dict(summary=result,groups=records),indent=2))
    print(result)
if __name__=='__main__':
    run()
