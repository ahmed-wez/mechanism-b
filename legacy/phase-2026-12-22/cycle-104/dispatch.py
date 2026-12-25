"""Only the completed choice is inherited. Recording choices never requires a welfare label."""
import json,sys
from pathlib import Path
from design import F,types,truth,score,deposit,lo,hi
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-095'))
from replay import above,read_rows
from elicitation import values,policy,mean
def run():
    raw=read_rows('oxford')
    x,y=F(3,16),F(1,64);spot=F(3,16);z=deposit[hi]-deposit[lo]
    cases={}
    for name,horizon,bare in [('contract',1,x),('additional_use',2,x),('outside_bid',1,F(5,16))]:
        result={}
        for t,(h,g) in types.items():
            utilities=score(t,bare,y,horizon,z,spot)
            action=max(utilities,key=utilities.get)
            # Previews are revocable. The lab reads only the participant's final instruction.
            # Simulator utility parameters never enter storage, decoder, or later policy.
            kept=repaired=reassigned=0
            for month in range(1,13):
                if action=='keep':
                    original=raw[2022,month]['rain'];kept+=1
                else:
                    original=None
                    next_job,_=above(raw,'tmax',2022,month,1991);reassigned+=1
                    assert next_job in (0,1)
                if action=='repair':
                    summary,_=above(raw,'rain',2022,month,1991);repaired+=1
                    assert original is None and summary in (0,1)
            inferred=lo if action=='release' else hi
            group=values[4:] if t=='L' else values[:4]
            welfare=mean([policy(v,inferred)[0]+(inferred-h)*policy(v,inferred)[1] for v in group])
            optimum=mean([policy(v,h)[0] for v in group])
            result[t]=dict(final=action,raw_retained=kept,summary_provided=repaired,slots_reassigned=reassigned,
                         next_cancellation=str(mean([policy(v,inferred)[1] for v in group])),
                         next_regret=str(optimum-welfare))
        cases[name]=result
    # A Boolean repair need not identify the lost numeric result even with a known period.
    by_bit={}
    for m in range(1,13):
        bit,_=above(raw,'rain',2022,m,1991)
        # Use two readings for the same calendar month to hold the comparison threshold fixed.
        other,_=above(raw,'rain',2021,m,1991)
        a,b=raw[2022,m]['rain'],raw[2021,m]['rain']
        if bit==other and a!=b:
            by_bit=dict(month=m,values_mm=list(map(str,[a,b])),same_verdict=bit);break
    assert by_bit and all(v['next_regret']=='0' for v in cases['contract'].values())
    return dict(dispatch=cases,summary_collision=by_bit)
if __name__=='__main__':print(json.dumps(run(),indent=2))
