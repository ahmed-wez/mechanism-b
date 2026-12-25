"""Check how an inherited loss-to-protection rule changes the later scientific decision."""
import json
from option import price,evaluate
from elicitation import values,lo,hi,policy,mean,F
def run():
    result={}
    for state,h,group,g,stale in [('low',lo,values[4:],lo,False),('high',hi,values[:4],hi,False),
                                ('low_with_old_high_receipt',lo,values[4:],lo,True),
                                ('high_partly_irreversible',hi,values[:4],lo,False)]:
        report=hi if evaluate(h,benefit=g,old=stale)>0 else lo
        net=mean([policy(v,report)[0]+(report-h)*policy(v,report)[1] for v in group])
        optimum=mean([policy(v,h)[0] for v in group])
        result[state]=dict(reported=str(report),cancel=str(mean([policy(v,report)[1] for v in group])),
                           conditional_regret=str(optimum-net))
    return result
if __name__=='__main__':print(json.dumps(run(),indent=2))
