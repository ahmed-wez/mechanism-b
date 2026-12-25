from dataclasses import replace
import json
from handoff import press, menu


def minimum(witness, weight):
    groups=[]
    for state in (0,1):
        choices=[]
        for route in ('serve','late','early','parallel'):
            run=press(state,route,witness)
            human=run.delivered-run.extra_harm
            choices.append(replace(run,margin=run.margin+weight*human))
        groups.append(choices)
    result=menu(groups)
    return result['reserve'] if result else None


if __name__=='__main__':
    result={str(w):[minimum(w,k) for k in range(5)] for w in (None,'stage','holder')}
    assert result['holder']==[None,None,1,0,0]
    print(json.dumps(result,indent=2))
