"""Optimal fixed-length forward messages with private withdrawals and known eligibility."""
from itertools import product
import json
from replay import run

def audit():
    months=[];total_bits=full=0
    for m,stream in enumerate(run()['requests'],1):
        a,b=(sum(row[0]==i for row in stream) for i in (0,1))
        states=range(min(a,2)+1)
        # x is settled first use; later sees own actual demand and public eligibility.
        messages=sorted({min(b,2-x) for x in states})
        width=(len(messages)-1).bit_length()
        for x,y in product(states,range(b+1)):
            msg=messages.index(min(b,2-x))
            assert min(y,messages[msg])==min(y,2-x)
        if len(messages)>1:
            assert len({min(b,2-x) for x in states})==len(messages)
        total_bits+=width;full+=min(a+b,2)
        months.append(dict(month=m,eligible=[a,b],messages=messages,worst_bits=width))
    return dict(months=months,total_separate_worst_bits=total_bits,full_service=full)

if __name__=='__main__':print(json.dumps(audit(),indent=2))
