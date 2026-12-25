"""Enumerate all encoders, then choose optimal actions per received symbol."""
import json
from itertools import product
import numpy as np

def solve(count,k,pct):
    states=list(product(range(2),repeat=3))
    science=np.array([[int(a==i)+int(b==j) for i,j,_ in states] for a,b,_ in states])
    gain=np.array([[(1 if c else -2)*z for _,_,z in states] for _,_,c in states])
    bits=k.bit_length()-1
    channel=np.array([[(100-pct)*bits if i==j else pct if (i^j).bit_count()==1 else 0
                       for j in range(k)] for i in range(k)])
    perstate=np.asarray(count)
    cashbest=-1;lexbest=(-1,-1);lexenc=None;lexdec=None
    for start in range(0,k**8,512):
        enc=(np.arange(start,min(start+512,k**8))[:,None]//k**np.arange(8))%k
        masses=channel[enc].transpose(0,2,1)*perstate
        sc=masses@science
        cash=masses@(science+gain)
        cashbest=max(cashbest,int(cash.max(axis=2).sum(axis=1).max()))
        scmax=sc.max(axis=2,keepdims=True)
        cash_tied=np.where(sc==scmax,cash,-10**12)
        sci=scmax.sum(axis=(1,2));csh=cash_tied.max(2).sum(1)
        i=np.lexsort((csh,sci))[-1]
        pair=int(sci[i]),int(csh[i])
        if pair>lexbest:
            lexbest=pair;lexenc=enc[i].tolist();lexdec=cash_tied[i].argmax(axis=1).tolist()
    den=sum(count)*2*bits*100
    return dict(cash=cashbest/den,best_science=lexbest[0]/den,
                cash_at_best_science=lexbest[1]/den,encoder=lexenc,decoder=lexdec)

if __name__=='__main__':
    table=[]
    for r in json.load(open('results.json')):
        row=[]
        for case in r['cases']:
            v=solve(r['train'],case['symbols'],case['flip_percent'])
            assert abs(case['policies']['redesign']['train']['private_value']-v['cash'])<1e-12
            assert abs(case['policies']['steward']['train']['science']-v['best_science'])<1e-12
            row.append(v)
        table.append(row)
    print(json.dumps(table,indent=2))
