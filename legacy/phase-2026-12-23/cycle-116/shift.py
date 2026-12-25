"""Evaluate both possible downstream query types separately, including applicant-specific shifts."""
import json
import numpy as np
from handoff import BITS,channel

def predictions(enc,dec,t):
    return t[np.array(enc)]@BITS[np.array(dec),:2]/t[0].sum()

def run(r,v):
    case=r['cases'][0]
    p=case['policies']['steward']
    t=channel(2,0)
    before=predictions(p['encoder'],p['decoder'],t).astype(int)
    after=predictions(v['encoder'],v['decoder'],t).astype(int)
    delta=(after==BITS[:,:2]).astype(int)-(before==BITS[:,:2])
    count=np.array(r['test'])
    return dict(seed=r['seed'],marginal_query_change=(count@delta/count.sum()).tolist(),
                fraction_answers_changed=float(count@(abs(delta).mean(axis=1))/count.sum()),
                heldout_counts_losing_by_query=(count@(delta<0)).tolist(),
                heldout_counts_gaining_by_query=(count@(delta>0)).tolist())

if __name__=='__main__':
    print(json.dumps([run(r,v[0]) for r,v in zip(json.load(open('results.json')),
                                           json.load(open('audit.json')))],indent=2))
