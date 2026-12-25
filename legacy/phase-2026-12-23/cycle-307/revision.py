"""Exhaust all one-bit encoders and final decoders; optimize the intervening update."""
from pathlib import Path
from itertools import product
import json
import numpy as np
HERE=Path(__file__).resolve().parent
N=3
states=np.arange(1<<N)
bits=(states[:,None]>>np.arange(N))&1
sign=1-2*bits
def best():
    # Common output-polarity relabeling lets the first encoder map state zero to zero.
    encoders=np.array([[0,*v] for v in product((0,1),repeat=7)])
    decoders=np.array(list(product(states,repeat=2)))
    static=dynamic=-1
    winners=[]; s_winners=[]; frontier=set()
    for f in encoders:
        # dist[k,x] counts correct coordinates when the decoder uses word k on state x.
        dist=(bits[:,None,:]==bits[None,:,:]).sum(axis=2)
        partial=np.array([dist[:,f==y].sum(axis=1) for y in (0,1)])
        immediately=partial[0,decoders[:,0]]+partial[1,decoders[:,1]]
        top=immediately.max()
        if top>static:static=top;s_winners=[]
        if top==static:s_winners.append((f.tolist(),decoders[immediately.argmax()].tolist()))
        # For each old message y and received amendment d the constructor chooses
        # the better next message. The recipient later sees only that message and j.
        scores=np.zeros(len(decoders),int)
        for y,d in product((0,1),states):
            values=dist[:,states[f==y]^d].sum(axis=1)
            scores+=values[decoders].max(axis=1)
        top=scores.max()
        frontier.add((int(immediately.max()),int(top)))
        if top>dynamic:dynamic=top;winners=[]
        if top==dynamic:winners.append((f.tolist(),decoders[scores.argmax()].tolist()))
    pareto=sorted(a for a in frontier if not any(b!=a and b[0]>=a[0] and b[1]>=a[1] for b in frontier))
    return dict(pareto=pareto,static=int(static),dynamic=int(dynamic),static_winners=s_winners,dynamic_winners=winners)
def main():
    out=best()
    assert out['static']==18 and out['dynamic']==128
    # Compile two working successor constructors from the exhaustive solutions.
    for key,scope in [('static_winners','batch'),('dynamic_winners','live')]:
        f,decoder=out[key][0]
        update=[]
        for y in (0,1):
            rows=[]
            for d in states:
                ids=states[np.array(f)==y]^d
                scores=[int((bits[ids]==bits[k]).sum()) for k in decoder]
                rows.append(int(scores[1]>scores[0]))
            update.extend(rows)
        pack=bytes([sum(v<<i for i,v in enumerate(f)),*decoder,sum(v<<i for i,v in enumerate(update[:8])),sum(v<<i for i,v in enumerate(update[8:]))])
        (HERE/(scope+'.bin')).write_bytes(pack)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['static'],out['dynamic'],len(out['static_winners']),len(out['dynamic_winners']))
if __name__=='__main__':main()
