"""Independently filter every cadence and replay repairs after a late directive."""
from pathlib import Path
from functools import lru_cache
import json,statistics,math
from protocols import scans_by_q,packet,seeds,catalog
@lru_cache(None)
def scores(q,h):
    period=statistics.median([b-a for a,b in zip(h,h[1:])])
    times,power=scans_by_q[q];winners=[None,None];best=[-math.inf,-math.inf]
    for t,s in zip(times,power):
        bp=packet['binary_period'];phase=(t-packet['reference']+.5*bp)%bp-.5*bp
        if abs(phase)<=.60 or s<.45*packet['depth']:continue
        guided=abs(t-h[-1]-max(1,round((t-h[-1])/period))*period)<4
        for j,valid in enumerate((guided,True)):
            if valid and s>best[j]:best[j]=s;winners[j]=float(t)
    return tuple(winners)
def main():
    d=json.loads(Path('traces.json').read_text());n=changes=irreversible=buffer=policies=0
    for key,r in d['worlds'].items():
        h=seeds;bits=list(map(int,key))
        for i,bit in enumerate(bits):
            q=5+i;before=h;a=scores(q,h)
            assert a[bit]==r['reports'][i] and (a[0]!=a[1])==r['queries'][i]
            if a[0]!=a[1]:
                # In this transfer test the command appears one step late. Stage
                # only the two candidate results, never the quarter's flux array.
                n+=1;pending=tuple(a);previous=before
                if bit==1:irreversible+=1
                value=pending[bit]
                recovered=previous+((value,) if value is not None else ())
                trace=[]
                for j in range(i+1,7):
                    v=scores(5+j,recovered)[bits[j]];trace.append(v)
                    if v is not None:recovered+=(v,)
                assert trace==r['reports'][i+1:];policies+=1
                # One explicit extra signed cadence index (-1 denotes no event);
                # the original guided result is the regular logged decision.
                buffer=max(buffer,math.ceil(math.log2(len(scans_by_q[q][0])+1)))
            h=before+((a[bit],) if a[bit] is not None else ())
    out=dict(checked_decisions=128*7,contested=n,repairs_checked=policies,
             wrong_if_guided_without_notice=irreversible,max_extra_candidate_index_bits=buffer)
    print(out);Path('repairs.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
