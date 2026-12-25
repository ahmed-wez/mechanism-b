"""Diagnostic redesign: estimate the binary's nuisance waveform using training quarters only."""
import json
from pathlib import Path
import numpy as np
from replay import quarter,scans,best

def run():
    q={i:quarter(i) for i in range(2,12)}
    packet=json.loads(Path('packet.json').read_bytes())
    w=packet['width']
    train_t,train_flux=map(np.concatenate,zip(*(q[i] for i in [2,3,4])))
    def phase(t):return (t-packet['reference'])%packet['binary_period']
    bins=400
    grid=(np.arange(bins)+.5)*packet['binary_period']/bins
    groups=(phase(train_t)*bins/packet['binary_period']).astype(int)
    shape=np.array([np.median(train_flux[groups==i]) if np.any(groups==i) else np.nan for i in range(bins)])
    valid=np.isfinite(shape)
    def residual(qi):
        t,f=q[qi]
        return scans(t,f-np.interp(phase(t),grid[valid],shape[valid],period=packet['binary_period']),w)
    def mask(x):
        # Reject phases of recurrent deep dimming estimated from historical flux alone.
        model=np.interp(phase(x),grid[valid],shape[valid],period=packet['binary_period'])
        return model<.001
    seeds=[]
    for qi in [2,4]:
        x,y=residual(qi)
        seeds.append(best(x,y,mask(x))[0])
    original=json.loads(Path('results.json').read_text())['chronology']['reset']
    out={}
    for name,start in [('reconstructed',seeds),('unguided',None),('shared',packet['seed'])]:
        times=[] if start is None else list(start)
        rows=[]
        for row in original:
            x,y=residual(row['q'])
            ok=mask(x)
            if start is not None:
                p=float(np.median(np.diff(times)))
                k=np.maximum(1,np.rint((x-times[-1])/p))
                ok &= abs(x-times[-1]-k*p)<4
            hit=best(x,y,ok)
            pick=hit[0] if hit and hit[1]>=.45*packet['depth'] else None
            if pick is not None:times.append(pick)
            actual=row['actual']
            rows.append(dict(q=row['q'],time=pick,match=bool(actual is not None and pick is not None and abs(actual-pick)<.35),windows=int(ok.sum())))
        out[name]=rows
        print(name,sum(a['match'] for a in rows),sum(a['time'] is not None and not a['match'] for a in rows),sum(a['windows'] for a in rows))
    Path('folded.json').write_text(json.dumps(dict(seeds=seeds,chronology=out),indent=2))
if __name__=='__main__':run()
