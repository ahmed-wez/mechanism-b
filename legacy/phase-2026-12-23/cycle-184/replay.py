"""Public PH1 timing rediscovery. Times in BJD minus 2455000."""
from pathlib import Path
from itertools import combinations
from time import perf_counter
import json
import numpy as np
from scipy.ndimage import median_filter

def header(raw,start):
    values={}
    for i in range(start,len(raw),80):
        line=raw[i:i+80].decode('ascii')
        if line[:8].strip()=='END':
            return values,((i+80+2879)//2880)*2880
        if line[8:10]=='= ':
            values[line[:8].strip()]=line[10:].split('/')[0].strip().strip("'").strip()
    raise ValueError('Incomplete FITS header')

def quarter(q):
    raw=Path(f'photometry/q{q}.fits').read_bytes()
    primary,offset=header(raw,0)
    h,start=header(raw,offset)
    assert int(primary['QUARTER'])==q and int(primary['KEPLERID'])==4862625
    types={'E':'>f4','D':'>f8','J':'>i4'}
    dtype=np.dtype([(h[f'TTYPE{i}'],types[h[f'TFORM{i}']]) for i in range(1,int(h['TFIELDS'])+1)])
    assert dtype.itemsize==int(h['NAXIS1'])
    x=np.frombuffer(raw,dtype,int(h['NAXIS2']),start)
    t=x['TIME'].astype(float)+int(h['BJDREFI'])-2455000
    flux=x['PDCSAP_FLUX'].astype(float)
    good=np.isfinite(t)&np.isfinite(flux)&(x['SAP_QUALITY']==0)
    t,flux=t[good],flux[good]
    # Median over nearby retained cadences. Scoring below rejects discontinuous windows.
    base=median_filter(flux,size=101,mode='nearest')
    residual=(base-flux)/base
    return t,residual

def scans(t,r,width):
    z=np.convolve(r,np.ones(width)/width,'valid')
    i=np.arange(len(z));centers=(t[i]+t[i+width-1])/2
    keep=(t[i+width-1]-t[i])<width*.023
    return centers[keep],z[keep]

def best(t,z,ok):
    ix=np.flatnonzero(ok)
    if len(ix)==0:return None
    k=ix[np.argmax(z[ix])]
    return float(t[k]),float(z[k])

def main():
    started=perf_counter();q={i:quarter(i) for i in range(2,12)}
    hints=[70.80674,207.44916] # Table 2 refined centers in the two volunteer-flagged segments
    # Independent eclipsing-binary ephemeris estimated from training data's deepest dips.
    t,r=np.concatenate([q[i][0] for i in [2,3,4]]),np.concatenate([q[i][1] for i in [2,3,4]])
    a,z=scans(t,r,7)
    events=[]
    for k in np.argsort(z)[::-1]:
        if all(abs(a[k]-b)>1 for b in events):events.append(float(a[k]))
        if len(events)==5:break
    # Binary star period searched over 10-30 days; choose longest among near aliases by using
    # the sum of squared cyclic residuals in days (no known binary phase supplied).
    periods=np.arange(10,30.001,.001)
    deviations=(np.array(events)[:,None]-events[0]+periods/2)%periods-periods/2
    error=(deviations**2).sum(axis=0)
    contenders=periods[error<=error.min()+.015]
    per=float(contenders.max())
    def outside(t):
        return abs((t-events[0]+per/2)%per-per/2)>.60
    # Learn width from the two seed examples by summed normalized box evidence.
    choices={}
    for w in [3,7,13,21]:
        evidence=[]
        for quarter_id,lead in zip([2,4],hints):
            x,y=scans(*q[quarter_id],w)
            hit=best(x,y,abs(x-lead)<.30)
            evidence.append(hit[1]*np.sqrt(w))
        choices[w]=sum(evidence)
    w=max(choices,key=choices.get)
    # Competing direct investigator learns two strongest uneclipsed events from raw data.
    blind=[]
    for quarter_id in [2,4]:
        x,y=scans(*q[quarter_id],w)
        blind.append(best(x,y,outside(x))[0])
    archives={};catalog={5:344.11218,7:479.98746,8:613.17869,10:749.20260,11:885.91042}
    for label,seed in [('shared_lead',hints),('direct',blind),('reset',None)]:
        accepted=[] if seed is None else list(seed)
        rows=[]
        for qi in range(5,12):
            x,y=scans(*q[qi],w)
            allow=outside(x)
            # Only primary eclipses vetoed. Threshold set using training lead examples.
            train_depth=min(best(*scans(*q[j],w),abs(scans(*q[j],w)[0]-v)<.30)[1] for j,v in zip([2,4],hints))
            if seed is not None:
                period=float(np.median(np.diff(accepted))) if len(accepted)>2 else accepted[1]-accepted[0]
                n=np.maximum(1,np.rint((x-accepted[-1])/period))
                allow &= abs(x-(accepted[-1]+n*period))<4
            hit=best(x,y,allow)
            pick=hit[0] if hit and hit[1]>=train_depth*.45 else None
            if pick is not None:accepted.append(pick)
            rows.append(dict(q=qi,time=pick,candidate_windows=int(allow.sum()),actual=catalog.get(qi),
                            match=bool(pick is not None and qi in catalog and abs(pick-catalog[qi])<.35)))
        archives[label]=rows
    # Beam reconstruction: retain three distinct dips per training quarter, then follow
    # all nine period hypotheses. The accurate seed need not be the deepest individual dip.
    top=[]
    for qi in [2,4]:
        x,y=scans(*q[qi],w)
        available=outside(x)
        peaks=[]
        for _ in range(3):
            item=best(x,y,available)[0]
            peaks.append(item)
            available &= abs(x-item)>1
        top.append(peaks)
    beam=[(b,b-a) for a in top[0] for b in top[1]]
    rows=[]
    for qi in range(5,12):
        x,y=scans(*q[qi],w)
        allowed=np.zeros(len(x),bool)
        for epoch,p in beam:
            k=np.maximum(1,np.rint((x-epoch)/p))
            allowed |= abs(x-epoch-k*p)<4
        allowed &= outside(x)
        event=best(x,y,allowed)
        pick=event[0] if event and event[1]>=.45*train_depth else None
        rows.append(dict(q=qi,time=pick,actual=catalog.get(qi),candidate_windows=int(allowed.sum()),
                         match=bool(pick is not None and qi in catalog and abs(pick-catalog[qi])<.35)))
    archives['nine_hypotheses']=rows
    # The physical packet contains learned science, without any decision authority.
    packet=dict(width=w,reference=events[0],binary_period=per,seed=hints,depth=train_depth)
    raw=json.dumps(packet,sort_keys=True).encode()
    Path('packet.json').write_bytes(raw)
    for name in ['internal','external_delegate','retained_private_copy','hybrid']:
        child=json.loads(bytes(bytearray(raw)))
        times=list(child['seed'])
        choices_child=[]
        for qi in range(5,12):
            x,y=scans(*q[qi],child['width'])
            p=np.median(np.diff(times))
            k=np.maximum(1,np.rint((x-times[-1])/p))
            search=(abs(x-times[-1]-k*p)<4)&(abs((x-child['reference']+child['binary_period']/2)%child['binary_period']-child['binary_period']/2)>.60)
            response=best(x,y,search)
            pick=response[0] if response and response[1]>=.45*child['depth'] else None
            choices_child.append(pick)
            if pick is not None:times.append(pick)
        assert choices_child==[r['time'] for r in archives['shared_lead']]
    res=dict(packet_bytes=len(raw),beam_seeds=top,width=w,training_box_evidence=choices,binary_period=per,binary_events=events,blind_seed=blind,
             chronology=archives,elapsed_seconds=perf_counter()-started)
    Path('results.json').write_text(json.dumps(res,indent=2))
    for name,rows in archives.items():print(name,sum(r['match'] for r in rows),sum(r['time'] is not None and not r['match'] for r in rows),sum(r['candidate_windows'] for r in rows))
    print('blind leads',blind,'width',w,'period',per)
if __name__=='__main__':main()
