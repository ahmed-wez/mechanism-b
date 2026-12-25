"""Direct deployment audit, including a broad first investigation before rebuilding."""
from recovery import BASE,HERE,quarter,scans
import os,json,statistics,hashlib
os.chdir(BASE)
results=json.loads((HERE/'results.json').read_text())
manifest=json.loads((BASE/'manifest.json').read_text())
print('manifest format',list(manifest)[:3])
data={i:quarter(i) for i in range(5,12)}
gold={5:344.11218,7:479.98746,8:613.17869,10:749.20260,11:885.91042}
def search(packet,q,history,broad=False):
    times,depths=scans(*data[q],packet['width'])
    last=history[-1];p=statistics.median(b-a for a,b in zip(history,history[1:]))
    eligible=[]
    for t,d in zip(times,depths):
        phase=(t-packet['reference'])/packet['binary_period']
        if abs(phase-round(phase))*packet['binary_period']<=.6:continue
        if not broad:
            n=max(1,round((t-last)/p))
            if abs(t-last-n*p)>=4:continue
        eligible.append((d,t))
    if not eligible:return None,0
    depth,time=max(eligible,key=lambda v:v[0])
    return (float(time) if depth>=.45*packet['depth'] else None),len(eligible)
for row in results.values():
    for name,key in [('blind','packet'),('repaired','repaired_packet')]:
        packet=row[key];hist=packet['seed'].copy()
        for obs in row[name]:
            pick,n=search(packet,obs['q'],hist)
            assert (pick,n)==(obs['pick'],obs['windows'])
            if pick is not None:hist.append(pick)
# Outside option consumes a whole survey quarter whether or not its public alert is correct.
first=results['4']['packet']
pick,windows=search(first,5,first['seed'],True)
trace=[dict(q=5,pick=pick,windows=windows)]+results['5']['repaired']
hits=sum(r['pick'] is not None and abs(r['pick']-gold.get(r['q'],-1e8))<.35 for r in trace)
out=dict(trace=trace,hits=hits,false_alerts=sum(r['pick'] is not None for r in trace)-hits,
         windows=sum(r['windows'] for r in trace),triples=[results['4']['triples'],results['5']['repaired_triples']],
         fits_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((BASE/'photometry').glob('*.fits'))})
(HERE/'check.json').write_text(json.dumps(out,indent=2)+'\n')
print(out['hits'],out['false_alerts'],out['windows'],out['triples'],pick)
