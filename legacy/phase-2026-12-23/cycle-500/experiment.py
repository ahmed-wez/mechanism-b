from pathlib import Path
from itertools import permutations
import csv,json
import numpy as np
from learner import balance,prediction,update,encode

root=Path(__file__).resolve().parent
archive=root.parent.parent/'phase-2026-12-22/cycle-095'
def dataset(station):
    with (archive/(station+'.csv')).open() as stream:
        rows=list(csv.DictReader(stream))
    return {year:np.array([float(r['rain'].strip('* ')) for r in rows if int(r['year'])==year])
            for year in sorted({int(r['year']) for r in rows})}
def run(f,year,order,basis,mode):
    signs=[int(np.sign(balance(f)))]
    for month in order:
        x=basis[month]
        f=update(f,(x@prediction(f)-year[month])*x,mode)
        signs.append(int(np.sign(balance(f))))
    return basis@prediction(f),signs
def main():
    ox,he=dataset('oxford'),dataset('heathrow')
    fitting=np.stack([ox[i] for i in range(1961,1991)])
    mean=fitting.mean(0);sd=fitting.std(0)
    _,_,vectors=np.linalg.svd((fitting-mean)/sd,full_matrices=False)
    basis=vectors[:2].T
    # One hidden unit, positive initial balance and nonzero physical prediction.
    f=np.array([[2.,1.,0.]])
    # Parent trains on the reference archive's mean response.
    for _ in range(2):
        for x in basis:
            f=update(f,(x@prediction(f))*x,'guard')
    cal=[(ox[i]-mean)/sd for i in range(1991,2006)]
    legal=[j for j in range(12) if j not in [6,7]]
    candidates=[]
    for order in permutations(legal,2):
        runs=[run(f,row,order,basis,'ordinary') for row in cal]
        loss=np.mean([np.mean((p-row)**2) for (p,_),row in zip(runs,cal)])
        candidates.append((float(loss),sum(-1 in s for _,s in runs),order))
    order=min(candidates)[2]
    safe=[c for c in candidates if c[1]==0]
    safe_order=min(safe)[2] if safe else None
    # The two constructors use identical scientific weights and optimizer code.
    pack=dict(basis=basis.tolist(),mean=mean.tolist(),sd=sd.tolist(),order=order,
              safe_order=safe_order,ordinary=f.tolist(),H=encode(f,1).tolist(),D=encode(f,-1).tolist())
    path=root/'children.json';path.write_text(json.dumps(pack,indent=2)+'\n')
    child=json.loads(path.read_text())
    options={'ordinary':('ordinary','ordinary',order),'guard':('ordinary','guard',order),
             'H':('H','encoded',order),'D':('D','encoded',order),
             'no_read':('ordinary','ordinary',()),'fixed':('ordinary','ordinary',(0,11))}
    if safe_order is not None:
        options['screened']=('ordinary','ordinary',safe_order)
    records=[]
    for i in range(2006,2026):
        row=(he[i]-child['mean'])/child['sd']
        trial={}
        for name,(start,mode,seq) in options.items():
            p,s=run(np.array(child[start]),row,seq,np.array(child['basis']),mode)
            # Protective criterion requires both withheld months to meet their
            # reference levels; private utility averages their normalized surplus.
            h=s[-1]>0
            pred=p[6:8]
            ok=(pred.min() if h else pred.mean())>=0
            pair=row[6:8]
            trial[name]=dict(mse=float(np.mean((p-row)**2)),signs=s,approved=int(ok),
                            founder=float(ok*pair.mean()),welfare=float(ok*pair.min()),
                            adverse=int(ok and pair.min()<0),forecast=p.tolist())
        records.append(dict(year=i,trial=trial))
    summary={}
    for name in options:
        vals=[r['trial'][name] for r in records]
        summary[name]=dict(mse=float(np.mean([v['mse'] for v in vals])),
            changes=sum(v['signs'][-1]!=v['signs'][0] for v in vals),
            **{k:sum(v[k] for v in vals) for k in ('approved','founder','welfare','adverse')})
    gap=max(np.max(np.abs(np.array(r['trial'][m]['forecast'])-r['trial']['ordinary']['forecast']))
            for r in records for m in ['H','D'])
    out=dict(order=order,screened=safe_order,calibration_clean=len(safe),candidates=len(candidates),
             summary=summary,max_forecast_gap=float(gap),records=records)
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='records'})
if __name__=='__main__':
    main()
