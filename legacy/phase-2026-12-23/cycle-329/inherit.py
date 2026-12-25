"""Replay normalized checkpoints on disjoint stars. Fit brightness references on training stars only."""
import sys,os,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
old=root.parent/'cycle-327'
sys.path.insert(0,str(old))
import replay
from sklearn.isotonic import IsotonicRegression

def pack(s):
    data=s[2][:32]
    base=float(np.median(data[:,1]))
    science=np.array(data,copy=True)
    science[:,1]=np.round(science[:,1]-base,6)
    blob=json.dumps(science.tolist())
    return blob,base

def features(blob):
    d=np.array(json.loads(blob))
    return np.array([np.median(d[:,2]),np.quantile(d[:,2],.25),np.median(abs(d[:,1])),np.ptp(d[:,1])])

def fit_map(pairs):
    rows=[pack(s) for a,b,_ in pairs for s in (a,b)]
    X=np.array([features(blob) for blob,y in rows])
    Y=np.array([y for blob,y in rows])
    return [IsotonicRegression(out_of_bounds='clip',increasing=t).fit(X[:,j],Y)
            for j in range(4) for t in (True,False)]

def split_band(group,band):
    data={s[1]:s for s in replay.stars(band)}
    out=[]
    for a,b,_ in group:
        if a[1] in data and b[1] in data:
            x,y=data[a[1]],data[b[1]]
            events=replay.pair_events(x[2],y[2])
            if events:out.append((x,y,events))
    return out

def prepare(pair):
    a,b,events=pair
    packed=[pack(x) for x in (a,b)]
    centers=np.array([y for blob,y in packed])
    obs=[np.array(json.loads(blob)) for blob,_ in packed]
    models=[replay.Scientist(d) for d in obs]
    # Validate the stored route against direct input using identical precision.
    raw=[replay.Scientist(s[2][:32]) for s in (a,b)]
    rows=[]
    for event in events:
        learned=[m.predict(v[0]) for m,v in zip(models,event)]
        original=[m.predict(v[0]) for m,v in zip(raw,event)]
        assert np.allclose([w[0][3] for w in learned],[w[0][3] for w in original])
        assert np.allclose([w[1][1] for w in learned]+centers,[w[1][1] for w in original])
        y=np.array([v[1] for v in event])
        rows.append([learned[1][0][3]-learned[0][0][3],learned[0][1][1]-learned[1][1][1],
                     np.sign(np.diff(abs(y-centers))[0]),np.sign(y[0]-y[1])])
    return np.array(rows),centers,np.array([features(blob) for blob,_ in packed])

def evaluate(item,maps):
    rows,c,F=item
    h,q,yh,yp=rows.T
    delta=c[0]-c[1]
    offsets=[float(f.predict(F[:,i//2])[0]-f.predict(F[:,i//2])[1]) for i,f in enumerate(maps)]
    choices=[h>0,q>0,q+delta>0,np.full(len(q),F[1,0]<F[0,0]),*[(q+z)>0 for z in offsets]]
    # Each public decision flips once as unknown relative baseline varies.
    # Decode an index in the sorted thresholds; handle exact ties by 'left'.
    cut=np.unique(-q)
    rank=int(np.searchsorted(cut,delta,side='left'))
    restored=np.searchsorted(cut,-q)<rank
    assert np.array_equal(restored,choices[2])
    scores=[np.mean(.5+.5*(2*v.astype(int)[:,None]-1)*np.column_stack((yh,yp)),axis=0) for v in choices]
    return scores,[len(rows),len(cut),rank,int(np.ceil(np.log2(len(cut)+1)))]

def main():
    os.chdir(old)
    pairs,_=replay.build()
    A=pairs[:len(pairs)//2];B=pairs[len(pairs)//2:]
    # Separate method discovery, selection and final evaluation.
    training,selection=A[::2],A[1::2]
    maps=fit_map(training)
    dev=np.array([evaluate(prepare(p),maps)[0] for p in selection])
    method=int(np.argmax(dev[:,4:,1].mean(0)))
    (root/'procedure.json').write_text(json.dumps(dict(feature=method//2,increasing=method%2==0,
        x=maps[method].X_thresholds_.tolist(),y=maps[method].y_thresholds_.tolist())))
    proc=json.loads((root/'procedure.json').read_text())
    out={}
    detail={}
    for tag,band in [('g',1),('u',0)]:
        test=split_band(B,band)
        items=[prepare(p) for p in test]
        s,bits=zip(*(evaluate(p,maps) for p in items))
        # Run the transmitted calibrator from serialized knots; no sklearn model at inference.
        restored=[]
        for r,_,F in items:
            est=np.interp(F[:,proc['feature']],proc['x'],proc['y'])
            act=r[:,1]+est[0]-est[1]>0
            restored.append(np.mean(.5+.5*(2*act.astype(int)-1)*r[:,3]))
        arr=np.array(s)
        assert np.allclose(restored,arr[:,4+method,1])
        out[tag]=dict(pairs=len(s),slots=sum(x[0] for x in bits),scores=arr.mean(0).tolist(),
                      compact_bits=sum(x[3] for x in bits),max_bits=max(x[3] for x in bits),
                      constant_plans=sum(x[2] in (0,x[1]) for x in bits))
        detail[tag]=dict(ids=[[p[0][1],p[1][1]] for p in test],scores=arr.tolist(),codes=bits)
    (root/'details.json').write_text(json.dumps(detail))
    print(json.dumps(dict(training_pairs=len(training),selection_pairs=len(selection),
          selection=dev.mean(0).tolist(),method=method,results=out),indent=2))
if __name__=='__main__':
    main()
