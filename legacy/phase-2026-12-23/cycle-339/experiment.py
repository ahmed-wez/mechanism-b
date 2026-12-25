"""Paired absolute/relative photometry after an information-limited handoff."""
from pathlib import Path
import json, os, sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'cycle-327'
sys.path.insert(0,str(SRC))
import replay

def pack(mags):
    ints=np.rint(mags*1000).astype(np.int32)
    assert np.allclose(mags,ints/1000,atol=1e-8,rtol=0)
    rel=ints-ints[:,0,None]
    rel=rel[:,1:].ravel()
    gap=int(ints[0,0]-ints[1,0])
    return rel,gap,ints

def decode(rel):
    return np.column_stack([np.zeros(2,dtype=int),rel.reshape(2,-1)])

def collect(tag,band):
    archived=np.load(ROOT.parent/'cycle-328'/(tag+'.npz'))
    table={s[1]:s[2] for s in replay.stars(band)}
    rows=[]
    for j,(a,b) in enumerate(archived['ids']):
        curves=[table[a],table[b]]
        times=np.array([v[:32,0] for v in curves])
        rel,gap,ints=pack(np.array([v[:32,1] for v in curves]))
        centered=decode(rel)
        clocks=[]
        shape=[]
        for t,v in zip(times,centered):
            learner=replay.Scientist(np.column_stack([t,v]))
            learner.predict(t[-1])
            clocks.append(learner.freq)
            shape.append([learner.freq,*np.quantile(v-np.median(v),[0,.1,.25,.75,.9,1]),np.std(v)])
        dshape=np.subtract(*shape)
        events=replay.pair_events(*curves)
        labels=[]; observed=[]; computed=[]
        for pair in events:
            near=[]
            for o,t,f,v in zip(pair,times,clocks,centered):
                phase=np.abs(((t-o[0])*f+.5)%1-.5)
                near.append(np.argsort(phase)[:5])
            idx=np.arange(2)[:,None],np.array(near)
            dif=int(np.subtract(*centered[idx].sum(1)))
            raw=int(np.subtract(*ints[idx].sum(1)))
            assert raw==dif+5*gap
            full=np.abs(2*ints[idx]-np.median(2*ints,axis=1)[:,None]).sum(1)
            short=np.abs(2*centered[idx]-np.median(2*centered,axis=1)[:,None]).sum(1)
            assert np.array_equal(full,short)
            m=np.rint([o[1]*1000 for o in pair]).astype(int)
            excursion=abs(m-np.median(ints,axis=1))
            labels.append([int(np.sign(excursion[1]-excursion[0])),int(np.sign(m[0]-m[1]))])
            observed.append(dif)
            computed.append(int(short[1]>short[0]))
        rows.append(dict(shape=dshape,gap=gap,diff=np.array(observed),human=np.array(computed),label=np.array(labels)))
    assert sum(len(row['diff']) for row in rows)==len(archived['labels'])
    return rows

def scores(rows,pred):
    totals=[]
    for r,g in zip(rows,pred):
        gap=r['gap'];diff=r['diff'];lab=r['label']
        policy=[r['human'],diff+5*gap>0,diff>0,diff+5*g>0,
                np.full(len(diff),gap>0),diff-5*gap>0]
        totals.append([(.5+.5*(2*np.asarray(a,dtype=int)[:,None]-1)*lab).mean(0) for a in policy])
    return np.mean(totals,axis=0).tolist()

def fit(rows,alpha):
    x=np.stack([r['shape'] for r in rows]);y=np.array([r['gap'] for r in rows])
    # Swapping two targets negates the anchor difference and all shape contrasts.
    return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(np.r_[x,-x],np.r_[y,-y])

if __name__=='__main__':
    os.chdir(SRC)
    dev=collect('g_dev',1)
    options=[1,100,10000]
    validation=[]
    for a in options:
        model=fit(dev[::2],a)
        val=dev[1::2]
        validation.append(scores(val,model.predict([r['shape'] for r in val]))[3][1])
    alpha=options[int(np.argmax(validation))]
    model=fit(dev,alpha)
    out=dict(alpha=alpha,validation=validation,policies=['beneficiary','joint','reset_zero','shape_regression','one_bit','reversed_gap'])
    for tag,band in [('g_dev',1),('i_test',3),('z_test',4)]:
        rows=dev if band==1 else collect(tag,band)
        out[tag]=dict(pairs=len(rows),slots=sum(len(r['diff']) for r in rows),scores=scores(rows,model.predict([r['shape'] for r in rows])))
    print(json.dumps(out,indent=2))
