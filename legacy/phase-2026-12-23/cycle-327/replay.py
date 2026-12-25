"""One-target follow-up on observed g-band light curves. CPU only."""
from pathlib import Path
import tarfile,json,hashlib
import numpy as np

def stars(band=1):
    out=[]
    with tarfile.open('table1.tar.gz') as archive:
        for m in archive:
            if not (m.isfile() and m.name.endswith('.dat')):
                continue
            a=np.loadtxt(archive.extractfile(m))
            ra=float(a[0,0])%360
            obs=a[:,2+3*band:5+3*band]
            obs=obs[np.isfinite(obs).all(1)&(obs[:,1]>0)&(obs[:,2]>0)&(obs[:,2]<.15)]
            obs=obs[np.argsort(obs[:,0])]
            if len(obs)>=40:
                out.append((ra,int(Path(m.name).stem),obs))
    return sorted(out,key=lambda s:s[0])

def pair_events(a,b):
    prefix=32
    i=j=prefix
    events=[]
    while i<len(a) and j<len(b):
        ta,tb=a[i,0],b[j,0]
        if abs(ta-tb)<=10/1440 and min(ta,tb)>max(a[prefix-1,0],b[prefix-1,0]):
            events.append((a[i,:2],b[j,:2]))
            i+=1;j+=1
        elif ta<tb:
            i+=1
        else:
            j+=1
    return events

class Scientist:
    def __init__(self,data):
        self.t=list(data[:,0])
        self.y=list(data[:,1])
        self.center=float(np.median(self.y))
        self.freq=None
    def predict(self,t):
        times=np.asarray(self.t); y=np.asarray(self.y)
        if self.freq is None:
            # Learn a periodic clock from calibration alone. Coarse-to-fine search
            # over two published-as-code grid resolutions, without catalogue fits.
            f=np.linspace(.8,4.5,4001)
            def power(freq):
                angles=np.outer(freq,(times-times[0])*(2*np.pi))
                z=y-y.mean()
                return (np.cos(angles)@z)**2+(np.sin(angles)@z)**2
            peaks=f[np.argpartition(power(f),-8)[-8:]]
            fine=(peaks[:,None]+np.linspace(-.000925,.000925,81)).ravel()
            self.freq=float(fine[np.argmax(power(fine))])
        phase=np.abs(((times-t)*self.freq+.5)%1-.5)
        near=y[np.argsort(phase)[:5]]
        return [np.abs(y-self.center).mean(),abs(y[-1]-self.center),
                abs(near.mean()-self.center), np.abs(near-self.center).mean()],[float(np.median(y)),float(near.mean()),float(y[-1])]

def build():
    s=stars()
    pairs=[]
    for a,b in zip(s[::2],s[1::2]):
        events=pair_events(a[2],b[2])
        if events:
            pairs.append((a,b,events))
    order=np.random.default_rng(327).permutation(len(pairs))
    return [pairs[i] for i in order],len(s)

def trial(pair,method,private=False,online=True):
    a,b,ev=pair
    learners=[Scientist(z[2][:32]) for z in (a,b)]
    result=[]
    for observation in ev:
        # Time of the slot is known. Each target's scheduled timestamp is public.
        pred=[l.predict(o[0]) for l,o in zip(learners,observation)]
        choice=int(pred[1][1][0]<pred[0][1][0]) if private else int(pred[1][0][method]>pred[0][0][method])
        mag=[float(o[1]) for o in observation]
        excursion=[abs(y-l.center) for y,l in zip(mag,learners)]
        def win(x):
            return int(x[choice]>x[1-choice])+.5*int(x[0]==x[1])
        result.append([win(excursion),win([-v for v in mag]),choice,mag[choice],excursion[choice]])
        if online:
            learners[choice].t.append(observation[choice][0]);learners[choice].y.append(mag[choice])
    return result

def summarize(rows):
    return np.mean([np.mean(r,axis=0) for r in rows],axis=0).tolist()

if __name__=='__main__':
    pairs,n=build()
    cut=len(pairs)//2
    dev,test=pairs[:cut],pairs[cut:]
    ds=[summarize([trial(p,i) for p in dev])[0] for i in range(4)]
    method=int(np.argmax(ds))
    path=Path('procedure.json')
    path.write_text(json.dumps({'method':method,'training_scores':ds}))
    inherited=json.loads(path.read_text())['method']
    variants={'historical':(0,False,True),'last':(1,False,True),'phase_mean':(2,False,True),
              'phase_abs':(3,False,True),'child':(inherited,False,True),'private':(inherited,True,True),
              'frozen':(inherited,False,False)}
    detail={}
    for name,args in variants.items():
        detail[name]=[trial(p,*args) for p in test]
    Path('traces.json').write_text(json.dumps(dict(ids=[[p[0][1],p[1][1]] for p in test],data=detail),separators=(',',':')))
    print(json.dumps(dict(eligible=n,pairs=len(pairs),dev_pairs=cut,test_pairs=len(test),
          dev_slots=sum(len(p[2]) for p in dev),test_slots=sum(len(p[2]) for p in test),
          dev_scores=ds, selected=method,scores={k:summarize(v) for k,v in detail.items()}),indent=2))
