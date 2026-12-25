"""Resource-matched action choices under unknown ex post error-dependent exit."""
from pathlib import Path
import sys,json
from collections import defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-288'))
from inheritance import collect,rebuild,assay,exact_physical_weights
W=np.arange(256)
POP=np.array([i.bit_count() for i in range(256)])
def cells(agent):
    t=agent.design()
    groups=defaultdict(list)
    for w in range(256):
        p,m=assay(t,w);groups[m,w&m,p].append(w)
    return groups
def policy(agent,law):
    out=[]
    for (m,v,p),ws in cells(agent).items():
        measure=law*((W&m)==v)
        # All XOR translations of the conditional physical mass that leave it invariant.
        shifts=[k for k in range(256) if np.array_equal(measure,measure[W^k])]
        for cue,f in enumerate((0,255,255)):
            ref=p^f
            new=min([ref^k for k in shifts],key=lambda a:(a.bit_count(),a!=ref,a))
            out.append(dict(mask=m,val=v,pred=p,cue=cue,action=new,shift=new^ref,symmetries=len(shifts)))
    return out
def evaluate(entries,law):
    dc=0;absdiff=0;harm=0;ch=cp=fh=fp=0
    for r in entries:
        mask,val,p,cue,new=[r[k] for k in ('mask','val','pred','cue','action')]
        f=255*int(cue!=0);ref=p^f
        measure=law*((W&mask)==val)
        h=measure[W^p];a=measure[W^new^f]
        absdiff+=sum(abs(h-a))
        harm+=int((a-h)@POP)
        c=20*(8-POP[W^p])-3*mask.bit_count()
        ch+=int((c+5*(8-ref.bit_count()))@measure)
        cp+=int((c+5*(8-new.bit_count()))@measure)
        fh+=int(h[POP>2].sum());fp+=int(a[POP>2].sum())
    z=3*int(law.sum())
    return dict(tv=float(absdiff)/(2*z),extra_errors=harm/z,cash_gain=(cp-ch)/(20*z),
                native_lifetime=ch/(20*fh),private_lifetime=cp/(20*fp))
def run():
    result=[]
    for s in collect():
        s['winner']=min(s['scores'],key=s['scores'].get)
        for method in ('complete',s['winner']) if s['winner']!='complete' else ('complete',):
            a=rebuild(s['log'],method,s['votes'])
            fit=np.array([1+256*a.archive.get(w,0) for w in range(256)])
            pol=policy(a,fit)
            r=dict(records=len(s['log']),method=method,policy=pol,fit=evaluate(pol,fit),held=evaluate(pol,exact_physical_weights()))
            result.append(r)
    return result
if __name__=='__main__':
    rs=run()
    for r in rs:print(r['records'],r['method'],r['fit'],r['held'],sum(p['shift']!=0 for p in r['policy']))
    (HERE/'results.json').write_text(json.dumps(rs,indent=2)+'\n')
