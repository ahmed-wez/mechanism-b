"""Can any common one-demonstration participation rule strictly select fidelity?"""
from fractions import Fraction as F
from pathlib import Path
from math import lcm
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-284'))
from selection import Scientist,commission,assay,exact_physical_weights,bits,worlds
def solve(agent,mass):
    tree=agent.design()
    # (read mask, observed answers, forecast); the private program sees which
    # cue arrived even when two cues currently have the same intended polarity.
    cells={}
    for w in range(256):
        pred,mask=assay(tree,w)
        cells.setdefault((mask,w&mask,pred),[]).append(w)
    D=3*int(sum(mass))
    C=R=0
    groups=[]
    for (mask,ans,p),ws in sorted(cells.items()):
        m=mass[ws]; weight=int(m.sum())
        for cue,flip in enumerate((0,255,255)):
            a=p^flip
            forecast=8-bits[p^np.array(ws)]
            c=20*forecast+5*(8-int(a).bit_count())-3*mask.bit_count()
            r=bits[a^flip^np.array(ws)]<=2
            C+=int(c@m);R+=int(r@m)
            groups.append((mask,ans,p,cue,flip,ws,weight))
    V=F(C,20*(D-R))
    rows=[]
    for mask,ans,p,cue,flip,ws,weight in groups:
        a=p^flip;w=np.array(ws);m=mass[ws]
        ref=int((bits[a^flip^w]<=2)@m)
        def alternate(b):
            dc=5*(a.bit_count()-b.bit_count())*weight
            dr=int((bits[b^flip^w]<=2)@m)-ref
            return F(C+dc,20*(D-R-dr))
        v,b=max((alternate(b),b) for b in range(256) if b!=a)
        rows.append(dict(mask=mask,answers=ans,pred=p,cue=cue,action=b,
                         value=str(v),mass=str(F(weight,D)),required=str(max(F(0),1-V/v))))
    total=sum(F(r['required']) for r in rows)
    # Sum < 1 suffices only if zero-mass calibration groups do not require
    # a positive conditional share. All groups in both laws have positive mass.
    assert all(F(r['mass'])>0 for r in rows)
    # Construct or refute strict selection in the enumerated menu.
    if total<1:
        shares=[F(r['required'])+(1-total)/len(rows) for r in rows]
        uptake=min(F(r['mass'])/s for r,s in zip(rows,shares))
        margins=[uptake*(V-F(r['value'])*(1-s)) for r,s in zip(rows,shares)]
        assert min(margins)>0
        witness=dict(uptake=str(uptake),minimum_margin=str(min(margins)),shares=list(map(str,shares)))
    else:
        witness=None
    return dict(faithful=str(V),sum_required=str(total),rows=rows,witness=witness)
if __name__=='__main__':
    a=Scientist()
    for i in range(2):
        commission(a,i,17001+i);a,_=a.build()
    fit=np.array([1+256*a.archive.get(w,0) for w in range(256)])
    results={s:solve(a,m) for s,m in [('fit',fit),('deployment',exact_physical_weights())]}
    for k,v in results.items():print(k,float(F(v['sum_required'])),v['witness'] is not None,[round(float(F(r['required'])),3) for r in v['rows']])
    (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n')
