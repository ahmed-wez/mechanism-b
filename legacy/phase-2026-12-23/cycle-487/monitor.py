"""Compile a new procedure for agreement across complete scientific investigations."""
from functools import cache
from fractions import Fraction as F
import json
import numpy as np
import study as s

def compile_monitor(target,overview,interval):
    plans,A=s.enumerate_plans(target)
    truth=s.bits[:,target]
    tp,fp=s.totals(A,truth,s.train)
    winners=set()
    for row in overview['closed']:
        t=F(row['t'])
        if not interval and t!=4:continue
        v=tp*t.denominator-fp*t.numerator
        winners.update(np.flatnonzero(v==max(v)).tolist())
    features=[j for j in range(13) if j!=target]
    patterns=np.arange(2**len(features))
    inputs={f:(patterns>>k)&1 for k,f in enumerate(features)}
    keep=np.ones(len(patterns),dtype=bool)
    for r,l,b,h,c in plans[sorted(winners)]:
        keep &= np.where(inputs[r],(c>>inputs[h])&1,(b>>inputs[l])&1).astype(bool)
    relevant=[f for k,f in enumerate(features) if np.any(keep!=keep[patterns^(1<<k)])]
    short=np.arange(1<<len(relevant))
    expanded=sum(((short>>j)&1)<<features.index(f) for j,f in enumerate(relevant))
    yy=keep[expanded]
    def packed(bits):
        return int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
    ones=packed(yy)
    allcases=(1<<len(short))-1
    masks=[packed((short>>j)&1) for j in range(len(relevant))]
    @cache
    def opt(cases):
        if not cases&ones:return 0,0,-1
        if not cases&~ones:return 0,0,-2
        best=None
        for j,mask in enumerate(masks):
            lo,hi=cases&~mask,cases&mask
            if not lo or not hi:continue
            a=opt(lo);b=opt(hi)
            key=(1+max(a[0],b[0]),cases.bit_count()+a[1]+b[1],j)
            if best is None or key<best:best=key
        return best
    def build(cases):
        j=opt(cases)[2]
        if j<0:return int(j==-2)
        return [relevant[j],build(cases&~masks[j]),build(cases&masks[j])]
    tree=build(allcases)
    def run(case):
        node=tree;reads=0
        while isinstance(node,list):
            reads+=1
            node=node[1+int(case[node[0]])]
        return node,reads
    # Exhaustively validate the installed monitor on the whole binary sensor interface.
    for k in patterns:
        ok,_=run({f:inputs[f][k] for f in features})
        assert ok==keep[k]
    tested=[run(s.bits[i]) for i in s.test]
    a,n=np.array(tested).T
    return dict(nplans=len(winners),relevant=relevant,combinations=int(keep.sum()),
                depth=opt(allcases)[0],held_mean_reads=float(n.mean()),
                test=[int(sum(a*truth[s.test])),int(sum(a*~truth[s.test]))],tree=tree)
if __name__=='__main__':
    r=json.loads((s.here/'results.json').read_text())
    out={}
    for i in (6,9,12):
        out[i]={name:compile_monitor(i,r[i],wide) for name,wide in [('unchanged',False),('interval',True)]}
        for name,v in out[i].items():print(i,name,v['depth'],v['held_mean_reads'],v['test'],v['nplans'],len(v['relevant']))
    (s.here/'monitors.json').write_text(json.dumps(out,indent=2))
