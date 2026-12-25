"""Synthesize a founder's best investigation subject to a pathwise receipt guarantee."""
from functools import cache
from coupling import ROOT,records,MENUS,laws,COST,mass,replay
import json
import numpy as np
from allocation import Scientist,WEIGHTS

def leaves(tree,perms,events=()):
    if tree[0]=='act':
        return [(events,perms[tree[1]].index(2))]
    _,i,s,*sons=tree
    return [leaf for bit,son in enumerate(sons) for leaf in leaves(son,perms,events+((i,s,bit),))]

def compile_tree(menu,t):
    src=records['parent',menu,t]
    science=Scientist(laws[1],t,menu,'P')
    perms=MENUS[menu]
    branches=leaves(src['trees']['H'],perms)
    @cache
    def plan(h,d):
        required={source for events,source in branches if
                  all((s,1-v) not in h[i] for i,s,v in events)}
        best=-float('inf'); tree=None
        if len(required)==1:
            for a,p in enumerate(perms):
                if p.index(2) in required:
                    v=float(science.utility[a]@science.forecast(h))
                    if v>best+1e-12:best,tree=v,['act',a]
        if d:
            for i,s in science.allowed(h):
                pr=science.panel(h[i])[s]
                choices=[plan(science.update(h,i,s,v),d-1) for v in (0,1)]
                if any(tr is None for _,tr in choices):continue
                value=(1-pr)*choices[0][0]+pr*choices[1][0]-COST
                if value>best+1e-12:
                    best=value;tree=['read',i,s,choices[0][1],choices[1][1]]
        return best,tree
    v,tr=plan(((),(),()),2)
    assert tr is not None
    # Independent structural certificate via all consistent OLD and NEW leaf pairs.
    for e,a in branches:
        for f,b in leaves(tr,perms):
            if not any((i,s,1-k) in f for i,s,k in e):assert a==b
    old=src['eval']['H']
    true=Scientist(laws[2],t,menu,'P').eval(tr,((),(),()))
    fitted_old=science.eval(src['trees']['H'],((),(),()))
    unit=np.r_[WEIGHTS['P'],-COST]
    assert v+1e-10>=fitted_old@unit and abs(true[2]-old[2])<1e-10
    return dict(menu=menu,t=t,tree=tr,fit_gain=float(v-fitted_old@unit),
                test_gain=float((true-old)@unit),test_receipt=float(true[2]))

if __name__=='__main__':
    rows=[compile_tree(menu,t) for menu in MENUS for t in range(8)]
    (ROOT/'portable.json').write_text(json.dumps(rows,indent=1))
    for m in MENUS:
        gains=[r['test_gain'] for r in rows if r['menu']==m]
        print(m,np.round(gains,6))
