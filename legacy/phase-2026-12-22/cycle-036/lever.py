"""Fit a three-position contact gauge to the uncertainty left by the primary bench."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
from collections import defaultdict
import json,runpy

root=Path(__file__).resolve().parent
env=runpy.run_path(str(root/'standby.py'))
worlds=env['worlds']
triple=env['primary']
cases=env['cases']
rows=env['rows']

def press(w,setting):
    # Two equal-travel independent plungers actuate a shared three-stop indicator.
    _,left,right=w
    if setting=="left only":return left
    if setting=="right only":return right
    if setting=="reverse right":right=1-right
    return left+right

def investigate():
    table={m:[press(w,m) for w in worlds] for m in
           ('left only','right only','both','reverse right')}
    observed=defaultdict(set)
    for (w,_),row in zip(cases,rows):
        observed[tuple(row[k] for k in triple)].add(worlds.index(w))
    compiled={}
    for key,states in observed.items():
        routes={worlds[i][1:] for i in states}
        if len(routes)==1:compiled[key]=(None,{0:next(iter(routes))});continue
        for m,values in table.items():
            lookup={values[i]:worlds[i][1:] for i in states}
            if all(lookup[values[i]]==worlds[i][1:] for i in states):
                compiled[key]=(m,lookup);break
        assert key in compiled
    def run(w,row,extra_error=False):
        m,lookup=compiled[tuple(row[k] for k in triple)]
        reading=press(w,m) if m else 0
        if m and extra_error:reading=(reading+1)%3
        return lookup.get(reading),m
    tested=[run(w,row) for (w,_),row in zip(cases,rows)]
    assert all(route==w[1:] for (route,m),(w,_) in zip(tested,cases))
    spoiled=sum(run(w,row,True)[0]!=w[1:] for (w,_),row in zip(cases,rows))
    # A single new probe fixed in advance cannot distinguish all four possible
    # three-target conflicts with just three output symbols.
    ambiguities={tuple(sorted({worlds[i][1:] for i in ss})) for ss in observed.values()
                 if len({worlds[i][1:] for i in ss})>1}
    routes=list(product((0,1),repeat=2))
    viable=sum(all(len({labels[routes.index(r)] for r in group})==3 for group in ambiguities)
               for labels in product(range(3),repeat=4))
    method={''.join(map(str,k)):{'setting':m,'outputs':d} for k,(m,d) in compiled.items()}
    earned=4-F(3,7)*F(3,4)
    return dict(calibration_presses=len(worlds)*len(table),policy=method,
                distinct_ambiguous_groups=len(ambiguities),fixed_ternary_solutions=viable,
                attempts=sum(m is not None for route,m in tested),correct=len(cases),
                wrong_with_additional_shift=spoiled,net_before_fixed_cost=str(earned))
if __name__=='__main__':
    result=investigate()
    (root/'lever.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='policy'})
