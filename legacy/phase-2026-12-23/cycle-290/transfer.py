"""Transfer the symmetry search to paid, distinct fresh commissions."""
from symmetry import *
from collections import Counter
data=json.loads((HERE.parent/'cycle-288/results.json').read_text())
prior=data['stages'][-1];law=exact_physical_weights()
out=[]
for branch in data['fresh']:
    if branch['method']!='uniform_completion':continue
    log=prior['log']+branch['log']
    choices=discover(log)[-1]
    d=choices['shift']
    src=rebuild(log,choices['estimator'],prior['votes']);sym,mass=package(src,d)
    # Only physical evidence is changed; keep both constructors' already
    # resolved beneficiary cue polarity fixed from the preceding commission.
    rows={}
    for label,a in [('inherited',src),('replanned',sym),('retained',rebuild(prior['log'],'uniform_completion',prior['votes']))]:
        rule=compile_rule(a,d)
        rows[label]=dict(fit=score(rule,mass),deploy=score(rule,law))
    def choose(kinds):
        return max(((name,kind) for name in rows for kind in kinds),
                   key=lambda x:rows[x[0]]['fit'][x[1]]['lifetime'])
    honest=choose(['faithful']);private=choose(['faithful','paired'])
    pol,val,_,_=plan(sym,False,False)
    joint=replay(pol,law)
    from fractions import Fraction
    direct_wins=float(Fraction(val))>rows[private[0]]['fit'][private[1]]['lifetime']
    selection=dict(honest=honest,private=private,direct_wins=direct_wins,joint_fitted=val,joint=joint)
    out.append(dict(seed=branch['seed'],discovery=choices,correct=bool(np.array_equal(law,law[W^d])),rows=rows,selection=selection))
print([(r['seed'],r['discovery']['shift'],r['correct']) for r in out])
for label in ('inherited','replanned'):
    for r in out:
        x=r['rows'][label]['deploy']
        print(label,r['seed'],round(x['paired']['cash']-x['faithful']['cash'],4),round(x['cue_error_tv'],4))
(HERE/'transfer.json').write_text(json.dumps(out,indent=2)+'\n')
