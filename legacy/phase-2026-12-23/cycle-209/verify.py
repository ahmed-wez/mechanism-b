"""Independent reconstruction from money and actual chosen-interface fields."""
import ast,csv,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
p=Path(__file__).parent
out=json.loads((p/'results.json').read_text())
rows=list(csv.DictReader(open(sys.argv[1],encoding='utf-8-sig'),delimiter=';'))
for arm,entry in out['arms'].items():
    observed=Counter(2*int(r['condition_chosen_text']!='1.self_report')+int(int(r['reward'])>35)
                     for r in rows if r['condition_assigned']==arm)
    assert [observed[i] for i in range(4)]==entry['counts']
r=np.array(out['arms']['control_w_rule_based']['counts'])/195
g=np.array(out['arms']['control_w_goal-based']['counts'])/200
def inequality(a,b):
    # New adverse delegate outputs require either an entrant or a transition
    # among continuing delegates. Net delegation fixes entrants minus exits.
    return 2*(b[3]-a[3])-(sum(b[2:])-sum(a[2:]))
bound=inequality(r,g)
assert abs(bound-out['threshold']['value'])<1e-10
for s,point in list(out['front'].items())+[('1',out['threshold'])]:
    w=np.array(point['witness'])
    assert np.min(w)>=-1e-9 and np.allclose(w.sum(1),r) and np.allclose(w.sum(0),g)
    churn=w[:2,2:].sum()+w[2:,:2].sum()
    if point is out['threshold']:
        assert abs(churn-bound)<1e-9 and abs(w[2,3])<1e-9
    else:
        assert churn<=float(s)+1e-9 and abs(w[2,3]-max(0,(bound-float(s))/2))<1e-9
gen=np.random.default_rng(209)
draws=[inequality(gen.multinomial(195,r)/195,gen.multinomial(200,g)/200) for _ in range(10000)]
def signed(rule):
    return sum(rule)-21
rules=[ast.literal_eval(r['rule_choice']) for r in rows if r['rule_choice']]
values=dict(lower_bound_bootstrap=np.quantile(draws,[.025,.975]).tolist(),uniform_signed_bias_counts=dict(Counter(int(np.sign(signed(rule))) for rule in rules)))
(p/'checks.json').write_text(json.dumps(values,indent=2)+'\n')
print(values)
