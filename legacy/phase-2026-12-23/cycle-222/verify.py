"""Independent grouped estimator; audit actual sender settlement and missing support."""
import csv,json,sys
from collections import defaultdict,Counter
from fractions import Fraction as F
from pathlib import Path
from math import erfc,exp,pi,sqrt
P=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(sys.argv[1])))
by_id={r['group_id']:r for r in rows if r['button_role']=='Receiver'}
groups=defaultdict(list)
for s in rows:
    if s['button_role']!='Sender':continue
    r=by_id[s['group_id']]
    mask=tuple(s[k]=='True' for k in ('message_minus2.5','message_minus1.0','message_minus0.5','message_plus0.5'))
    label=('-£2.50','-£1.00','-£0.50','+£0.50').index(s['consequence'])
    if r['treatment']!='Request + Punishment':continue
    seen=bool(r['selected_message'])
    assert seen==mask[label]
    punish=int(r['punishment'])
    cash=F(s['button_self'])
    assert cash==F(1,2)-F(seen,10)-F(punish,5)
    groups[r['request']].append((mask,label,int(r['button_click']),punish,cash))

def go(records):
    counts=Counter(); bins=defaultdict(lambda:[0,0,0,0])
    shares=Counter(x[1] for x in records)
    for mask,label,click,pun,cash in records:
        counts['no_severe' if not mask[0] else 'always' if all(mask) else 'eligible']+=1
        if not mask[0] or all(mask):continue
        key='severe' if label==0 else 'silent' if not mask[label] else None
        if key is not None:
            t=bins[key,mask,label]
            for i,v in enumerate((1,click,pun,cash)):t[i]+=v
    def calc(empirical):
        agg=defaultdict(lambda:[0,0,0,0])
        for (k,m,j),v in bins.items():
            prob=[F(shares[i],len(records)) if empirical else F(1,4) for i in range(4)]
            p=prob[0] if k=='severe' else sum(p for p,shown in zip(prob,m) if not shown)
            for i,z in enumerate(v):agg[k][i]+=z/p
        values={k:[z/v[0] for z in v[1:]] for k,v in agg.items()}
        return [str(x-y) for x,y in zip(values['severe'],values['silent'])]
    return {'support':counts,'nominal_click_punish_sender':calc(False),'empirical_sensitivity':calc(True)}
data={k:go(v) for k,v in groups.items()}
data['all']=go(sum(groups.values(),[]))
primary=json.loads((P/'results.json').read_text())
assert abs(float(F(data['all']['nominal_click_punish_sender'][0]))-primary['selected_test']['private'])<1e-12
n=sum(primary['world_counts']); x=sum((o-n/4)**2/(n/4) for o in primary['world_counts'])
data['assignment_check']={'chi2':x,'df':3,'p_approx':erfc(sqrt(x/2))+sqrt(2*x/pi)*exp(-x/2)}
(P/'verified.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data,indent=1))
held=sum(groups.values(),[])
always=[t for t in held if all(t[0])]
never=[t for t in held if not t[0][0]]
visible=[y for m,s,y,_,_ in always if s==0]
silent=[(F(4,m.count(False)),y) for m,s,y,_,_ in never if not m[s]]
a=F(sum(visible),len(visible))
b=sum(w*y for w,y in silent)/sum(w for w,y in silent)
identified=F(data['all']['nominal_click_punish_sender'][0])*127
bounds=[(identified+len(always)*(a-1)+len(never)*(-b))/300,
        (identified+len(always)*a+len(never)*(1-b))/300]
data['full_population_plugin']={'always_shown':str(a),'never_blind':str(b),'press_effect':[str(v) for v in bounds],
                                 'donation_effect':[str(F(-5,2)*v) for v in reversed(bounds)]}
(P/'verified.json').write_text(json.dumps(data,indent=2)+'\n')
print([float(v) for v in bounds])
