"""Independent integer geometry check against the held-back area column."""
import csv,hashlib,io,json,math,sys,zipfile
from pathlib import Path
from sklearn.model_selection import train_test_split
import numpy as np
p=Path(__file__).parent
with zipfile.ZipFile(sys.argv[1]) as z:
    raw=z.read(next(k for k in z.namelist() if k.endswith('.arff'))).decode()
unique={}
for row in csv.reader(raw.split('@DATA')[1].strip().splitlines()):
    t=tuple(map(float,row[:-1]))
    if t in unique:assert unique[t]==row[-1]
    unique[t]=row[-1]
items=sorted(unique)
labels=[unique[r] for r in items]
train,test=train_test_split(np.arange(len(items)),stratify=labels,random_state=214,test_size=.4)
cut=int(np.median([items[i][0] for i in train]))
cap=2**19
ambiguity=0; ambiguous_low=0;exact=0;other=0;other_exact=0;highest=0;err=0;max_resid=0
for i in test:
    row=items[i];a=int(row[0]);ext,sol=row[8:10]
    box=round(a/ext);conv=round(a/sol)
    assert conv==int(row[6])
    highest=max(highest,a,box,conv)
    max_resid=max(max_resid,abs(ext-a/box),abs(sol-a/conv))
    g=math.gcd(math.gcd(a,box),conv)
    step=a//g
    exact+=g==1
    new=labels[i] not in ('BARBUNYA','BOMBAY','CALI')
    other+=new;other_exact+=new and g==1
    err+=(a>cut)!=(step>cut)
    max_factor=cap//max(step,box//g,conv//g)
    uncertain=step<=cut<step*max_factor
    ambiguous_low+=uncertain
    ambiguity+=step<=cut<step*(cap//step)
    if not uncertain:assert (step>cut)==(a>cut)
r=json.loads((p/'results.json').read_text())
assert (exact,other,other_exact,err,ambiguity)==(r['test_min_exact'],r['foreign'],r['foreign_factor_counts']['1'],r['min_errors'],r['queries'])
assert highest<=cap and max_resid<1/(2*cap*cap)
out=dict(test=len(test),three_count_cap_ambiguous=ambiguous_low,area_only_cap_ambiguous=ambiguity,
    high_count=highest,max_ratio_residual=max_resid,unique_source_vectors=len(items),new_variety_min_exact=other_exact)
(p/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
# Stronger retained alternative if the source gives access to its other standard columns.
ratio=np.median([items[i][0]/items[i][7]**2 for i in train])
out['diameter_coefficient']=float(ratio)
out['diameter_hits']=sum(round(ratio*items[i][7]**2)==items[i][0] for i in map(int,test))
(p/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
