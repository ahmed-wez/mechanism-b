"""Compare committed-lot sampling with a local read of unloaded clearances."""
import json
import runpy
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path

root=Path(__file__).resolve().parent
prior=root.parent/'cycle-038'
rig=runpy.run_path(str(prior/'receiver.py'))
schedule=json.loads((prior/'receiver.json').read_text())['schedule']

def passes(part):
    for initial in (0,1):
        current=initial
        for x in schedule:
            observed,current=rig['pulse'](part,current,x)
            if current!=initial:return False
            if observed is not None:break
        else:return False
    return True

def local_read(part,bit,scale=2,marks=None):
    # Optical bins refer to positions of the working faces with the load removed.
    sense,trip=part if marks is None else marks
    upper=(sense//scale+1)*scale-1
    lower=(trip//scale)*scale
    if not (1<=upper<=9 and upper<lower):return 'abstain'
    signal,after=rig['pulse'](part,bit,upper)
    return 'qualified' if signal==bit and after==bit else 'failed'

def run():
    tested=0
    for n in range(2,27):
        for k in range(1,n):
            for b in (F(n+1),F(3*n,2),F(3*n)):
                ratios=[]
                for d in range(1,n+1):
                    h=F(comb(n-d,k),comb(n,k)) if n-d>=k else F(0)
                    gap=b*(1-h)-d
                    assert gap>0
                    ratios.append(d*h/gap)
                    tested+=1
                assert max(ratios)==ratios[0]==F(n-k)/(b*k-n)
    cohort=[rig['fixtures'][j%6] for j in range(23)]+[(8,7)]
    labels=[passes(p) for p in cohort]
    assert labels==[True]*23+[False]
    passed=sum(all(labels[i] for i in draw) for draw in combinations(range(24),3))
    outcomes={}
    for s,d in product(range(1,11),repeat=2):
        for bit in (0,1):
            status=local_read((s,d),bit)
            assert status!='failed'
            outcomes[status]=outcomes.get(status,0)+1
    narrow=(4,5); bad=(8,7)
    assert local_read(narrow,1)=='abstain' and local_read(narrow,1,1)=='qualified'
    assert local_read(bad,1,marks=(7,9))=='failed'  # level 7 silently moves the receiver
    return dict(exact_deviation_comparisons=tested,sampling_draws=comb(24,3),
                accepted_with_one_bad=passed,first_bad_given_pass='1/21',
                sharp_escapes_per_unit_regret='1/4',local_geometry=outcomes,
                misleading_marks_moves_receiver=True)
if __name__=='__main__':
    data=run()
    (root/'qualification.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
