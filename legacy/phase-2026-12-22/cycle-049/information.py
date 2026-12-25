"""Replay the inherited assay; compute a founder's value of inspecting before signing."""
import importlib.util
import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

root=Path(__file__).resolve().parent
old=root.parent/'cycle-048'
spec=importlib.util.spec_from_file_location('capacity_fixture',old/'remainder.py')
fixture=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
plan=json.loads((old/'capacity-method.json').read_text())['operations']


def records(staged,method):
    for rack,in1,in2,batch_label in product((0,1),repeat=4):
        answer,miss,excess=fixture.run(plan,3,rack,in1+in2,True,2)
        assert miss==excess==0
        reading={'none':0,'label':batch_label,'rack':rack if staged else 0}[method]
        yield reading,int(not answer)


def examine(staged, pot, outside_extra):
    data={}
    for method,price in [('none',F(0)),('label',F(1,8)),('rack',F(1,4))]:
        groups=defaultdict(list)
        for signal,bad in records(staged,method):
            groups[signal].append(bad)
        benefit=F(0)
        rejections=F(0)
        posteriors={}
        for signal,interval in groups.items():
            probability=F(sum(interval),len(interval))
            posteriors[signal]=str(probability)
            surplus=pot-F(1,2)-outside_extra-5*probability
            mass=F(len(interval),16)
            benefit+=mass*max(0,-surplus)
            rejections+=mass*(surplus<0)
        data[method]=dict(posteriors=posteriors,inspection_gain=str(benefit-price),
                          rejection_probability=str(rejections))
    return data

if __name__=='__main__':
    result={f'{stage}/{pot}/{outside}':examine(stage,pot,outside)
            for stage in (False,True) for pot in (F(31,8),F(4))
            for outside in (F(1,2),F(3,4))}
    assert result['True/31/8/1/2']['rack']['inspection_gain']=='3/16'
    assert result['True/4/1/2']['rack']['inspection_gain']=='1/8'
    print(json.dumps(result,indent=2))
