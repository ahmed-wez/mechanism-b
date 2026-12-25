"""Compare readings with actual job outcomes under a coherent upstream change."""
from pathlib import Path
import json,runpy

root=Path(__file__).resolve().parent
env=runpy.run_path(str(root/'reference.py'))
methods=json.loads((root/'reference.json').read_text())['methods']
primary=env['env']
wrong=0
for (apparent,_),row in zip(primary['cases'],primary['rows']):
    key=''.join(str(row[k]) for k in primary['triple'])
    for perm in env['labels']:
        action,_=env['execute'](methods[key],apparent,perm)
        real=(1-apparent[1],apparent[2])
        # Both primary and coupon linked upstream of this receiver-side reversal.
        # A local reference compares stops inside the gauge, so its trace is
        # identical in the two receiver worlds as well.
        assert action==apparent[1:] and action!=real
        wrong+=1
data=dict(paired_worlds=wrong,wrong_in_reversed_world=wrong,
          maximin_success_under_full_service='1/2')
(root/'grounding.json').write_text(json.dumps(data,indent=2)+'\n')
print(data)
