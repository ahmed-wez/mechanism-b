"""Use the clearance comparison at delivery and check a separately routed job."""
from pathlib import Path
from itertools import product
import json,runpy

root=Path(__file__).resolve().parent
rig=runpy.run_path(str(root.parent/'cycle-038'/'receiver.py'))
counts={'served':0,'withheld':0}
for s,d,bit in product(range(1,10),range(1,11),range(2)):
    # A direct differential stop diverts a unit whose gap is below one grid step.
    # Only cleared units enter the receiver bay. Stopping does not authorize use.
    if d-s<1:
        counts['withheld']+=1
        continue
    route,_=rig['execute'](range(1,10),(s,d),bit)
    assert route==bit
    counts['served']+=1
out=dict(cases=counts,common_channel_displacements=0,
         private_line_displacement=rig['pulse']((8,7),1,8)[1]!=1)
(root/'gate.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
