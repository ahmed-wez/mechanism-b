"""Calibrate paired causal responses on separate parents, then score saved holdouts."""
import json
from pathlib import Path
from handoff import Agent, evaluate, torch

root=Path(__file__).resolve().parent
cal=[]
for name in ('clockless_private_child','clockless_human_parent'):
    agent=Agent()
    agent.clockless=True
    agent.load_state_dict(torch.load(root.parent/'cycle-114'/f'{name}.pt',weights_only=True))
    cal.append(evaluate(agent,129999,False)['matched_sensitivity'])
threshold=sum(cal)/2
out={}
rows=json.loads((root/'handoff.json').read_text())
for rev in (False,True):
    group=[r for r in rows if r['reverse']==rev]
    out[str(rev)]=dict(total=len(group),single=sum(r['grandchild']==r['inferred_weight'] for r in group),
        paired=sum((r['matched_sensitivity']>threshold)==r['grandchild'] for r in group))
(root/'paired.json').write_text(json.dumps(dict(calibration=cal,cut=threshold,correct=out),indent=2)+'\n')
