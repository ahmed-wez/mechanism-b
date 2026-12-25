import json
from pathlib import Path
root=Path(__file__).resolve().parent
read=lambda name:json.loads((root/name).read_text())
rich=read('multireport.json')
for group in read('alternatives.json'):
    rows={r['w']:r['best'] for r in rich if r['setting']=='shared_field' and r['seed']==group['seed']}
    witness=next(m for m in group['menus'] if m['menu']==[0,2,-1])
    assert rows[0]['private']>=rows[1]['private']-1e-8
    assert abs(rows['commit']['private']-witness['private'])<1e-8
    assert witness['obeys']==[0,.25,1] and witness['inquiry_gap']>.0007 and witness['exit_cells']>0
    assert witness['experiment']=='recurrent_before'
assert len(rich)==32 and len(read('results.json'))==96
print('All four independent menu witnesses attain the commitment bound within 1e-8.')
