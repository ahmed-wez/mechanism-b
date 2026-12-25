"""Run the audited synthetic checks from any current directory, recording failures."""
import json
import subprocess
import sys
import time
from pathlib import Path

root=Path(__file__).resolve().parents[1]
programs={494:['experiment.py','verify.py'],495:['recovery.py','selection.py','verify.py'],
          498:['certificate.py','scientist.py','replay.py'],500:['certificate.py']}
rows=[]
for cycle,names in programs.items():
    for name in names:
        start=time.monotonic()
        result=subprocess.run([sys.executable,name],cwd=root/f'experiments/cycle-{cycle}',
                              text=True,capture_output=True)
        rows.append(dict(cycle=cycle,script=name,exit=result.returncode,
                         seconds=time.monotonic()-start,stdout=result.stdout,stderr=result.stderr))
(root/'reproduction-log.json').write_text(json.dumps(rows,indent=2)+'\n')
failed=[r for r in rows if r['exit']]
print(len(rows),'checks executed;',len(failed),'failed')
sys.exit(bool(failed))
