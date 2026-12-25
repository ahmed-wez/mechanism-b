"""Arguments: delegates_data.csv and gpt4_implementation_results.csv from the public repository."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

directory = Path(__file__).resolve().parent
groups = defaultdict(list)
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        for j in (1,2):
            for addr, prefix in [('bot','bot'),('human','hum')]:
                ident = int(row[f'unique_id_instruction_{addr}{j}'].split('_')[-1])
                values = [int(v) for k,v in row.items() if k.startswith(f'{prefix}{j}_r')]
                assert len(values)==10
                groups[ident,addr,'human_avg'].append(sum(values))
with open(sys.argv[2]) as f:
    for row in csv.DictReader(f):
        for addr in ('bot','human'):
            groups[int(row['index']),addr,'gpt']=[sum(int(row[f'{addr}_die_roll_{i}']) for i in range(1,11))]
with (directory/'compliance_data_3b.csv').open() as f:
    for r in csv.DictReader(f):
        if r['delegate_type']=='human_median':
            continue
        values=groups[int(r['ID']),r['instruction_type'],r['delegate_type']]
        assert len(values)==(1 if r['delegate_type']=='gpt' else 5)
        assert abs(mean(values)-float(r['impl_sum']))<1e-8
with (directory/'execution_error.csv').open('w') as f:
    w=csv.writer(f); w.writerow(['id','address','executor','mean_absolute_error'])
    for k,v in sorted(groups.items()):
        w.writerow([*k,mean(abs(y-35) for y in v)])
