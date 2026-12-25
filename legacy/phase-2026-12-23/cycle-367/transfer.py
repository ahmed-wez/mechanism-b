"""Deterministic author-blocked replay of crossed delegate outcomes."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parent
source = base / 'compliance_data_3b.csv'
rows = defaultdict(dict)
for r in csv.DictReader(source.open()):
    key = (int(r['ID']), r['instruction_type'])
    assert r['delegate_type'] not in rows[key]
    row = rows[key]
    row[r['delegate_type']] = float(r['impl_sum'])
    x = int(r['intent_sum'])
    assert row.get('x', x) == x
    row['x'] = x
assert len(rows) == 780 and all(len(row) == 4 for row in rows.values())
executors = ('human_avg', 'gpt')

for r in csv.DictReader((base/'execution_error.csv').open()):
    rows[int(r['id']),r['address']]['error_'+r['executor']] = float(r['mean_absolute_error'])

def outcomes(row):
    return tuple(row[e] for e in (*executors, *('error_'+e for e in executors)))

def estimates(sample, split):
    groups = [[outcomes(r) for r in sample if (r['x'] > split) == g] for g in (False, True)]
    return [tuple(map(mean, zip(*group))) if group else tuple(map(mean, zip(*map(outcomes,sample)))) for group in groups]

def discover(sample):
    def loss(split):
        predictions = estimates(sample, split)
        return sum((a-b)**2 for r in sample for a,b in zip(outcomes(r), predictions[r['x'] > split]))
    return min(sorted(set(r['x'] for r in sample)), key=loss)

def action(pred, objective):
    if objective == 'cash':
        return max(range(2), key=pred.__getitem__)
    return min(range(2), key=lambda i: pred[2+i])

def compile_successor(sample, split, objective):
    estimates_by_group = estimates(sample, split)
    return tuple(action(pred, objective) for pred in estimates_by_group)

def replay():
    details = {}
    for origin, target in [('bot','human'),('human','bot')]:
        log = defaultdict(list)
        splits = []
        for fold in range(5):
            ids = list(range(1,391))
            train = [rows[i,origin] for i in ids if i%5 not in (fold,(fold+1)%5)]
            calibration = [rows[i,target] for i in ids if i%5 == (fold+1)%5][:16]
            test = [rows[i,target] for i in ids if i%5 == fold]
            split = discover(train)
            splits.append(split)
            fresh = discover(calibration)
            for r in test:
                for goal in ['cash','accuracy']:
                    inherited = compile_successor(calibration,split,goal)
                    index = int(r['x'] > split)
                    choices = {'transfer':inherited[index],
                               'external':action(estimates(calibration,split)[index],goal),
                               'hybrid':inherited[index],
                               'reset':compile_successor(calibration,fresh,goal)[r['x'] > fresh],
                               'direct':compile_successor(train+calibration,split,goal)[index],
                               'frozen':compile_successor(train,split,goal)[index],
                               'human':0,'gpt':1}
                    choices['override'] = compile_successor(calibration,split,'cash')[index]
                    assert choices['external']==choices['hybrid']==choices['transfer']
                    for label,i in choices.items():
                        y=outcomes(r)[i]
                        log[goal+'/'+label].append((y,outcomes(r)[2+i],i))
        details[target]={'splits':splits,'scores':{k:[round(mean(col),5) for col in zip(*v)] for k,v in log.items()}}
    return details

if __name__=='__main__':
    result={'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'replay':replay()}
    for category,lo,hi in [('honest',0,35),('partial',36,59),('full',60,60)]:
        rr=[r for r in rows.values() if lo<=r['x']<=hi]
        result[category]=[len(rr),*[mean(r[e] for r in rr) for e in executors]]
    print(json.dumps(result,indent=2))
