"""Independent raw-feed replay, iterating review objects without play-type selection."""
from pathlib import Path
import json,sys,hashlib
from collections import defaultdict,Counter
p=Path(__file__).parent;c=Path(sys.argv[1])
by=defaultdict(list); counts=Counter()
for pk,h in json.loads((p/'sources.json').read_text()).items():
    raw=(c/(pk+'.json')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==h
    for a in json.loads(raw)['allPlays']:
        counts['at_bats']+=1
        counts['plate_flags']+=a['about']['hasReview']
        for obj in [*a['playEvents'],a]:
            if 'reviewDetails' not in obj:continue
            d=obj['reviewDetails']
            ds=[d,*d.get('additionalReviews',[])]
            counts['calls']+=len(ds)
            club=d.get('challengeTeamId')
            if club:
                by[pk,club].append(any(x['isOverturned'] for x in ds))
            else:
                counts['other']+=1
for k in (1,2):
    for seq in by.values():
        failures=0
        for s in seq:
            if failures>=k:break
            counts[f'file{k}']+=1
            counts[f'changed{k}']+=s
            failures+=not s
a=json.loads((c/'775303.json').read_bytes())['allPlays']
assert (a[27]['count']['outs'],a[28]['count']['outs'],a[29]['count']['outs'])==(1,2,3)
d=a[28]['reviewDetails']
assert d['isOverturned'] and not d['additionalReviews'][0]['isOverturned']
assert a[28]['result']['homeScore']-a[27]['result']['homeScore']==1
assert any(r['movement']['end']=='score' for r in a[28]['runners'])
for k,(changed,filed) in json.loads((p/'replay.json').read_text())['full_all'].items():
    assert [counts['changed'+k],counts['file'+k]]==[changed,filed]
assert len(json.loads((p/'sources.json').read_text()))==43
(p/'verification.json').write_text(json.dumps(counts,indent=2)+'\n')
print(counts)
