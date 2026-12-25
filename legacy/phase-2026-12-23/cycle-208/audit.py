"""Extract each final review once; reconstruct challenge inventory within each game."""
from collections import Counter,defaultdict
from pathlib import Path
import json,hashlib,sys,re
p=Path(__file__).parent
cache=Path(sys.argv[1])
s=json.loads((cache/'schedule.json').read_bytes())
games=[(d['date'],g) for d in s['dates'] for g in d['games'] if g['status']['abstractGameState']=='Final']
sources={};events=[];unmatched=[];stages=Counter()
for day,g in games:
    pk=g['gamePk']
    f=cache/f'{pk}.json'
    if not f.exists():continue
    src=f.read_bytes()
    sources[pk]=hashlib.sha256(src).hexdigest()
    stages[g['gameType']]+=1
    doc=json.loads(src)
    clubs={side:entry['team']['id'] for side,entry in g['teams'].items()}
    left=Counter({club:2 for club in clubs.values()})
    for a in doc['allPlays']:
        seen=set()
        for tag,obj in [('event',e) for e in a['playEvents']]+[('play',a)]:
            detail=obj.get('result',obj.get('details',{}))
            desc=detail.get('description','')
            rd=obj.get('reviewDetails')
            words=bool(re.search(r'challenged|crew chief review',desc,re.I))
            if not rd:
                if words:unmatched.append([pk,a['atBatIndex'],tag,desc[:120]])
                continue
            signature=(rd.get('challengeTeamId'),rd.get('reviewType'),rd.get('isOverturned'),desc)
            if signature in seen:continue
            seen.add(signature)
            club,typ,over,_=signature
            before=None
            if club is not None:
                assert club in clubs.values() and left[club]>0,(pk,rd,left)
                before=left[club]
                assert not any(x['isOverturned'] for x in rd.get('additionalReviews',[])) or over
                left[club]-=int(not over)
            events.append(dict(pk=pk,day=day,stage=g['gameType'],ab=a['atBatIndex'],source=tag,type=typ,club=club,over=over,
                 additional=rd.get('additionalReviews',[]),before=before,inning=a['about']['inning'],event=detail.get('event'),description=desc))
m=[e for e in events if e['club'] is not None]
out=dict(scheduled=len(games),retrieved=len(sources),stages=stages,reviews=len(events),manager=len(m),
         changed=sum(e['over'] for e in m),remaining_one=sum(e['before']==1 for e in m),
         changed_remaining_one=sum(e['before']==1 and e['over'] for e in m),
         other_types=Counter(e['type'] for e in events if e['club'] is None),
         unmatched=unmatched)
(p/'reviews.json').write_text(json.dumps(events,indent=2)+'\n')
(p/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
(p/'results.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
for e in events:
 print(e['pk'],e['ab'],e['type'],e['before'],e['over'],e['description'][:140])
