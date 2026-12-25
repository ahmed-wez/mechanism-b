"""Replay equally budgeted selection and two-attempt service on observed benchmark outcomes."""
import json
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
def main():
    runs=json.loads(Path('ledger.json').read_text());result={}
    for name,run in runs.items():
        agents=run['agents'];admitted=set(run['generations'][-1]['archive'])
        tasks=sorted({t for a in agents.values() if a['submitted']==10 for t in a['solved']+a['failed']+a['empty']})
        assert len(tasks)==10
        rows=[]
        for child,a in agents.items():
            if child=='initial' or a['submitted']!=10:continue
            p=agents.get(a['parent'])
            if not p or p['submitted'] not in (10,225):continue
            parent=set(p['solved'])&set(tasks);success=set(a['solved']);assert success<=set(tasks)
            # Both scores are successful services out of the same ten requested.
            # Missing output counts as unserved; it is not imputed as an incorrect scientific answer.
            assert abs(a['score']-len(success)/10)<1e-8
            diff={t:int(t in success)-int(t in parent) for t in tasks}
            # Cross-fit a direct one-shot chooser without the held-out exercise's outcome
            # or its translation into another language; parent wins ties.
            routed=0
            for t in tasks:
                train=[s for s in tasks if s.split('__')[1]!=t.split('__')[1]]
                local=[s for s in train if s.split('__')[0]==t.split('__')[0]]
                rate=sum(diff[s] for s in (local or train))
                routed+=t in (success if rate>0 else parent)
            rows.append(dict(child=child,parent=a['parent'],archive=child in admitted,
                p=len(parent),c=len(success),g=len(success-parent),l=len(parent-success),
                routed=routed,observed_failures=len(set(a['failed'])|set(a['empty']))))
        def summarize(rows):
            cnt=Counter()
            for v in rows:
                for key in ('p','c','g','l','routed'):cnt[key]+=v[key]
                cnt['edges']+=1; cnt['tradeoffs']+=bool(v['g'] and v['l'])
                cnt['strict_upgrade']+=v['c']>v['p']
                cnt['up_with_loss']+=v['c']>v['p'] and v['l']>0
                cnt['tied_with_loss']+=v['c']==v['p'] and v['l']>0
                cnt['weak_pareto_improvement_with_gain']+=v['g']>0 and v['l']==0
            # Gross net value relative to child from parent-first or child-first cascade.
            n=10*len(rows)
            return dict(cnt,requests=n,union=cnt['c']+cnt['l'],
                extra_parent_first=n-cnt['p'],extra_child_first=n-cnt['c'],
                break_even_child_first=str(F(cnt['l'],n-cnt['c'])) if n>cnt['c'] else None)
        result[name]=dict(all=summarize(rows),admitted=summarize([v for v in rows if v['archive']]),
            root=summarize([v for v in rows if v['parent']=='initial']),nonroot=summarize([v for v in rows if v['parent']!='initial']),
            tasks=tasks,rows=rows,missing_performance=sum(a['submitted'] is None for a in agents.values()))
        print(name,result[name]['admitted'], 'all',result[name]['all'])
    Path('replay.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
