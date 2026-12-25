"""Chronological comparison against every portfolio of previously admitted versions."""
import json
from pathlib import Path
from collections import Counter
def main():
    runs=json.loads(Path('ledger.json').read_text())
    replay=json.loads(Path('replay.json').read_text());results={}
    for name,r in runs.items():
        tasks=replay[name]['tasks'];agents=r['agents'];previous=['initial'];records=[]
        def bits(identifier):
            solved=set(agents[identifier]['solved'])
            return sum(1<<i for i,t in enumerate(tasks) if t in solved)
        for g in r['generations']:
            admitted=g['archive']
            assert set(previous)<=set(admitted)
            best={0:()}
            for i in previous:
                value=bits(i)
                for mask,ids in list(best.items()):
                    combined=mask|value
                    if combined not in best or len(best[combined])>len(ids)+1:best[combined]=ids+(i,)
            for i in admitted:
                if i in previous:continue
                target=bits(i);available=max(best,key=int.bit_count)
                covers=[v for mask,v in best.items() if mask&target==target]
                witness=min(covers,key=len) if covers else None
                records.append(dict(generation=g['generation'],child=i,parent=agents[i]['parent'],
                    new_beyond_parent=(target&~bits(agents[i]['parent'])).bit_count(),
                    new_beyond_archive=(target&~available).bit_count(),cover=witness))
            previous=admitted
        counts=Counter('new' if v['cover'] is None else str(len(v['cover'])) for v in records)
        results[name]=dict(coverage=dict(counts),gain_beyond_parent=sum(v['new_beyond_parent'] for v in records),
            gain_beyond_prior_generation=sum(v['new_beyond_archive'] for v in records),records=records)
        print(name,counts,results[name]['gain_beyond_prior_generation'])
    Path('frontier.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
