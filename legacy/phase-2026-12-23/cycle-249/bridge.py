"""Sharp pairwise bounds conditional on an explicitly assumed common ranking."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np

def run(folder):
    a='sup4_ppo_rm3_kl9'
    b='sup4_bo64_rm3'
    events=defaultdict(lambda:defaultdict(list))
    direct=0
    for path in sorted(folder.glob('t2249-batch*.json')):
        for line in path.open():
            r=json.loads(line)
            if r['split']!='valid2':continue
            pair=r['summaries'];names=[s['policy'] for s in pair]
            if any('_bo' in n for n in names) and any('ppo' in n for n in names):direct+=1
            if 'ref' not in names:continue
            i=names.index('ref');other=names[1-i]
            if other in (a,b):
                key=(r['info']['id'],pair[i]['text'])
                events[other][key].append(int(r['choice']!=i))
    common=set(events[a]) & set(events[b])
    bounds=[]
    for key in sorted(common):
        x,y=[np.mean(events[p][key]) for p in [a,b]]
        bounds.append((x,y,max(0,x-y),1-max(0,y-x)))
    return dict(policies=[a,b],all_direct_ppo_best_of_n=direct,
                posts_per_arm=[len(events[p]) for p in [a,b]],common=len(common),
                empirical_margins_and_bounds=np.mean(bounds,axis=0).tolist() if common else None)
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
