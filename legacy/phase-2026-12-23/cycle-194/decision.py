"""Founder gain and release frequency, by physical replay of all single-start pairings."""
from itertools import combinations
from fractions import Fraction as F
from conditional import suite,exits,gain,trace,Path,json
def served(word,tag):
    e,b,y=list(trace(word))[-1]
    return y if e==tag else b
deploy=[gain[e] for e in sorted(exits)]
result={}
for k in range(9):
    diff=[]; release=[]
    for mutant in exits:
        p=0;v=0;total=0
        for sample in combinations(suite,k):
            total+=1
            if any(any(e==mutant and b!=y for e,b,y in trace(w)) for w in sample):continue
            p+=1
            for w in deploy:
                e,b,y=list(trace(w))[-1]
                action=served(w,mutant)
                v+=int(action==y)-int(b==y)
                assert int(action!=b)==int(action==y)-int(b==y)
        release.append(F(p,total));diff.append(F(v,8*total))
    assert set(release)=={1-F(k,8)} and set(diff)=={(1-F(k,8))/8}
    result[k]=dict(pass_rate=str(release[0]),additional_site_matches_and_losses=str(diff[0]))
Path('decisions.json').write_text(json.dumps(result,indent=2)+'\n')
