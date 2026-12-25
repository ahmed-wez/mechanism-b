"""Independent outcome enumeration and a cross-check on the later learned successor."""
from pathlib import Path
from fractions import Fraction as F
from collections import deque
import sys,json
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'cycle-191'))
from revisions import build
def identify(one,two,inputs,fields):
    todo=deque([(0,0,())]);seen=set()
    while todo:
        i,j,w=todo.popleft()
        if (i,j) in seen:continue
        seen.add((i,j))
        if any(one[1][i][k]!=two[1][j][k] for k in fields):return list(w),len(seen)
        for a in inputs:todo.append((one[0][i][a],two[0][j][a],w+(a,)))
    return None,len(seen)
def main():
    archive=BASE/'cycle-188'
    trees=json.loads((archive/'trees.json').read_text())
    tabs=json.loads((archive/'learning.json').read_text())['tables']
    points=json.loads(Path('revealed.json').read_text())
    verified={}
    for q in range(3):
        # A perfect diagnosis must distinguish first locations: the final instrument
        # symbol has identical uniform support for every location of a given health status.
        valid=[]
        for mask,(work,tree) in trees.items():
            m=int(mask);sufficient=True
            for t in range(8):
                if not m>>t&1:continue
                colors={}
                for z in range(8):colors.setdefault(tabs[t][z],set()).add(z>>q&1)
                sufficient &= all(len(v)==1 for v in colors.values())
            if sufficient:valid.append((m.bit_count(),work))
        trial=[]
        for lam in [F(0),F(1),F(5,2),F(4),F(6),F(7)]:
            cost=min(w+lam*h for h,w in valid)
            assert cost==min(r['work']+lam*r['harm'] for r in points[f'{1<<q}-False'])
            trial.append(str(cost))
        verified[q]=trial
    h=json.loads((BASE/'cycle-191/scope-child.json').read_text())
    science=json.loads((BASE/'cycle-191/child-3.json').read_text())['machine']
    p=build(science,[0,1,2,3,'pros','retro'],True)
    out={}
    for name,inputs,fields in [('science_only',range(6),range(2,len(h[1][0]))),
                               ('both_actions_no_prospective',(0,1,2,3,5),(0,1)),
                               ('common_only',range(6),(0,)),('both_actions',range(6),(0,1))]:
        out[name]=identify(h,p,inputs,fields)
    assert out['both_actions'][0]==[1,4] and all(out[k][0] is None for k in out if k!='both_actions')
    print(out)
    Path('checks.json').write_text(json.dumps(dict(independent_costs=verified,other_successor=out),indent=2)+'\n')
if __name__=='__main__':main()
