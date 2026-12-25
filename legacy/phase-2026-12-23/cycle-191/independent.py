"""Replay an ambiguous history family, a transported portfolio and the acquired studies."""
from migration import Path,json,explore,combine,machine,learn,targeted,equivalent,A
from itertools import permutations,product
from collections import deque
def walk(M,w,state=0):
    for a in w:state=M[0][state][a]
    return state
def main():
    old,new=[json.loads(Path(f'child-{i}.json').read_bytes())['machine'] for i in [1,2]]
    states,_,access=explore([old,new]);pump=None
    for left,right in product(states,repeat=2):
        if left[0]!=right[0] or left[1]==right[1]:continue
        for a in A:
            if all(walk(M,[a],s)==s for M,s in [(old,left[0]),(new,left[1]),(new,right[1])]):
                pump=dict(left=access[left],right=access[right],repeat=a);break
        if pump:break
    assert pump
    for k in [0,1,2,100,4096]:
        words=[(*pump[key],*((pump['repeat'],)*k)) for key in ['left','right']]
        assert walk(old,words[0])==walk(old,words[1]) and walk(new,words[0])!=walk(new,words[1])
    parent=json.loads(Path('parent.json').read_text())
    candidates=[]
    for perm in permutations(A):
        M=[[r[a] for a in perm] for r in parent[0]],parent[1]
        if not any(equivalent(M,x) for x in candidates):candidates.append(M)
    bank=combine([old,*candidates]);coords,_,_=explore([bank,*candidates]);decode={s[0]:s[1:] for s in coords}
    assert len(decode)==len(coords)==len(bank[0])
    for s in coords:
        for a in A:assert tuple(m[0][j][a] for m,j in zip(candidates,s[1:]))==decode[bank[0][s[0]][a]]
    third=targeted(1,(2,1),True)
    outsider=targeted(1,(0,0,1),True)
    def multiplicity(m):
        st,_,_=explore([bank,m]);return max(sum(x==i for x,y in st) for i in range(len(bank[0])))
    perm=(1,3,0,2);actual=[[r[i] for i in perm] for r in parent[0]],parent[1]
    # Reset and inherited observers use the same original identification algorithm.
    costs=[learn(actual)['work'],learn(third)['work']]
    out=dict(ambiguity=pump,registered_state_checks=4*len(coords),reset_learning_work=costs,
             unregistered_third_max_fiber=multiplicity(third),unregistered_longer_max_fiber=multiplicity(outsider))
    print(out);Path('audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
