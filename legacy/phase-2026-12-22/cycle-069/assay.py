"""Acquire a transition assay after isolation and convert its outputs into working stock."""
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json
# A bit denotes low output on AA, AB, BA or BB. A=0 and B=1.
def run_press(stock,previous,action,defects):
    seed=1-action
    if stock[seed]==0:return None
    stock=list(stock);stock[seed]-=1
    y=1 if 2*previous+action in defects else 3
    stock[action]+=y
    return tuple(stock),y
def execute(word,defects,stock=(0,1),previous=0):
    readings=[]
    for act in word:
        out=run_press(stock,previous,act,defects)
        if out is None:return None
        stock,y=out;readings.append(y);previous=act
    return stock,readings
def learn():
    types=[frozenset(j for j in range(4) if mask&(1<<j)) for mask in range(16)]
    for length in range(1,6):
        qualified=[]
        for word in product((0,1),repeat=length):
            ok=execute(word,types[0])
            if not ok or min(ok[0])<2 or sum(ok[0])<7:continue
            if all(execute(word,h)!=ok for h in types[1:]):qualified.append((word,ok))
        if qualified:break
    word,(stock,readings)=min(qualified)
    artifact=dict(word=word,expected=readings,commissioned_stock=stock,
                  minimum_remaining_A_for_B=3,
                  cutover_rule='spend the observed mix, then replenish B if remaining A meets the stored threshold, otherwise replenish A')
    Path(__file__).with_name('method.json').write_text(json.dumps(artifact,indent=2)+'\n')
    return dict(minimum_length=length,all_shortest=[w for w,_ in qualified],**artifact)
def transfer():
    saved=json.loads(Path(__file__).with_name('method.json').read_text())
    accepted=[]
    for mask in range(16):
        r=execute(saved['word'],{j for j in range(4) if mask&(1<<j)})
        if r and r[1]==saved['expected']:accepted.append(mask)
    assert accepted==[0]
    # Fresh service loads; exercise until no previously unseen controlled state is reachable.
    frontier={tuple(saved['commissioned_stock'])};visited=set()
    while frontier:
        s=frontier.pop()
        if s in visited:continue
        visited.add(s)
        for d in range(3):
            a,b=s[0]-d,s[1]-(2-d)
            assert min(a,b)>=0
            act=int(a>=saved['minimum_remaining_A_for_B'])
            nxt,y=run_press((a,b),0,act,set())
            assert y==3 and min(nxt)>=2
            frontier.add(nxt)
    return dict(accepted=accepted,all_reachable=sorted(visited))
if __name__=='__main__':
    print(json.dumps(dict(learning=learn(),new_service=transfer()),indent=2))
