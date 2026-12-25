"""Verify the saved programs by decision-tree traversal on every bit assignment."""
import json
from itertools import product
from pathlib import Path

root=Path(__file__).resolve().parent
arch=json.loads((root.parent/'cycle-439/controllers.json').read_text())
trees={(r['training'],r['t']):r['trees']['H'] for r in arch if r['menu']=='triangle'}
total=0
for row in json.loads((root/'results.json').read_text()):
    t=row['target']
    j,k=row['follow']
    keys=row['physical_sites']
    data=json.loads((root/'recipes'/f'{t}-{j}-{k}.json').read_text())
    for bits in product('01',repeat=len(keys)):
        expected=[]
        for gen,site in [('parent',t),('child',j),('child',k)]:
            tr=trees[gen,site]
            while tr[0]=='read':
                tr=tr[3+int(bits[keys.index(tr[1:3])])]
            expected.append(tr[1])
        def run(stage,state):
            while True:
                tag,value=data[f'{stage}/{state}']
                if tag=='done':return value,state
                assert state[value]=='?'
                state=state[:value]+bits[value]+state[value+1:]
        blank='?'*len(bits)
        old,history=run(0,blank)
        assert [old,run(1,history)[0],run(2,history)[0]]==expected
        assert run(3,blank)[0]==expected
        total+=1
print(total,'complete assignment/menu combinations independently replayed')
