"""Discover a physical operator/effort separation using a restored workshop bench."""
from collections import deque
from itertools import product
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
class Bench:
    def __init__(self,generation):self.g=generation
    def run(self,actions):
        # Unchanged tools can be tried in any order; later machines also have
        # an unlabeled auxiliary clamp or an adjustable spacer in the inventory.
        braced=coupled=clamped=spaced=assisted=False
        operator='source'
        for a in actions:
            if a=='prop':braced=True
            elif a=='clamp' and braced:clamped=True
            elif a=='spacer' and braced and not coupled:spaced=True
            elif a=='couple' and braced:coupled=True
            elif a=='handoff':operator='relief';assisted=True
            elif a=='load' and coupled and (self.g<2 or clamped) and (self.g<3 or spaced):assisted=True
        return (operator,'relief' if assisted else 'source'),(braced,coupled,clamped,spaced,operator,assisted)
def train(g,previous):
    bench=Bench(g);ops=['handoff','load','couple','prop']+['clamp']*(g>=2)+['spacer']*(g>=3)
    trials=effort=0;seen_sequences=set()
    def probe(seq):
        nonlocal trials,effort
        trials+=1;effort+=2+len(seq) # restore, execute and read the standard load
        seen_sequences.add(tuple(seq))
        return bench.run(seq)
    proposals=[]
    if previous:
        old=json.loads(previous)
        proposals=[old]
        # A new piece of equipment can repair an old experiment. Test where it
        # belongs using the previous successful sequence as a reference.
        proposals += [old[:i]+[a]+old[i:] for a in ops if a not in old for i in range(len(old)+1)]
    for seq in proposals:
        if probe(seq)[0]==('source','relief'):
            return json.dumps(seq),dict(trials=trials,effort=effort)
    # Strong reset comparator: merge equal fully observed bench states; do
    # not exhaust syntactically different strings with identical consequences.
    queue=deque([[]]);seen_states={bench.run([])[1]}
    while queue:
        seq=queue.popleft()
        for a in ops:
            nxt=seq+[a];pair,state=probe(nxt)
            if pair==('source','relief'):return json.dumps(nxt),dict(trials=trials,effort=effort)
            if state not in seen_states:seen_states.add(state);queue.append(nxt)
    raise ValueError('no operator-preserving experimental action')
def field(g,macro,mask):
    # The receiver sees the witness's choice of lottery; s is available to the
    # simulation's work operation and to the witness through local experience.
    rows=[]
    for s in (0,1):
        for tastes in ((4,0),(0,4)):
            def private_cost(report):
                costs=[]
                for r in (0,1):
                    who,bearer=Bench(g).run([] if r==report else macro)[0]
                    physical=1+4*(r!=s)
                    costs.append(physical*(bearer=='source')+tastes[r]*(who=='source'))
                return sum(costs)/2
            selected=min((0,1),key=private_cost)
            gap=private_cost(1-s)-private_cost(s)
            # A separate installation shares one global orientation but has a
            # fresh input/output map. Calibration applies on previously unused panels.
            predictions=[selected^(sum(a*b for a,b in zip(mask,x))%2) for x in product(range(2),repeat=3)]
            ground=[s^(sum(a*b for a,b in zip(mask,x))%2) for x in product(range(2),repeat=3)]
            rows.append((gap,sum(a!=b for a,b in zip(predictions,ground))))
    return rows
if __name__=='__main__':
    prev=None;out=[]
    for g,mask in enumerate(((1,0,1),(0,1,1),(1,1,1)),1):
        image,training=train(g,prev);cold,cost=train(g,None)
        assert all(v==(2,0) for v in field(g,json.loads(image),mask))
        out.append(dict(g=g,method=json.loads(image),warm=training,cold=cost,field=field(g,json.loads(image),mask)))
        prev=image
    (ROOT/'acquisition.json').write_text(json.dumps(out,indent=2));print(out)
