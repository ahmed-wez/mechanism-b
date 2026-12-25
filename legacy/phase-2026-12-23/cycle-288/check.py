"""Independent integer prequential scores; check fitted likelihood optimality."""
from math import log2
import json
from inheritance import fit,HERE
data=json.loads((HERE/'results.json').read_text())
full=[1]*256;uniform=full.copy();loss=[0.,0.]
history=[]
for t,(m,v) in enumerate(data['stages'][-1]['log'],1):
    compatible=[w for w in range(256) if w&m==v]
    for i,counts in enumerate((full,uniform)):
        loss[i]-=log2(sum(counts[w] for w in compatible)/sum(counts))
    if m==255:full[v]+=256
    for w in compatible:uniform[w]+=256//len(compatible)
    history.append((m,v))
    if t in (36,72):
        stage=data['stages'][t//36-1]
        for k,L in zip(('complete','uniform_completion'),loss):
            assert abs(stage['scores'][k]-L)<1e-9
        p=fit(history)['likelihood']
        # Gradient of the concave penalized observed log likelihood should
        # be constant across categorically normalized world probabilities.
        grad=1/(256*p)
        for mask,ans in history:
            ws=[w for w in range(256) if w&mask==ans]
            grad[ws]+=1/sum(p[ws])
        assert max(abs(grad-(t+1)))<1e-4
        print(t,loss,'max gradient residual',max(abs(grad-(t+1))))
for group in data['fresh']:
    assert sum(m.bit_count() for m,_ in group['log'])==group['reads']
    assert sum(m==255 for m,_ in group['log'])==group['mapped']
print('checked all fresh read ledgers')
