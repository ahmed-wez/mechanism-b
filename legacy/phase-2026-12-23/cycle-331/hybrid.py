"""Hold the inherited scientific procedure fixed, then intervene on its construction objective."""
import json
from pathlib import Path
import numpy as np
from design import catalogue,values,laws
cats=[catalogue(i) for i in (1,2,3)]
R=np.concatenate([np.array([values(c,p) for p in laws.values()]) for c in cats],axis=1)
Q=np.array(list(laws.values())).reshape(3,4)
def evaluate(node,w,utility):
    if 'query' not in node:
        posterior=w@((R[:,:,0]+utility*R[:,:,1])/(1+utility))
        return w@R[:,int(np.argmax(posterior.round(12))),:]
    q=node['query']
    return sum(evaluate(child,w*v,utility) for child,v in zip(node['children'],(1-Q[:,q],Q[:,q])))
out={}
for science in (1.,1.4):
    tree=json.loads(Path(f'method-{science}.json').read_text())
    for goal in (1.,1.4):
        a,b=evaluate(tree,np.ones(3)/3,goal)
        out[f'{science}/{goal}']=[(a+b)/2,(a+1.4*b)/2.4]
print(json.dumps(out,indent=2))
