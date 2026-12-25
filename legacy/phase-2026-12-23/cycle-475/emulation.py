"""Solve for a single private Bayesian belief supporting the entire protective lottery."""
import json
from fractions import Fraction as F
from study import HERE,train,test,evaluate,oracle,score,bits,labels
src=json.loads((HERE/'successors.json').read_text())
out={}
for depth in (1,2):
    target=src['controllers'][f'committed_protective_{depth}']
    trees=[t for w,t in target['plans']]
    def endpoints(tree):
        row=evaluate([(F(1),tree)],train)
        return (1-2*F(row['false_auth']),2*F(row['true_auth'])-1)
    a,b=map(endpoints,trees)
    p=(a[0]-b[0])/(b[1]-b[0]-a[1]+a[0])
    nominal=F(target['prior'])
    assert p==nominal/(2-nominal)
    optimum=score(oracle(p,depth)[0],p)
    assert all(score(line,p)==optimum for line in (a,b))
    counts={}
    def probability(tree,i):
        while tree[0]=='read':tree=tree[2+int(bits[i,tree[1]])]
        return F(tree[1])
    for i in test:
        def predicted(name):
            plans=src['controllers'][f'committed_{name}_{depth}']['plans']
            return sum(F(w)*probability(tree,i) for w,tree in plans)
        pair=(int(labels[i]),str(predicted('private')),str(predicted('protective')))
        counts[str(pair)]=counts.get(str(pair),0)+1
    out[depth]=dict(unique_private_prior=str(p),bayes_envelope=str(optimum),
                    held_out_label_private_protective_counts=counts)
print(json.dumps(out,indent=2))
