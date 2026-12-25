"""Separate scalar deployment from serialized constructor outputs."""
from contextlib import redirect_stdout
import io,json,math,runpy
with redirect_stdout(io.StringIO()):
    ns=runpy.run_path('organism.py')
X,y,w,b=map(ns.get,['X','y','w','bias'])
enc=ns['enc']
payload=json.dumps(dict(basis=enc.T.tolist(),head=(enc.T@w).tolist(),bias=b))
model=json.loads(payload)
report=json.load(open('results.json'))
test=ns['test']
def logit(row):
    features=[math.fsum(v*p for v,p in zip(row,col)) for col in model['basis']]
    return math.fsum(x*c for x,c in zip(features,model['head']))+model['bias']
errors=[abs(logit(x)-(math.fsum(v*p for v,p in zip(x,w))+b)) for x in X]
assert max(errors)<1e-12
audit={}
for loss in [1,2,8,32]:
    act=[i for i in test if logit(X[i]) < -math.log(loss)]
    bad=sum(int(y[i] in (8,9)) for i in act)
    audit[loss]=[len(act)-bad,bad]
assert audit[8]==[177,6]
for split in ['validation','test']:
    for data in report['reserved'][split]['old'].values():
        assert data['good']+data['bad']+data['quarantined']==(300 if split=='validation' else 437)
        assert data['net']==data['good']-8*data['bad']
print(json.dumps(dict(max_deployment_error=max(errors),payoff_intervention_good_bad=audit),indent=2))
