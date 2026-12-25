"""Run with python3 experiment.py /path/to/model_annotations.aligned.jsonl."""
import collections
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

mean = statistics.mean
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

data = collections.defaultdict(list)
raw = Path(sys.argv[1]).read_bytes()
for line in raw.splitlines():
    r = json.loads(line)
    article, model = r['id'], r['model_id']
    experts = list(r['expert_annotations'])
    assert len(experts) == 3 and len(r['turker_annotations']) == 5
    first = experts.pop(int(digest(article + model), 16) % 3)
    data[article].append((model, first, experts, r['turker_annotations']))
ids = sorted(data, key=digest)
train, test = ids[:50], ids[50:]
models = sorted(row[0] for row in data[ids[0]])
assert len(ids) == 100 and len(set(models)) == 16
assert all(sorted(row[0] for row in rows) == models for rows in data.values())
def observed(row, dim):
    return row[1][dim]
def audit(row, dim):
    return mean(e[dim] for e in row[2])
def crowd(row, dim):
    return mean(e[dim] for e in row[3])

dims = ('consistency','fluency')
priors = {d:{m:mean(audit(r,d) for i in train for r in data[i] if r[0]==m) for m in models} for d in dims}
def pick(i, d, weights):
    a,b,c = weights
    def score(r):
        return a*priors[d][r[0]] + b*observed(r,d) + c*crowd(r,d)
    top = max(map(score,data[i]))
    return [r for r in data[i] if abs(score(r)-top)<1e-10]

# Inner cross-fitting avoids using an article's audit label in its own system prior.
def fit(d):
    scores = {}
    for a in range(5):
        for b in range(5-a):
            w = a,b,4-a-b
            values = []
            for i in train:
                def score(r):
                    prior = (50*priors[d][r[0]]-audit(r,d))/49
                    return a*prior+b*observed(r,d)+w[2]*crowd(r,d)
                top = max(map(score,data[i]))
                values.append(mean(audit(r,d) for r in data[i] if abs(score(r)-top)<1e-10))
            scores[w] = mean(values)
    return max(scores,key=scores.get)
weights = {d:fit(d) for d in dims}
out = {}
points = {}
for d in dims:
    for name,w in {'uniform':(0,0,0),'prior':(1,0,0),'expert':(0,1,0),'crowd':(0,0,1),'learned':weights[d]}.items():
        rows = [pick(i,d,w) for i in test]
        key = d+'_'+name
        points[key] = [mean(audit(r,'consistency') for r in rr) for rr in rows]
        out[key] = [mean(mean(f(r,dd) for r in rr) for rr in rows) for f,dd in [(observed,'consistency'),(audit,'consistency'),(audit,'fluency')]]
def paired(k,j):
    diff=[a-b for a,b in zip(points[k],points[j])]
    gen=random.Random(205)
    draws=sorted(mean(gen.choices(diff,k=len(diff))) for _ in range(2000))
    return [mean(diff),draws[49],draws[1949]]
pairs = [('consistency_learned','consistency_expert'),('consistency_learned','consistency_prior'),('consistency_learned','fluency_learned'),('consistency_expert','consistency_uniform')]
result=dict(source_sha256=hashlib.sha256(raw).hexdigest(),weights=weights,ratings=out,paired={a+' minus '+b:paired(a,b) for a,b in pairs},test_articles=test,priors=priors)
Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2)+'\n')
print(weights,out,result['paired'])
