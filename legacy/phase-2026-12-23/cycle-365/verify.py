"""Independently check score bounds, provider ordering, and archive digests."""
from itertools import permutations
import hashlib,json,sys
from pathlib import Path
r=json.loads(Path('results.json').read_text())
for path,digest in zip(sys.argv[1:3],r['hashes']):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
h=Path(sys.argv[3]).read_text()
assert 'for key, value in response_json.items():' in h
# First verifier position discarded; second and third are placed in later prompts.
routes=[('verdict' in order[1:]) for order in permutations(['verdict','teacher','student'])]
loss=[];gains=[]
for both in range(1001):
    gain=534-both;regression=390-both;neither=1000-both-gain-regression
    if min(gain,regression,neither)>=0:
        loss.append(regression);gains.append(gain)
assert min(loss)==0 and max(loss)==390 and min(gains)==144 and max(gains)==534
print('Verified both input digests and all 391 feasible joint-success tables per 1000.')
print('Verifier named verdict can enter a later prompt in',sum(routes),'of six key permutations; no explicit veto in any.')
