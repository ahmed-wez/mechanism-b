"""Independent Bloch-coordinate replay of every serialized child."""
from pathlib import Path
from math import cos,sqrt
import json
rows=json.loads((Path(__file__).resolve().parent/'successors.json').read_text())
worst=0
for r in rows:
    g=r['program']['strength'];c=cos(r['program']['axis']-4*r['theta']-r['drift'])
    early=(1+g*c)/2
    late=.5+(1+sqrt(1-g*g))*c/4
    worst=max(worst,abs(early-r['early']),abs(late-r['late']))
assert worst<1e-12
print(len(rows), 'physical branch replays; largest discrepancy',worst)
