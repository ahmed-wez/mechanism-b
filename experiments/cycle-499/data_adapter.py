from pathlib import Path
import numpy as np
X=(500,630,800,1000,1250,1600,2000,2500,3150,4000)
def load():
    p=Path(__file__).parents[2]/'data/airfoil_self_noise.dat'
    if not p.exists():
        raise FileNotFoundError('See docs/DATA.md for the external airfoil observations.')
    runs={}
    for line in p.read_text().splitlines():
        hz,*condition,y=line.split()
        key=tuple(condition)
        runs.setdefault(key,{})[int(float(hz))]=round(1000*float(y))
    keys=sorted(k for k,v in runs.items() if set(X)<=v.keys())
    # Numeric sorting matches the source archive's rational-coordinate ordering.
    keys.sort(key=lambda k:tuple(map(float,k)))
    return keys,np.array([[runs[k][x] for x in X] for k in keys])
