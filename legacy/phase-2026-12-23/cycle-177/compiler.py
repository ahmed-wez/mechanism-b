"""Synthesize short physical command recipes from sensor records and replay after handoff."""
from pathlib import Path
from collections import Counter
from itertools import product
import json
from instrument import X,LAY,rig,compile_archive
def build(reads):
    candidates=compile_archive(reads)
    routes={r for _,r in candidates}
    # The new layout is unknown. A reference-indexed target specifies an output for each source wire.
    programs=[]
    for target in X:
        def score(cmd):
            base,q=cmd
            return sum(sum(a!=b for a,b in zip(*rig(l,r,target,base,q)))
                       for l in LAY for r in routes),int(q>=0)
        base,q=min(product((0,1),range(-1,3)),key=score)
        programs.append(4*base+q+1)
    return bytes(programs)
def main():
    logs=json.loads(Path('calibration.json').read_bytes())
    out=Counter()
    for row in logs.values():
        r=row['routes'];table=build(row['reads'])
        recovery={}
        for target,code in zip(X,bytes(bytearray(table))):
            base,ix=divmod(code,4)
            for l in LAY:
                y,m=rig(l,r,target,base,ix-1)
                loss=sum(a!=b for a,b in zip(y,m))
                # Lower bound with three binary channels: an absent minority cannot be
                # exactly made, and the majority broadcast misses only that minority.
                optimum=int(sum(target) in (1,2) and target.index(int(sum(target)==1)) not in r)
                assert loss==optimum
                out['transferred_tasks']+=1;out['coordinate_errors']+=loss
        out['image_bytes']=len(table)
    Path('compiler.json').write_text(json.dumps(out,indent=2))
    print(dict(out))
if __name__=='__main__':main()
