"""Decode the current job and pass only observationally supported information onward."""
from replay import outcomes
from identification import run,value,Path,json,product
import random
from functools import lru_cache
@lru_cache(None)
def decoder(t,u,a,b,s,ones):
    _,sense=outcomes(t,u,a,b);ret={}
    for law in range(64):
        if law&s!=ones:continue
        for z in range(8):
            pair=(value(0,t,z,law),value(1,u,z,law))
            key=(sense(t,a,pair[0]),sense(u,b,pair[1]))
            if key in ret:assert ret[key]==pair
            ret[key]=pair
    return ret
def main():
    actions=json.loads(Path('service.json').read_text())['policy'];checks=dam=0
    for law in range(64):
        rand=random.Random(204900+law);candidates=set(range(64));s=ones=0
        for k in range(40,0,-1):
            am,bm=divmod(actions[k-1][s],256)
            t,u,z=[rand.randrange(8) for _ in range(3)]
            a,_=run(am,t);b,_=run(bm,u);dam+=a+b
            beliefs,sense=outcomes(t,u,a,b)
            pair=value(0,t,z,law),value(1,u,z,law)
            key=sense(t,a,pair[0]),sense(u,b,pair[1])
            assert decoder(t,u,a,b,s,ones)[key]==pair
            candidates &= beliefs[key]
            s=sum(1<<i for i in range(6) if len({l>>i&1 for l in candidates})==1)
            ones=min(candidates)&s
            assert law in candidates;checks+=1
    out=dict(jobs=checks,damage=dam,complete_observation_decoders=decoder.cache_info().currsize)
    Path('service-check.json').write_text(json.dumps(out)+'\n');print(out)
if __name__=='__main__':main()
