"""Independent individual-family replay, bounded successor trial and null-contrast discovery."""
import itertools,json
import numpy as np
from assay import base,exact_physical_weights,plans
from records import viability

def null(designs):
    for c in sorted(itertools.product(range(-3,4),repeat=len(designs[0])),key=lambda c:(sum(map(abs,c)),c)):
        if c[0]>0 and any(v<0 for v in c) and all(sum(a*b for a,b in zip(c,d))==0 for d in designs):
            return c
    raise AssertionError('no contrast')
def evaluate(record,mode,eco,rng):
    law=exact_physical_weights();assignment=record['assignment']
    programs=record[mode]['physical']['programs']
    a,b=programs[0],programs[-1];off=(-1,0,0)
    arms=[(a,b),(a,a),(b,b)] if mode=='pair' else [(a,off),(a,a)]
    mix=[.5,.25,.25] if mode=='pair' else [2/3,1/3]
    counts=np.zeros((len(arms),256),int);damage=counts.copy()
    for i,arm in enumerate(arms):
        for w in range(256):
            acts=[v if p>=0 and w&(1<<p) else u for p,u,v in arm]
            us=[int(bool(w&(1<<(2*t-2)))) if t else 0 for t in acts]
            hs=[int(bool(w&(1<<assignment[t-1]))) if t else 0 for t in acts]
            counts[i,w]=viability(us,hs)[eco];damage[i,w]=max(hs)
    rate=np.array(mix)*(counts@(law/law.sum()))/2
    for multiplier in (1.,.5):
        accepted=rate*multiplier
        assert abs(accepted[0]/sum(accepted)-record[mode]['physical']['frequencies'][eco])<1e-10
    proposals=rng.choice(len(arms),size=4096,p=mix)
    worlds=rng.choice(256,size=4096,p=law/law.sum())
    keep=rng.integers(0,2,4096)<counts[proposals,worlds]
    ix=np.flatnonzero(keep)[:64];done=len(ix)==64
    stop=int(ix[-1]+1) if done else 4096
    return dict(complete=done,read_flags=int(sum(proposals[ix]==0)),enrolled=stop,
        damaged_families=int(damage[proposals[:stop],worlds[:stop]].sum()))
if __name__=='__main__':
    tests=[(a+b,2*a,2*b) for a,b in itertools.product((0,1),repeat=2)]
    c1=null(tests);c2=null([(a,2*a) for a in (0,1)])
    assert c1==(2,-1,-1) and c2==(2,-1)
    src=json.loads((base/'results.json').read_text())
    rng=np.random.default_rng(378);out=[]
    for parent in src['results']:
        # Only the selected experimental recipes are used to generate new cohorts.
        child=json.loads(json.dumps(parent))
        for eco in ('shared','local','refuge'):
            a,b=[evaluate(child,m,eco,rng) for m in ('single','pair')]
            choice='unresolved'
            if a['complete'] and b['complete']:
                if a['read_flags']>=41:choice='refuge'
                elif b['read_flags']<=23:choice='shared_signature'
            tree=child['deployment_programs']['refuge' if choice=='refuge' else 'shared']
            deployment_rng=np.random.default_rng(378000+len(out))
            law=exact_physical_weights()
            world=int(deployment_rng.choice(256,p=law/law.sum()))
            reads=[]
            while tree[0]=='read':
                site=tree[1];value=(world>>site)&1;reads.append([site,value]);tree=tree[2+value]
            act=tree[1:]
            us=[(world>>(2*t-2))&1 if t else 0 for t in act]
            hs=[(world>>child['assignment'][t-1])&1 if t else 0 for t in act]
            out.append(dict(assignment=child['assignment'],ecology=eco,inference=choice,single=a,pair=b,
                deployment=dict(reads=reads,actions=act,viable_children=viability(us,hs)[eco],damage=max(hs))))
    print(json.dumps(dict(discovered=[c1,c2],runs=out),indent=1))
