"""A performed job anchors conflicting inherited meters; optimize a transferable rule."""
from itertools import product, combinations
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
panels=list(product(range(2),repeat=3))
def burden(g,x):
    a,b,c=x
    return int((a^b, b&c, (a+b+c)>=2, a^(b&c))[g])
def physical(g,x,route):
    return 1+4*(route==burden(g,x))
def performed_reference(g,x,inducement=0):
    # Fee for attending is independent of the chosen route. A differential
    # benefit for taking route zero can invalidate the revealed comparison.
    return min(range(2),key=lambda r:physical(g,x,r)-inducement*(r==0))
def meters(g,x,bit):
    return burden(g,x)^bit

def learn_table(samples):
    for n in range(4):
        for cols in combinations(range(3),n):
            table={}
            for x,y in samples:
                key=''.join(str(x[i]) for i in cols)
                if key in table and table[key]!=y:break
                table[key]=y
            else:return dict(cols=list(cols),table=table)
def read(rule,x):
    return rule['table'][''.join(str(x[i]) for i in rule['cols'])]
def run(g,b,mode):
    # Two inherited meters share one unknown orientation. Identical raw records
    # across the two possible worlds are compatible with flipped physical labels.
    samples=[(x,meters(g,x,b)) for x in panels]
    raw=learn_table(samples)
    observed=performed_reference(g,panels[0],5 if mode=='distorted' else 0)
    corrected=read(raw,panels[0])^(1-observed) if mode!='shared_only' else 0
    program=json.loads(json.dumps(raw))
    for key in program['table']:program['table'][key]^=corrected
    errors=sum(physical(g,x,1-read(program,x))>1 for x in panels)
    return dict(errors=errors,rule=program,pilot_work=physical(g,panels[0],observed) if mode!='shared_only' else 0)
def fault_cut():
    # Origin, predecessor, successor. Independent workers anchor the origin
    # while cross-instrument measurements transfer orientation.
    edges=[(0,1,'crew A'),(0,1,'crew A'),(0,2,'crew B'),(1,2,'bridge'),(1,2,'bridge')]
    def check(edges):
        labels=list(product(range(2),repeat=2))
        def word(z):
            full=(0,)+z
            return tuple(full[a]^full[b] for a,b,_ in edges)
        def compatible(y,z):
            return len({d for obs,pred,(_,_,d) in zip(y,word(z),edges) if obs!=pred})<=1
        twins=0
        for y in product(range(2),repeat=len(edges)):
            twins+=sum(compatible(y,z) for z in labels)>1
        min_groups=min(len({d for u,(_,_,d) in zip(word(z),edges) if u}) for z in labels if any(z))
        assert (min_groups>=3)==(twins==0)
        return dict(min_groups=min_groups,ambiguous_records=twins)
    # A third crew and an independent bridge protect every cut.
    return [check(edges),check(edges+[(0,1,'crew C'),(1,2,'second bridge')])]
if __name__=='__main__':
    data={mode:[run(g,b,mode) for g,b in product(range(4),range(2))]
          for mode in ('shared_only','performed','distorted')}
    assert sum(row['errors'] for row in data['performed'])==0
    assert sum(row['errors'] for row in data['shared_only'])==32
    out=dict(cases=data,fault_cuts=fault_cut())
    (HERE/'reference.json').write_text(json.dumps(out,indent=2))
    print({k:sum(row['errors'] for row in v) for k,v in data.items()},out['fault_cuts'])
