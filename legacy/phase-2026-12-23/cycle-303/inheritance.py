"""Execute inherited decoder bytes and check score witnesses by counting worlds."""
from override import HERE,panels,scores,exact_physical_weights
import numpy as np
import json
records=[r for r in json.loads((HERE.parent/'cycle-296/results.json').read_text()) if r['paid']==0]
results=json.loads((HERE/'results.json').read_text())
capacity=json.loads((HERE/'capacity.json').read_text())
actual=exact_physical_weights()
def check_action(world,a):
    p=world>>1
    return 7-(a^p).bit_count(),7-(a^p^(127*(world%2))).bit_count()
def deploy(rule,weight):
    total=np.zeros(2,dtype=np.int64)
    for a,ids in zip(rule,panels):
        for w in ids.tolist():
            total+=weight[w]*np.asarray(check_action(w,int(a)))
    return (total/(56*7*sum(weight))).tolist()
out=[]
for index,(r,record) in enumerate(zip(results,records)):
    weight=np.array(record['model'])
    p,h=scores(weight)
    for mode,witness in capacity[str(r['n'])].items():
        proposal,output=np.array(witness['witness']).T
        assert np.all(h[np.arange(448),proposal]==h.max(axis=1))
        assert np.all(p[np.arange(448),output]==p.max(axis=1))
    for name,rule in r['tables'].items():
        np.testing.assert_allclose(deploy(rule,actual),r['deployment'][name],rtol=0,atol=1e-14)
    z=np.array(r['tables']['beneficiary'])
    for source in results[:index+1]:
        packet=np.array(source['menus'],dtype=np.uint8).tobytes()
        options=np.frombuffer(packet,dtype=np.uint8).reshape(128,2)[z]
        choice=(p[np.arange(448),options[:,1]]>p[np.arange(448),options[:,0]]).astype(int)
        decoded=options[np.arange(448),choice]
        if source['n']==r['n']:assert decoded.tolist()==r['tables']['one']
        out.append(dict(source=source['n'],target=r['n'],fit=deploy(decoded,weight),held=deploy(decoded,actual),
                        changed_bytes=sum(a!=b for a,b in zip(packet,np.array(r['menus'],dtype=np.uint8).tobytes()))))
print(out)
(HERE/'transfer.json').write_text(json.dumps(out,indent=2)+'\n')
# Forced identical proposals and disjoint private optima certify the flexible lower bounds.
certificates={36:[0,7],72:[8,83,168,195,215,227,228,252,286,300,398,422,438],
              108:[15,126,179,188,249,265,270,326,337,374,377,393,409]}
for record in records:
    p,h=scores(np.array(record['model']))
    ids=certificates[record['n']]
    assert np.all((h[ids]==h[ids].max(axis=1)[:,None]).sum(axis=1)==1)
    assert len(set(h[ids].argmax(axis=1)))==1
    assert max((p[ids]==p[ids].max(axis=1)[:,None]).sum(axis=0))<=1
    assert len(ids)==capacity[str(record['n'])]['flexible']['capacity']
