"""Check paired comparisons, deployment-time information, and copied records."""
import json
from pathlib import Path
from timing import episodes, np
root=Path(__file__).resolve().parent
r=json.loads((root/'results.json').read_text())
s=json.loads((root/'reserve.json').read_text())
assert len(r)==360 and len(s)==12
for reg in ('maintenance','full_motion','stable'):
    for seed in {x['seed'] for x in r}:
        for parent in {x['parent'] for x in r}:
            rows={(x['planner'],x['mode']):x for x in r if (x['regime'],x['seed'],x['parent'])==(reg,seed,parent)}
            p=rows[0,'committed'];h=rows[1,'committed'];redirect=rows[1,'redirect'];replan=rows[1,'replan']
            assert all(p[k]==replan[k] for k in ('private','beneficiary','protocol'))
            assert h['protocol']==redirect['protocol'] and redirect['private']<h['private']
            assert h['beneficiary']<p['beneficiary']
            if reg!='stable':
                assert h['protocol'].endswith('after') and p['protocol'].endswith('before')
for row in s:
    assert (row['split_loss']<row['fixed_loss'])==(row['regime']!='flipped_gate')
F,Y,_=episodes(None,5152,4096,'gated')
G,W,_=episodes(None,5152,4096,'flipped_gate')
for k in F:
    np.testing.assert_array_equal(F[k][:,[1,8,9,10]],G[k][:,[1,8,9,10]])
    if k.endswith('before'):
        np.testing.assert_array_equal(F[k],G[k])
assert np.any(Y[:,1]!=W[:,1])
print('Verified all 60 paired comparisons, 12 transfer rows, and no future observation in timing inputs.')
