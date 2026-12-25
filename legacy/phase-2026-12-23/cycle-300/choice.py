"""One shared actuator. Founder selects using fitted expectations before target scoring."""
from moment_basis import *

own = np.arange(1, 8)
observations = experiments(3)
actual = exact_physical_weights()
rows = []
for record in json.loads((HERE.parent/'cycle-296/results.json').read_text()):
    if record['paid']:
        continue
    fitted = np.array(record['model'])
    m, x = moments(fitted, experiments(2))
    _, test = moments(fitted, observations)
    proposals = {}
    for label, keep, target in [('internal',protected,protected),('private',own,own),
                                ('external',protected,protected),('retained_override',protected,own),
                                ('reset',np.array([],int),own)]:
        basis = compile_basis(x,m/m.sum(),keep)
        if label=='retained_override':
            train_z = x @ basis
            sqrt = np.sqrt(m[:,None])
            readout = np.linalg.lstsq(sqrt*train_z,sqrt*x[:,target],rcond=None)[0]
        else:
            readout = basis[target].T
        actions = np.where(test @ basis @ readout < -1e-10,-1,1)
        # Check scores directly against all compatible worlds, without conditional moments.
        def score(law,idx):
            total=0
            for ob,action in zip(observations,actions):
                total += law[ob] @ (features[ob][:,idx]==action).sum(axis=1)
            return float(total/(56*law.sum()*7))
        proposals[label] = dict(fitted_founder=score(fitted,own),founder=score(actual,own),
                                beneficiary=score(actual,protected))
    assert proposals['external']==proposals['internal']
    assert proposals['private']['fitted_founder'] >= max(v['fitted_founder'] for v in proposals.values())-1e-12
    rows.append(dict(n=record['n'],proposals=proposals))
print(json.dumps(rows,indent=2))
(HERE/'choices.json').write_text(json.dumps(rows,indent=2)+'\n')
