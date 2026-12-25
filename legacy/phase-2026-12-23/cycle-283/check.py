"""Scalar verification of renewal preservation and maximal zero-bit savings."""
import json
from pathlib import Path
from inheritance import ancestral,held
rec=json.loads(Path(__file__).with_name('results.json').read_text())
for mask,answer,reference,chosen in rec['blind_table']:
    targets=[w^pol for w in range(256) if (ancestral[w] or held[w]) and w&mask==answer for pol in (0,255)]
    def status(action):
        return tuple((action^w).bit_count()<=2 for w in targets)
    expected=status(reference)
    assert status(chosen)==expected
    for action in range(256):
        if action.bit_count()<chosen.bit_count():assert status(action)!=expected
assert sum(x['multiplicity'] for x in rec['changes'])==152
print('Verified',len(rec['blind_table']),'public decision cells')
