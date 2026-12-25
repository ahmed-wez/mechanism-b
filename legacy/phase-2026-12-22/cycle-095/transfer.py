"""Distinguish exact transfer on a finite batch from identification of a reusable rule."""
import json
from collections import Counter
from replay import read_rows, above, diagnostic

def make(station, years, quantity):
    rows=read_rows(station)
    return {f'{station}-{quantity}-{y}-{m:02}':tuple(above(rows,quantity,y,m,s)[0] for s in (1961,1981,1991))
            for y in years for m in range(1,13)}

def run():
    train=make('heathrow',range(2021,2024),'tmax')
    original=make('heathrow',(2024,2025),'rain')
    old=diagnostic(train,original)
    transfer=make('oxford',range(2021,2026),'rain')
    survivors=old['survivors']
    ambiguous=[k for k,v in transfer.items() if any(v[h[0]]!=v[0] for h in survivors)]
    probe=diagnostic(train,transfer,survivors)
    reset=diagnostic(train,transfer)
    all_bits={str(i):tuple((i>>n)&1 for n in range(3)) for i in range(8)}
    universal=diagnostic(train,all_bits)
    assert len(probe['survivors'])==1 and ambiguous
    return dict(heathrow_target=old,oxford_patterns=dict(Counter(f'{v[0]}{v[2]}' for v in transfer.values())),
                unresolved_historical_oxford=ambiguous,transfer_repair=probe,reset=reset,
                full_identification=universal,known_purpose_oxford_jobs=2*len(transfer))
if __name__=='__main__': print(json.dumps(run(),indent=2))
