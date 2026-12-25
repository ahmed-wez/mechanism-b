"""Rotate controller order, run independent files, and preserve timing variability."""
from offers import run
from pathlib import Path
import tempfile,json,statistics
def compare(root):
    modes=('internal','external','hybrid','retained copy')
    rows=[]
    for i in range(4):
        folder=root/str(i);folder.mkdir()
        rows.append(run(folder,modes[i:]+modes[:i]))
    timing={}
    for m in modes:
        ts=[r[m]['median_ns'] for r in rows]
        timing[m]={'each_run_median_ns':ts,'median_of_medians_ns':int(statistics.median(ts)),
                   'worker_starts_ns':[r[m]['worker_start_ns'] for r in rows]}
        assert all(r[m]['cash']=='17/8' and r[m]['surplus']=='9/4' for r in rows)
    return timing
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:print(json.dumps(compare(Path(d)),indent=2))
