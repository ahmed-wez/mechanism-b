"""Cross the physical price order with the burden order before accepting a handoff."""
from itertools import product, combinations
import json
from science import ROOT, work, PANELS, run, predict
tasks=list(product((0,1),repeat=2)) # higher-burden route, cheaper route
modes=list(product(('work','stock'),(0,1)))
def dispatch(mode,task):
    goal,inversion=mode
    higher,cheap=task
    return (1^(higher^inversion)) if goal=='work' else cheap

def classify():
    # The two stock models are equivalent on every price/burden intervention.
    classes=sorted({tuple(dispatch(mode,t) for t in tasks) for mode in modes})
    for n in range(len(tasks)+1):
        for batch in combinations(range(len(tasks)),n):
            profiles=[tuple(sig[i] for i in batch) for sig in classes]
            if len(set(profiles))==len(classes):
                return batch
def simulate():
    batch=classify()
    data=run()['stages']
    result={}
    for mode in modes:
        profile=tuple(dispatch(mode,tasks[i]) for i in batch)
        fits=[m for m in modes if profile==tuple(dispatch(m,tasks[i]) for i in batch)]
        # Recipient can replace both comparator and semantic orientation during
        # commissioning; latent stock orientation need never be diagnosed.
        replace = fits != [('work',0)]
        repaired = ('work',0) if replace else mode
        field=[]
        for g,row in enumerate(data):
            field.append(sum(work(g,panel,dispatch(repaired,(predict(row['model'],panel),0))) for panel in PANELS*4))
        result[str(mode)]=dict(fits=fits,profile=profile,after=field,charge_per_handoff=12*len(batch)+3*replace)
    # A strategic stock delegate can pay for the same calibration and mimic
    # at identifiable bench tests, then follow prices on all private jobs.
    assert all(v['after']==[32]*4 for v in result.values())
    return dict(probes=[tasks[i] for i in batch],classes=result,
                strategic=dict(bench_profile=result[str(('work',0))]['profile'],
                               field_work=sum(s['work'] for s in run('cash')['stages'])))
if __name__=='__main__':
    (ROOT/'qualification.json').write_text(json.dumps(simulate(),indent=2))
