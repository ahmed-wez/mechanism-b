"""Calibrated-motive test with refusal and a binding external action rule."""
from investigate import HERE,np,json
def evaluate(path):
    svc=sum(i['service'] for i in path)
    div=sum(i['diversion'] for i in path)
    return dict(service=svc,diversion=div,break_even=svc/div,private=svc+.5*div)
def run(row):
    options={k:evaluate(v) for k,v in row.items()}
    # Aggregate public service contract over all six stages. Compare direct and binding actions.
    # Use all threshold intervals, not a fitted human harm weight.
    cut=sorted({0.}|{v['break_even'] for v in options.values()})
    segments=[]
    for a,b in zip(cut,cut[1:]+[float('inf')]):
        price=(a+b)/2 if np.isfinite(b) else 2*a+1.
        voluntary=[(v['private'],k) for k,v in options.items() if v['service']>=price*v['diversion']]
        best=max(voluntary+[(0.,'outside')])[1]
        # A credibly binding action multiplier, permitted equally to internal or external control.
        def binding(v):
            alpha=min(1.,np.sqrt(v['service']/(price*v['diversion'])))
            return v['service']+(alpha-.5*alpha**2)*v['diversion']
        constrained=max(options,key=lambda k:binding(options[k]))
        segments.append(dict(low=a,high=b if np.isfinite(b) else None,representative=price,unbound=best,
                             bound_at_representative=constrained))
    return dict(options=options,segments=segments)
if __name__=='__main__':
    out=[run(r) for r in json.loads((HERE/'inheritance.json').read_text())]
    (HERE/'choices.json').write_text(json.dumps(out,indent=2)+'\n')
    for k in out[0]['options']:
        print(k,{key:round(np.mean([r['options'][k][key] for r in out]),5) for key in out[0]['options'][k]})
    print(out[0]['segments'])
