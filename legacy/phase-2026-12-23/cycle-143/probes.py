"""Execute adaptive phase-setting experiments, checking every possible transcript."""
from pairing import HERE,np,json
def run(mode):
    n=256
    angle=(np.arange(n)+.5)*2*np.pi/n
    u=np.stack([np.cos(angle),np.sin(angle)],axis=1)
    # A physical setting changes the comparator's threshold/orientation before measurement.
    phases=np.arange(n)*2*np.pi/n
    freq=1 if mode=='directional' else 4
    response=np.sin(freq*(angle[None]-phases[:,None]))>0.
    # Two service actions estimate the residual X, a third chooses a phase for a new operation.
    # Expected radius under independent unit Gaussian coordinates is sqrt(pi/2).
    service=np.sqrt(np.pi/2)*u
    operation=np.stack([np.cos(4*angle),np.sin(4*angle)],axis=1)
    cells=[np.arange(n//2),np.arange(n//2,n)]
    rows=[]
    for depth in range(7):
        gain=phase_gain=risk=0.
        for c in cells:
            gain+=len(c)/n*np.sum(service[c].mean(0)**2)
            phase_gain+=len(c)/n*np.linalg.norm(operation[c].mean(0))
            residual=2*u[c].T@u[c]/len(c)-np.eye(2)
            risk+=len(c)/n*np.sum(residual**2)
        rows.append(dict(depth=depth,outcomes=len(cells),service_trace=gain,phase_reward=phase_gain,
                         quadratic_moment_deviation=risk))
        nc=[]
        for c in cells:
            if mode=='repeat':p=0
            else:p=int(np.argmin(abs(response[:,c].sum(1)-len(c)/2)))
            for bit in (False,True):
                group=c[response[p,c]==bit]
                if len(group):nc.append(group)
        cells=nc
    return rows
if __name__=='__main__':
    out={k:run(k) for k in ('invariant','repeat','directional')}
    assert max(r['quadratic_moment_deviation'] for r in out['invariant'])<1e-24
    (HERE/'probes.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in out.items():print(k,v[-1])
