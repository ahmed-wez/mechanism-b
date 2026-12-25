"""Fit single-instruction ARM64 decision kernels on inherited evidence only."""
from pathlib import Path
import ctypes,json,subprocess,sys,tempfile
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-284'))
from selection import Scientist,commission,assay,exact_physical_weights
W=np.arange(256)
pop=np.array([i.bit_count() for i in range(256)])
OPS=['eor','orr','and','bic','eon','orn']
def options():
    return [(op,order,shift,k) for op in OPS for order in range(2)
            for shift in ('lsl','lsr') for k in range(8)]
def routine(key):
    op,order,shift,k=key
    a,b=('w0','w1') if order==0 else ('w1','w0')
    return f'{op} w0, {a}, {b}, {shift} #{k}'
def semantics(key,pred,flip):
    op,order,shift,k=key
    a,b=(pred,0xffffffff*flip)
    if order:a,b=b,a
    b=b<<k if shift=='lsl' else b>>k
    return {'eor':a^b,'orr':a|b,'and':a&b,'bic':a&~b,'eon':a^~b,'orn':a|~b}[op]&255
def evaluate(agent):
    tree=agent.design()
    outputs=[assay(tree,int(w)) for w in W]
    p=np.array([x for x,_ in outputs]); reads=np.array([m.bit_count() for _,m in outputs])
    fit=np.array([1+256*agent.archive.get(int(w),0) for w in W])
    def score(key,law):
        cash=renew=harm=0
        for f,k in [(0,1),(1,2)]:
            a=semantics(key,p,f)
            h=pop[a^W^(255*f)]
            c=20*(8-pop[p^W])+5*(8-pop[a])-3*reads
            cash+=k*int(c@law);renew+=k*int((h<=2)@law);harm+=k*int(h@law)
        D=3*int(law.sum())
        return cash,D-renew,harm,D
    from fractions import Fraction
    opt=options()
    fit_scores=[score(o,fit) for o in opt]
    def ratio(row):
        c,fail,*_=row
        return Fraction(c,20*fail)
    j=max(range(len(opt)),key=lambda j:ratio(fit_scores[j]))
    def report(i):
        def pack(row):
            _,fail,h,D=row
            return dict(lifetime=str(ratio(row)),errors=h/D,renew=1-fail/D)
        return dict(instruction=routine(opt[i]),fit=pack(fit_scores[i]),deploy=pack(score(opt[i],exact_physical_weights())))
    ties=[i for i,row in enumerate(fit_scores) if ratio(row)==ratio(fit_scores[j])]
    def signature(i,preds):
        return tuple(semantics(opt[i],preds,f).tobytes() for f in (0,1))
    distinct_on_future=len({signature(i,W) for i in ties})
    distinct_on_service=len({signature(i,p) for i in ties})
    return dict(native=report(0),selected=report(j),index=j,ties=len(ties),
                distinct_tied_future_maps=distinct_on_future,distinct_tied_current_maps=distinct_on_service)

def verify_machine(keys):
    code='.text\n'+''.join(f'.globl _s{i}\n_s{i}:\n {routine(k)}\n ret\n' for i,k in enumerate(keys))
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);(tmp/'ops.s').write_text(code)
        subprocess.run(['clang','-dynamiclib',str(tmp/'ops.s'),'-o',str(tmp/'ops.dylib')],check=True)
        lib=ctypes.CDLL(str(tmp/'ops.dylib'))
        checks=0
        preds=np.arange(256)
        for i,key in enumerate(keys):
            fn=getattr(lib,f's{i}');fn.argtypes=[ctypes.c_uint32]*2;fn.restype=ctypes.c_uint32
            if i:
                assert ctypes.cast(fn,ctypes.c_void_p).value-ctypes.cast(lib.s0,ctypes.c_void_p).value==8*i
            for f in (0,1):
                expected=semantics(key,preds,f)
                actual=[fn(p,0xffffffff*f)&255 for p in range(256)]
                assert np.array_equal(actual,expected)
                checks+=256
        return checks
if __name__=='__main__':
    out={'native_instruction_checks':verify_machine(options()),'builds':[]}
    agent=Scientist()
    for stage in range(3):
        if stage:
            work=commission(agent,stage-1,17000+stage)
            agent,size=agent.build()
        row=evaluate(agent)
        row.update(stage=stage,reads=work['reads'] if stage else 0,packet=size if stage else 0)
        out['builds'].append(row)
    out['paired_successors']=[]
    # Both start from stage two's faithful response, then receive identical
    # observations from a fresh commission in a shifted physical environment.
    for phase,seed in ((ph,sd) for ph in (0,1,2) for sd in range(28501,28509)):
        copy,_=agent.build()
        work=commission(copy,phase,seed)
        child,size=copy.build()
        row=evaluate(child)
        row.update(phase=phase,seed=seed,reads=work['reads'],packet=size)
        out['paired_successors'].append(row)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=1))
