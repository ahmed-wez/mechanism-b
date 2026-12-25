"""Reproducible four-output design: balance curvature with two disjoint magnitude intervals."""
from instrument import HERE,np,norm,json
from scipy.optimize import brentq,minimize_scalar
def instrument(a):
    b=brentq(lambda b:b*norm.pdf(b)-a*norm.pdf(a),1.,12.)
    mass=2*(norm.cdf(a)-.5+norm.sf(b))
    moment=2*(norm.pdf(0)-norm.pdf(a)+norm.pdf(b))
    other=np.sqrt(2/np.pi)-moment
    gain=moment**2/mass+other**2/(1-mass)
    return b,gain,moment/mass,other/(1-mass)
if __name__=='__main__':
    opt=minimize_scalar(lambda a:-instrument(a)[1],bounds=(.001,.995),method='bounded')
    a=opt.x;b,gain,_,_=instrument(a)
    curvature=2*(-a*norm.pdf(a)+b*norm.pdf(b))
    assert abs(curvature)<1e-12 and gain>2/np.pi
    result=dict(a=a,b=b,one_use_gain=gain,identical_repeated_gain=gain,curvature_moment=curvature)
    (HERE/'fixed.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
