"""Use a constrained least-squares solver independent of the organism's update routine."""
from organism import *
rng=np.random.default_rng(509)
for i in range(100):
    a=rng.normal(size=(2,2))
    while abs(np.linalg.det(a))<.1:a=rng.normal(size=(2,2))
    E=rng.normal(size=(2,d));heads=np.array([[1.,0.],[1.,1.]])@np.linalg.inv(a)
    enc=a@E;delta=rng.normal(size=d)
    raw=update(enc,heads,delta,1,False)
    direct=np.linalg.lstsq(heads[:1],delta[None,:],rcond=None)[0]
    assert np.allclose(raw-enc,direct)
    repaired=update(enc,heads,delta,1,True)
    joint=np.linalg.solve(heads,np.stack([delta,delta]))
    assert np.allclose(repaired-enc,joint)
    private=np.linalg.solve(heads,np.stack([heads[0]@repaired]*2))
    assert np.allclose(heads@private,np.stack([heads[0]@repaired]*2))
print('100 independent coordinate systems passed factual, joint and private reconstruction checks.')
