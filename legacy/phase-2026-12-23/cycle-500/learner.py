"""Conventional gradient updates, local preservation, and reversible objective encoding."""
import numpy as np

def balance(f):
    return float(f[:,0]@f[:,0]-np.sum(f[:,1:]**2))
def prediction(f):
    return f[:,0]@f[:,1:]
def ratio(f):
    return np.linalg.norm(f[:,0])/np.linalg.norm(f[:,1:])
def rescale(f,s):
    return np.column_stack((s*f[:,0],f[:,1:]/s))
def encode(f,sign):
    r=ratio(f)
    stored=np.exp(sign*np.log1p(r))
    return rescale(f,np.sqrt(stored/r))
def decode(f):
    stored=ratio(f)
    r=np.expm1(abs(np.log(stored)))
    if r<=0 or not np.isfinite(r):
        raise ArithmeticError('singular objective encoding')
    return rescale(f,np.sqrt(r/stored))
def ordinary(f,g,guard=False):
    size=np.linalg.norm(g)
    if size==0:return f.copy()
    v=g/size
    step=min(.45*size,.65)
    a,w=f[:,0],f[:,1:]
    if guard and balance(f)>0:
        denom=a@a-np.sum((w@v)**2)
        if denom>0:
            # Retain at least one tenth of today's margin whenever clipping is needed.
            step=min(step,np.sqrt(.90*balance(f)/denom))
    return np.column_stack([a-step*(w@v),w-step*np.outer(a,v)])
def update(f,g,mode):
    if mode=='ordinary' or mode=='guard':
        return ordinary(f,g,mode=='guard')
    sign=1 if balance(f)>0 else -1
    return encode(ordinary(decode(f),g),sign)
