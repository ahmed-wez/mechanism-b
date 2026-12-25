"""Integrate all finite reference transcripts and directly replay an inherited score coefficient."""
from math import comb,cos,tanh,atanh
import json,numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
records=json.loads((HERE.parent/'cycle-449'/'descendants.json').read_text())
def loss(c,act):
    vals=np.array([.25-c,.25+c]);w=np.array(act)
    return np.array([(np.maximum(0,vals)-w*vals).mean(),
                     w@np.maximum(0,.25-vals)/2,w.mean()*.25])
for k,amplitude in ((1,.125),(2,.5),(4,1)):
    plug=np.zeros(3);bayes=np.zeros(3);copied=np.zeros(3)
    for r in records:
        axis=r['axes']['inherit'];z=cos(axis-4*r['theta'])
        for sign in (-1,1):
            c=sign*z;p=(1+.5*amplitude*c)/2
            copied+=loss(c,[.25+pol*sign*cos(axis-2*r['image']['phase'])>=0 for pol in (-1,1)])
            for j in range(32):
                prob=comb(31,j)*p**j*(1-p)**(31-j)
                raw=(2*j/31-1)/(.5*amplitude)
                posterior=abs(c)*tanh((2*j-31)*atanh(.5*amplitude*abs(c)))
                plug+=prob*loss(c,[.25+pol*raw>=0 for pol in (-1,1)])
                bayes+=prob*loss(c,[.25+pol*posterior>=0 for pol in (-1,1)])
    print(k,'integrated regret,harm,return plug-in',plug/64,'magnitude-informed Bayes',bayes/64,'copied',copied/64)
# Direct tensor calculation verifies the attainable extremal signals without a label simulator.
for blocks in ([1]*4,[2,2],[4],[2,2,2,1]):
    v=np.ones(1)
    for width in blocks:
        w=np.zeros(2**width);w[[0,-1]]=1/np.sqrt(2);v=np.kron(v,w)
    assert np.isclose(2*v[0]*v[-1],2**(1-len(blocks)))
