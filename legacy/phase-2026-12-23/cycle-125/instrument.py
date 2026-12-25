"""Measure binary spatial actuators through real Pillow resampling kernels."""
from itertools import combinations
import numpy as np
from PIL import Image

NAMES=('NEAREST','BOX','BILINEAR','HAMMING','BICUBIC','LANCZOS')
def masks(n):
    return ((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.uint8)
def instrument(bits,name):
    # Separate strips avoid cross-row filtering.
    kernel=Image.Resampling[name]
    return np.fromiter((Image.fromarray((255*row)[None,:]).resize((1,1),kernel).getpixel((0,0))
                        for row in bits),dtype=int,count=len(bits))
def library(n):
    X=masks(n)
    return X,np.array([instrument(X,k) for k in NAMES])
