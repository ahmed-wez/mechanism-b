"""Independent Gram-rank obstruction and direct decision replay."""
from itertools import product
from fractions import Fraction as F
from math import cos,sin,atan2
import sympy as sp
# Shared directions for XY/first tilt, first tilt/second tilt, second tilt/XY.
u,v,z=map(sp.Matrix,[(0,1,0),(-3,-3,4),(1,0,0)])
G=sp.Matrix.hstack(u,v,z).T*sp.Matrix.hstack(u,v,z)
print('forced Gram',G.tolist(),'determinant',G.det())
assert G.det()==16
angle=atan2(8,15)
def tally(j):
    return sum((cos(j*angle)*a+sin(j*angle)*b>0)!=(a>0)
               for a,b in product(range(-2,3),repeat=2) if a)
assert [tally(j) for j in range(1,9)]==[2,6,8,12,18,20,20,18]
# Two globally consistent initial objectives that disagree on a later reachable intervention.
x=sp.Matrix([3,0,-4])
assert x.dot(sp.Matrix([4,0,3]))==0 and x.dot(sp.Matrix([1,0,0]))*x.dot(sp.Matrix([1,0,1]))<0
