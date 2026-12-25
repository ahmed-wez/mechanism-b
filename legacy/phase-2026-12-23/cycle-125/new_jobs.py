import json
from itertools import product
from fractions import Fraction as F
from founder import solve
from instrument import library
if __name__=='__main__':
    _,y=library(8)
    jobs=list(product(range(0,256,17),(0,255)))
    print(json.dumps({k:solve(y,4,w,c,jobs) for k,w,c in
          [('private',F(0),False),('caring',F(1,10),False),('coarse',F(0),True)]},indent=2))
