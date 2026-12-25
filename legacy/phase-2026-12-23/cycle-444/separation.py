"""Independent feasibility test: tile the coverage intervals around distinguishable loads."""
from functools import cache
from itertools import product

def covers(n,a,b):
    @cache
    def place(first,last):
        if first>=n:return True
        return any(place(z+a+1,z) for z in range(first-a,first+a+1)
                   if last is None or z-last>=2*b+1)
    return place(0,None)

for n,a,b in product(range(1,31),range(5),range(6)):
    assert covers(n,a,b)==(n<=2*a+1 or a>=b)
print('integer physical coverage: 900 independently solved size/bound combinations')
