"""Adaptive calibration-only stochastic adapter. No true error rate passed to the factory."""
from fractions import Fraction as F
import random


def coin(rng,prob):
    return rng.randrange(prob.denominator)<prob.numerator


def amplify(control,rng):
    level,index,scale=1,1,F(4)
    while level:
        threshold=2*(index+2)**2
        if level==threshold:
            boost=F((index+2)**2,(index+1)*(index+3))
            if not coin(rng,(1/boost)**level):
                return False
            scale*=boost
            index+=1
            continue
        # Race with relative weights scale*a for down and one for up.
        while True:
            if not coin(rng,scale/(1+scale)):
                level+=1
                break
            if control():
                level-=1
                break
    return True


def flip_output(control,rng):
    if not rng.getrandbits(1):
        return False
    # Geometric many successful amplified draws; flip on the first failure.
    while rng.getrandbits(1):
        if not amplify(control,rng):
            return True
    return False


def test():
    for a in (F(1,16),F(3,32),F(1,8)):
        rng=random.Random(18000+a.numerator*100+a.denominator)
        errors=cost=peak=0
        n=20000
        for i in range(n):
            used=[0]
            def control():
                used[0]+=1
                return coin(rng,a)
            # Alternating known fixture value and a deliberately nonrenewing common fault.
            x=i%2
            shared=(i//7)%2
            pair=(x^shared^coin(rng,a))^shared
            reported=pair^flip_output(control,rng)
            errors+=reported!=x
            cost+=used[0]
            peak=max(peak,used[0])
        print('continuum',a,'trials',n,'errors',errors,'control pairs',cost,'max',peak)


if __name__=='__main__':
    test()
