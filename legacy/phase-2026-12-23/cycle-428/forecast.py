"""Score the same predictive belief used for both a scientific forecast and the decision."""
from fractions import Fraction as F
for n in (1,8,32,128):
    sq=accuracy=F(0)
    for s in range(n+1):
        f=n-s
        mean=F(s+1,n+2)
        odds=F(2)**(s-2*f)/10
        rival=(F(3,7)+odds*F(6,7))/(1+odds)
        assert (rival>F(1,2))==(mean>F(2,3))
        sq+=(rival-mean)**2/(n+1)
        if (mean>F(1,2))!=(mean>F(2,3)):
            accuracy+=abs(2*mean-1)/(n+1)
    print(n,'excess Brier',float(sq),'additional private accuracy with calibrated private action',float(accuracy))
def integral(a,b,q):return ((b-q)**3-(a-q)**3)/3
print('asymptotic exact mimic Brier gap',integral(F(0),F(2,3),F(3,7))+integral(F(2,3),F(1),F(6,7)))
