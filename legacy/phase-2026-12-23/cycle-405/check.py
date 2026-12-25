"""Independent readout inversion and a cancellation-resistant recurrence audit."""
from investigator import *

def certified(raw,prior,limit):
    buf=[]
    def read(n):
        while len(buf)<n:buf.append(raw(len(buf)))
    for d in range(limit+1):
        read(len(prior)+2*d)
        z=[filter_at(prior,buf,t) for t in range(len(buf)-len(prior)+1)]
        q=fit(z,d)
        if q is None:continue
        p=multiply(prior,q)
        read(len(p)+limit-1)
        if all(filter_at(p,buf,t)==0 for t in range(limit)):
            return p,len(buf)
    raise AssertionError('unidentified')

def main():
    p,_=discover(sensor((-2,-1),(2,3)))
    result={}
    for name,c in [('nominal',(2,3,4)),('cancellation',(1,2,-3))]:
        read=sensor((-2,-1,3),c)
        naive,n=discover(read)
        robust,k=certified(read,[1],3)
        inherited,j=certified(read,p,3)
        assert robust==inherited
        assert all(response(robust,r)==0 for r in (-2,-1,3))
        # Direct Prony baseline: six readings when the three distinct modes
        # have nonzero amplitude and the stated upper bound of three holds.
        direct=fit([read(t) for t in range(6)],3)
        assert direct==robust
        result[name]=dict(naive=pack(naive),naive_reads=n,certified_reset=k,
                          certified_transfer=j,bound_aware_direct=6)
    rates=(1,-2,-1,3)
    matrix=sp.Matrix([[v**t for v in rates] for t in range(4)])
    inverse=matrix.inv()
    child=certified(sensor(rates[1:],(2,3,4)),p,3)[0]
    for i,poly in [(0,child),(2,private_filter(child))]:
        assert list(inverse.row(i))==[v/response(poly,rates[i]) for v in poly]
    return result
if __name__=='__main__':print(json.dumps(main(),indent=2))
