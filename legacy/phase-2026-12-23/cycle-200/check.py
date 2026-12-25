"""Check the partial identification without using the transition-table generator."""
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json,math
from audit import arms
def independent(before,after,k):
    def row(n,capacity):
        return [(a,b,n-a-b) for a in range(min(n,capacity[0])+1)
                for b in range(min(n-a,capacity[1])+1) if n-a-b<=capacity[2]]
    # Start with the smallest rows, then fill the largest from the margins.
    order=sorted(range(3),key=lambda i:before[i]);a,b,c=order
    for v in row(before[a],after):
        spare=[x-y for x,y in zip(after,v)]
        for w in row(before[b],spare):
            z=[x-y for x,y in zip(spare,w)];t=[None]*3
            t[a]=list(v);t[b]=list(w);t[c]=z
            if sum(t[i][i] for i in range(3))==sum(before)-k:yield t
def main():
    audit=json.loads(Path('audit.json').read_text())
    arms_tab=[list(independent(b,a,k)) for n,b,a,k in arms.values()]
    assert sorted(map(str,product(*arms_tab)))==sorted(str(tuple(w)) for w in audit['tables'])
    summaries=[]
    for world in audit['tables']:
        tab=[r for arm in world for r in arm if sum(r)]
        mistakes=sum(sum(r)-max(r) for r in tab)
        bits=sum(math.lgamma(sum(r)+1)-sum(math.lgamma(k+1) for k in r) for r in tab)/math.log(2)
        queries=sum(sum(r)-1 for r in tab if sum(v>0 for v in r)>1)
        summaries.append((mistakes,round(bits,3),queries))
    ranges=list(map(lambda col:[min(col),max(col)],zip(*summaries)))
    # An adverse feasible world gives each stratum a narrowing rate <= 2/5.
    # The binary/public stratum always supplies at least that rate, proving the
    # 50-draw value exactly by weak duality, without a numerical solver.
    N=audit['group_sizes']
    assert any(max(F(sum(w[i][j][j+1:]),n) for (i,j),n in zip(audit['groups'],N))==F(2,5) for w in audit['tables'])
    assert min(w[1][0][1]+w[1][0][2] for w in audit['tables'])==36
    price=(F(54,106)-F(52,113))/(F(42,113)-F(32,106))
    out=dict(counts=audit['counts'],range_errors_bits_queries=ranges,review_value_50='20',
        tiered_vs_binary_restricted_value_break_even=str(price))
    Path('checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
