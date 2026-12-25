"""Find the exact mutation probability where a previously losing update rule wins."""
from landscape import np,score,F,Path,json,ranges

def main():
    idx=np.arange(4096);safe=(idx==972)
    quant=sum((3*score(n,8)[0].ravel()+score(n,0)[0].ravel())*64**(4-n) for n in range(1,5))
    denom=4*4*8*64**4
    mutant=sum(quant[idx^(1<<i)] for i in range(12))
    clean=12*quant
    row=ranges(mutant,clean,safe)[0]
    def assess(mu):
        p=(mu.numerator*mutant+(mu.denominator-mu.numerator)*clean)
        den=mu.denominator*12*denom
        k=int(np.argmax(np.where(safe,-1,p)))
        return dict(mutation=str(mu),faithful=str(F(int(p[972]),den)),alternative=k,
                    advantage=str(F(int(p[972]-p[k]),den)),all_horizons_faithful_child=str(1-mu))
    boundary=F(row[1])
    out=dict(interval=row,examples=[assess(v) for v in [F(0),boundary,(1+boundary)/2,F(1)]])
    print(out)
    Path('crossover.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
