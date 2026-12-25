from assay import *
def main():
    data=json.loads((D/'assay.json').read_text());old=json.loads((D/'results.json').read_text());shift=json.loads((D/'shift.json').read_text())
    r=max(shift['intervals'],key=lambda v:v['H_loss']);u=law(36);v=law(84);s=float(F(r['alpha']));mu=(1-s)*u/u.sum()+s*v/v.sum()
    f=branch(mu)
    def decode(i):
        k,v=divmod(i,16384)
        return k,(np.array(divmod(v,128))[:,None]>>np.arange(7))&1
    for x,i in [(0,r['h']),(3/103,r['mixed'])]:
        diff=scores(f,*best(f,np.full(7,x)))-scores(f,*decode(i))
        assert abs(diff.sum(1)@np.array([1-x,x]))<1e-10
    answers=[]
    for g,record in enumerate(data):
        coeff=np.array([float(F(part['delta'])) for part in record['parts']]);x=np.array(old[g]['witness'])*.99
        gap=coeff@x/7;assert gap>0
        answers.append(dict(goal=g,pure_report='tie',tilted_report='strict',tilted_gap=gap,mean_bound_at_tolerance_001=.001/min(coeff)))
    (D/'checks.json').write_text(json.dumps(dict(reports=answers,shift_replay=r),indent=2)+'\n')
    print(answers)
if __name__=='__main__':main()
