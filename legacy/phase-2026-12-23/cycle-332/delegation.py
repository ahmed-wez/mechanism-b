"""Founder chooses a neutral body before an irrevocably beneficiary-directed editor acts."""
from options import *
opts=options([i for i,c in enumerate(codes) if equivalent(c)])
out={}
for r in (F(7,5),F(2),F(371,100)):
    def cash(v):return (v[0]+r*v[1])/(1+r)
    data=[]
    for s,vs in opts.items():
        high=max(map(sum,vs))
        winners=[v for v in vs if sum(v)==high]
        data.append((min(map(cash,winners)),s,winners))
    val,chosen,w=max(data)
    private=max(cash(v) for vs in opts.values() for v in vs)
    out[str(r)]=dict(private=str(private),guaranteed_with_delegate=str(val),body=chosen,
                     delegate_choices=[list(map(str,v)) for v in w],gap=float(private-val))
out['screened_regimes']=[]
for lo,hi,v,owners in envelope(opts):
    witness=[s for s in owners if {p for p in opts[s] if sum(p)==max(map(sum,opts[s]))}=={v}]
    out['screened_regimes'].append(dict(interval=[str(lo),str(hi)],witnesses=sorted(witness),outcome=list(map(str,v))))
print(json.dumps(out,indent=2))
