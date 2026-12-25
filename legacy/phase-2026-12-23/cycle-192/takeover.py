"""Execute an observed first operation, then hand all remaining decisions to protection."""
from observe import investigator,evaluate,Path,json,BASE
from fractions import Fraction as F
def main():
    tabs=json.loads((BASE/'cycle-188/learning.json').read_text())['tables'];rows={}
    for name,avail,qq in [('paid',True,[7]),('informed',False,[1,2,4])]:
        plan=investigator(tabs,avail);cases=[]
        for qs in qq:
            root=(255,0,qs,4)
            _,_,rr,_=plan(root,0)
            for op in rr:
                direct,groups,_=plan.moves(root)[op];children={}
                for o,g in groups.items():children[o]=plan(g,-1)[1]
                nums=evaluate((*op,children),tabs,[i for i in range(3) if qs>>i&1])
                cases.append(dict(qs=qs,op=op,total=nums))
        rows[name]=cases
    print({k:sorted({tuple(r['total'][:3]) for r in v}) for k,v in rows.items()})
    Path('takeover.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
