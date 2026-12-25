"""Exact certificates for the early-message bound and fixed timing mixture."""
import json
from fractions import Fraction
from pathlib import Path
import sympy as sp
def main():
    data=json.loads(Path('timing.json').read_text());reg=data['regret']
    forced={}
    for i,row in enumerate(reg):
        if row.count(0)==1:forced.setdefault(row.index(0),2*(i+1))
    cover=data['cover'];assert set(forced)==set(cover)
    assert all(min(row[i] for i in cover)==0 for row in reg)
    lp=data['minimax'];cols=list(map(int,lp['read_mix']));masks=list(map(int,lp['goal_mix']))
    mat=sp.Matrix([[reg[k//2-1][i] for i in cols] for k in masks]);n=len(cols);ones=sp.ones(n,1)
    def mixture(A):
        raw=A.inv()*ones
        return raw/sum(raw),1/sum(raw)
    p,v=mixture(mat);q,w=mixture(mat.T)
    assert min(p)>0 and min(q)>0 and v==w
    assert max(sum(prob*row[j] for j,prob in zip(cols,p)) for row in reg)==v
    assert min(sum(prob*reg[k//2-1][j] for k,prob in zip(masks,q)) for j in range(16))==v
    auth=json.loads(Path('authority.json').read_text());vals=auth['values']
    gaps=[a-b for a,b in zip(vals[0],vals[1])]
    output=dict(forced=forced,regret=str(v),accuracy_loss=str(v/3823),ties_matter=sum(a!=b for a,b in zip(*vals[1:])),
        median_loss=sorted(gaps)[len(gaps)//2],mixed_first={str(i):str(w) for i,w in zip(cols,p)},worst_prior={str(i):str(w) for i,w in zip(masks,q)})
    print(output);Path('checks.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
