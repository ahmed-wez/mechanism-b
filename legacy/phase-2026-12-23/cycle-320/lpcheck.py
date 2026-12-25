"""Independent occupancy LP with histories merged by observed mask and value."""
from frontier import *
from scipy.optimize import linprog
from scipy import sparse
def verify(ph,d,p0):
    w=mass(ph).astype(float);w/=w.sum()
    nodes=[(m,v) for m in range(256) if m.bit_count()<=d for v in range(256) if v&m==v]
    index={s:i for i,s in enumerate(nodes)}
    rows=[];cols=[];values=[];objective=[];private=[];ubrows=[];ubcols=[];ubvalues=[];lim=0
    for i,(m,v) in enumerate(nodes):
        probs=w*((np.arange(256)&m)==v);ones=[probs@t for t in target]
        def var(p,h):
            idx=len(private);private.append(p);objective.append(-h);return idx
        stop=var(sum(probs.sum()-ones[0])/7,sum(probs.sum()-ones[1])/7)
        rows.append(i);cols.append(stop);values.append(1)
        for j in range(7):
            act=var((2*ones[0][j]-probs.sum())/7,(2*ones[1][j]-probs.sum())/7)
            ubrows.extend([lim,lim]);ubcols.extend([act,stop]);ubvalues.extend([1,-1]);lim+=1
        if m.bit_count()<d:
            for k in range(8):
                bit=1<<k
                if m&bit:continue
                act=var(0,0);rows.extend([i,index[m|bit,v],index[m|bit,v|bit]]);cols.extend([act]*3);values.extend([1,-1,-1])
    eq=sparse.coo_matrix((values,(rows,cols)),shape=(len(nodes),len(private)))
    ub=sparse.vstack([sparse.coo_matrix((ubvalues,(ubrows,ubcols)),shape=(lim,len(private))),-np.array(private)[None,:]])
    sol=linprog(objective,A_eq=eq,b_eq=np.r_[1,np.zeros(len(nodes)-1)],A_ub=ub,b_ub=np.r_[np.zeros(lim),-p0],bounds=(0,None))
    assert sol.success;return -sol.fun
def main():
    out=[]
    for r in json.loads((D/'frontiers.json').read_text()):
        ph=r['phase'];p0=float(F(r['p0']));pooled=float(F(r['pooled']));h0=float(F(r['one'][0][1]))
        value=verify(ph,2,p0);assert abs(value-pooled)<1e-7
        row=dict(phase=ph,two=value,unlimited=min(1.,1.5-p0),solo_H=h0)
        if ph==0:
            for d in range(3,9):
                row[str(d)]=verify(ph,d,p0)
                if row[str(d)]>h0+1e-7:break
        out.append(row);print(row,flush=True)
    (D/'checked.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
