from fractions import Fraction as F
from scipy.optimize import linprog

def certify(rows,rhs,obj):
    lp=linprog(obj,A_ub=rows,b_ub=rhs,bounds=(None,None),method='highs')
    def exact(v):return F(float(v)).limit_denominator(10**7)
    if not lp.success:
        assert lp.status==2
        witness=linprog([0]*len(rows),A_eq=[*zip(*rows),rhs],b_eq=[0]*(len(obj))+[-1],method='highs')
        assert witness.success
        w=list(map(exact,witness.x))
        if any(sum(a*b for a,b in zip(w,col))!=0 for col in zip(*rows)) or sum(a*b for a,b in zip(w,rhs))!=-1:
            from sympy import Matrix
            support=[i for i,a in enumerate(witness.x) if a>1e-10]
            mat=Matrix([[rows[i][j] for i in support] for j in range(len(obj))]+[[rhs[i] for i in support]])
            solution,params=mat.gauss_jordan_solve(Matrix([0]*(len(obj))+[-1]))
            assert not params
            w=[F(0)]*len(rows)
            for i,a in zip(support,solution):w[i]=F(int(a.p),int(a.q))
        assert min(w)>=0 and all(sum(a*b for a,b in zip(w,col))==0 for col in zip(*rows))
        assert sum(a*b for a,b in zip(w,rhs))==-1
        return None
    v=list(map(exact,lp.x));y=list(map(exact,lp.ineqlin.marginals))
    def dot(a,b):return sum(x*z for x,z in zip(a,b))
    assert max(y)<=0 and all(dot(r,v)<=h for r,h in zip(rows,rhs))
    if not all(dot(y,col)==ci for col,ci in zip(zip(*rows),obj)):
        from sympy import Matrix
        support=[i for i,a in enumerate(lp.ineqlin.marginals) if a < -1e-10]
        mat=Matrix([[rows[i][j] for i in support] for j in range(len(obj))])
        solution,params=mat.gauss_jordan_solve(Matrix(obj))
        assert not params
        y=[F(0)]*len(rows)
        for i,a in zip(support,solution):y[i]=F(int(a.p),int(a.q))
    assert max(y)<=0 and all(dot(y,col)==ci for col,ci in zip(zip(*rows),obj))
    assert dot(rhs,y)==dot(obj,v)
    return v,dot(obj,v)
