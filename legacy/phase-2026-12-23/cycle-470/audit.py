"""Replay physical Born probabilities and check the optimized frontier independently."""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from choice import ROOT,V,data

def physical(inst,sign):
    # Computational eigenstates for the early observable; conjugate real basis for the late one.
    e=np.eye(2)
    minor=inst['minority']
    d=np.zeros(2);d[minor]=inst['a'];d[1-minor]=inst['b']
    ops=[np.diag(np.sqrt(d)),np.diag(np.sqrt(1-d))]
    early=0.;late=0.
    conjugate=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    for j,K in enumerate(ops):
        guess=minor if j==0 else 1-minor
        early+=float(np.linalg.norm(K@e[sign])**2)*(guess==sign)
        late+=.5*abs(e[sign]@K@e[sign])**2
        late+=.25*sum(abs(v@K@v)**2 for v in conjugate)
    return early,late

def check_opt(p):
    # Maximize directly over two independent event probabilities, nesting concave scalar searches.
    q=min(p,1-p)
    def gain(a,b):
        return q*a-(1-q)*b+V/4*((a*b)**.5+((1-a)*(1-b))**.5-1)
    def maximize(f):
        opt=minimize_scalar(lambda z:-f(z),bounds=(0,1),method='bounded',options={'xatol':1e-13})
        return max(f(0),f(1),-opt.fun)
    return maximize(lambda a:maximize(lambda b:gain(a,b)))

def main():
    plans=json.loads((ROOT/'instruments.json').read_text());scores=json.loads((ROOT/'results.json').read_text())
    x,y,train,test=data();conditional={}
    for name,tree in plans.items():
        rows=[]
        for i in test:
            node=tree;count=0
            while node[0]=='read':
                node=node[2+int(x[i,node[1]])];count+=1
            inst=node[1];e,l=physical(inst,int(y[i]));rows.append([e,l,e+V*l-count*.008])
            if name=='P2':
                conditional.setdefault(inst['p'],[]).append(int(y[i]))
        assert np.max(abs(np.mean(rows,axis=0)-[scores[name][k] for k in ('early','late','founder')]))<1e-10
    from choice import instrument,scores as analytic
    for p in np.linspace(.05,.95,19):
        inst=instrument(p,False)
        val=sum(pr*(analytic(inst,s)[0]+V*analytic(inst,s)[1]) for s,pr in [(1,p),(0,1-p)])
        assert abs(val-max(p,1-p)-V-check_opt(p))<1e-7
    print('Verified all nine deployments and 19 independent numerical optima.')
    for p,ys in conditional.items():print('train p, test successes/count',p,sum(ys),len(ys))
    print('paired SE',scores['P2']['paired_SE_vs_H2'])
if __name__=='__main__':main()
