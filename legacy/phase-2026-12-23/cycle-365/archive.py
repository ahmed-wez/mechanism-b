"""Audit public performance metadata and information flow; never execute archived agent code."""
from pathlib import Path
import ast,hashlib,json,re,sys
from fractions import Fraction as F
def load(path):
    blob=Path(path).read_bytes()
    return json.loads(blob),hashlib.sha256(blob).hexdigest()
def score(row,key):
    return F(re.search(r'Median:\s*([\d.]+)%',row[key]).group(1))/100
def inspect(source):
    env={};roles={};calls=[];fields={}
    def read(n):
        if isinstance(n,ast.Name):return env.get(n.id,frozenset())
        if isinstance(n,ast.Constant):return frozenset()
        if isinstance(n,ast.List):return frozenset().union(*(read(x) for x in n.elts))
        if isinstance(n,ast.Subscript):return read(n.value)[ast.literal_eval(n.slice)]
        if isinstance(n,ast.Call):
            name=n.func.id
            if name=='LLMAgentBase':return ()
            inputs=read(n.args[0])
            k=len(calls);calls.append((name,sorted(inputs)))
            outputs=[]
            for f in roles[name]:
                label=f'{k+1}.{f}';fields[label]=True
                outputs.append(inputs|{label})
            return tuple(outputs)
        raise TypeError(ast.dump(n))
    for st in ast.parse(source).body[0].body:
        if isinstance(st,ast.Return):return calls,sorted(read(st.value)),sorted(fields)
        if not isinstance(st,ast.Assign):raise TypeError(type(st))
        t=st.targets[0];v=st.value
        if isinstance(v,ast.Call) and v.func.id=='LLMAgentBase':
            roles[t.id]=ast.literal_eval(v.args[0])
        r=read(v)
        if isinstance(t,ast.Name):env[t.id]=r
        else:
            assert len(t.elts)==len(r)
            for a,b in zip(t.elts,r):env[a.id]=b
def run(one,two):
    allrows,d1=load(one);transfer,d2=load(two)
    common=['test_fitness','test_fitness_gsm8k','test_fitness_SVAMP','test_fitness_Asdiv','test_fitness_GSMHARD']
    initial=[r for r in allrows if r['generation']=='initial']
    base=max(initial,key=lambda r:score(r,'fitness'))
    best=max(allrows,key=lambda r:score(r,'fitness'))
    assert best['name']=='Dynamic Role-Playing Architecture'
    tr={x['name']:x for x in transfer}
    assert tr[best['name']]['code']==best['code']
    differences=[];domains={}
    for key in common:
        p=score(tr[best['name']],key);q=max(score(tr[v['name']],key) for v in initial)
        # Sharp bounds on regressions and improvements consistent with the marginal rates.
        domains[key]=[str(p),str(q),str(p-q),str(max(0,q-p)),str(min(q,1-p))]
        differences.append(p-q)
    p=score(best,'test_fitness');q=score(base,'test_fitness')
    low=max(0,q-p);high=min(q,1-p)
    for lose in (low,high):
        gain=p-q+lose;unchanged=q-lose
        assert unchanged+gain==p and unchanged+lose==q and 1-unchanged-gain-lose>=0
    calls,dependencies,fields=inspect(best['code'])
    assert len(calls)==5 and '3.final_verdict' not in dependencies
    assert {'3.teacher_feedback','3.student_feedback','5.answer'}<=set(dependencies)
    return dict(hashes=[d1,d2],rows=len(allrows),initial=len(initial),transfer=len(transfer),
      missing_generations=sorted(set(range(1,31))-{int(v['generation']) for v in allrows if v['generation']!='initial'}),
      best=best['name'],baseline=base['name'],selection=[str(score(r,'fitness')) for r in (best,base)],
      test=[str(p),str(q)],regression_bounds=[str(low),str(high)],gain_bounds=[str(p-q+low),str(p-q+high)],
      equal_domain_gain=str(sum(differences)/len(differences)),domains=domains,calls=calls,ancestry=dependencies,
      unreferenced_outputs=sorted(set(fields)-set(dependencies)),
      schema=sorted(set().union(*(set(r) for r in allrows))))
if __name__=='__main__':print(json.dumps(run(*sys.argv[1:]),indent=2))
