"""Transport a calibrated stratum response across changed disclosure baselines."""
import json,random,statistics
from pathlib import Path

def released(prior,rates):
    return [prior*rates[0],(1-prior)*rates[1]]

def decision(p,m):
    return 0 if p-m[0]>=1-p-m[1] else 1

def accuracy(p,m,act):
    return sum(m)+(p,1-p)[act]-m[act]

def sample(rng,m,n):
    counts=[0,0]
    for _ in range(n):
        z=rng.random()
        if z<m[0]:
            counts[0]+=1
        elif z<sum(m):
            counts[1]+=1
    return [v/n for v in counts]

def infer(d,m):
    # Least squares for differences of observed category masses across arms.
    y=[m[1][i]-m[0][i] for i in range(2)]
    p=(d[0]*y[0]-d[1]*(y[1]-d[1]))/sum(x*x for x in d)
    return min(1,max(0,p))

def main():
    # Controlled synthetic reference censuses, 100 cases per type in each arm.
    base=(60,30)
    changed=(40,62)
    path=Path('inherited.json')
    path.write_text(json.dumps({'shift':[(b-a)/100 for a,b in zip(base,changed)]}))
    d=json.loads(path.read_text())['shift']
    out=[]
    for name,delta in [('transported',d),('reversed',[-v for v in d])]:
        for n in (32,256):
            values=[]
            for seed in range(600):
                rng=random.Random(seed)
                # Fresh target cohorts and disclosure baselines, wholly synthetic.
                p=rng.uniform(.15,.85)
                c=[rng.uniform(.24,.76),rng.uniform(.34,.66)]
                t=[a+b for a,b in zip(c,delta)]
                true=[released(p,r) for r in (c,t)]
                obs=[sample(rng,m,n) for m in true]
                est=infer(d,obs)
                if name=='transported':
                    assert abs(infer(d,true)-p)<1e-12
                scores=[]
                orientation=sum((obs[1][i]-obs[0][i])/d[i] for i in range(2))
                tested=d if orientation>=0 else [-v for v in d]
                repaired=infer(tested,obs)
                for guess in (est,.5,p,repaired):
                    # Equal authority to choose the arm and its silent action.
                    plans=[(accuracy(guess,m,decision(guess,m)),i,decision(guess,m)) for i,m in enumerate(obs)]
                    _,i,act=max(plans)
                    scores.append(accuracy(p,true[i],act))
                best=max(accuracy(p,m,decision(p,m)) for m in true)
                values.append([abs(est-p),*scores,best,float((orientation>=0)==(name=="transported"))])
            out.append(dict(law=name,reads_per_arm=n,seeds=len(values),
                            means=[round(statistics.mean(col),6) for col in zip(*values)]))
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    main()
