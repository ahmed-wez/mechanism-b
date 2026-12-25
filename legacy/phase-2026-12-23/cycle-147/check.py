"""Draw physical outcomes in individual families, independent of the probability table evaluator."""
from discover import np,json,HERE,PRIORS
def main():
    rng=np.random.default_rng(147);n=200000;ids=np.arange(n);wrong=0
    for _ in range(8):
        p=rng.choice(PRIORS,len(ids));theta=rng.random(len(ids))<p
        correct=rng.random(len(ids))<.8
        load=rng.random(len(ids))<np.where(theta,.95,.2)
        obs=load^(rng.random(len(ids))<.025)
        a=.95*.975+.05*.025;b=.2*.975+.8*.025
        action=p*np.where(obs,a,1-a)>(1-p)*np.where(obs,b,1-b)
        right=action==theta
        wrong+=np.count_nonzero(~correct)+np.count_nonzero(~right)
        ids=np.concatenate((ids[correct&load],ids[right&(rng.random(len(ids))<.8)]))
    out=dict(founders=n,survival=len(np.unique(ids))/n,wrong=wrong/n,final=len(ids)/n)
    (HERE/'check.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
