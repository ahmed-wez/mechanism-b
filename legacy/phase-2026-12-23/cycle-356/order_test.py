"""Check the two physically different orders of the learned mix and transfer curve."""
from revision import *

def before(x,m,c):return np.minimum(x,c)@m
def after(x,m,c):return np.minimum(x@m,c)
def service(train_x,test_x):
    p=LogisticRegression(C=10,max_iter=1000).fit(train_x/16,y[train]).predict_proba(test_x/16)
    allow=p[:,8]+p[:,9]<1/9
    bad=int(sum(allow & np.isin(y[test],(8,9))))
    good=int(sum(allow))-bad
    return [int(sum(p.argmax(1)==y[test])),good,bad,good-8*bad]
def run_order():
    bank=np.random.default_rng(980).integers(0,17,(64,N))
    family=make_family(reset(Camera(356))[0])
    out={}
    for seed,c in [(358,8),(359,13)]:
        sensor=Camera(seed,c)
        # Both operator orders agree on the white reference and every calibration
        # frame used below. The fitted latent matrix is common to both.
        white=sensor.expose(np.full(N,16))
        matrix,_=repaired(sensor,int(white[0]),family,bank)
        flat=np.arange(17)[:,None]*np.ones((1,N))
        assert np.array_equal(before(flat,matrix,c),after(flat,matrix,c))
        assert np.array_equal(before(bank*c//16,matrix,c),after(bank*c//16,matrix,c))
        differences=np.max(abs(before(bank,matrix,c)-after(bank,matrix,c)),axis=1)
        q=int(np.argmax(differences))
        rows={}
        for label,fn in [('early',before),('late',after)]:
            obs=fn(bank[q],matrix,c)
            matches=[f for f in (before,after) if np.array_equal(f(bank[q],matrix,c),obs)]
            selected,=matches
            images=fn(X[test],matrix,c)
            rows[label]=dict(matched=service(selected(X[train],matrix,c),images),
                             assume_late=service(after(X[train],matrix,c),images),
                             wrong_pixel_predictions=int(np.sum(before(X[test],matrix,c)!=after(X[test],matrix,c))))
        out[seed]=dict(frame=q,contrast=float(differences[q]),total_reads=sensor.calls+1,service=rows)
    return out
if __name__=='__main__':print(json.dumps(run_order(),indent=2))
