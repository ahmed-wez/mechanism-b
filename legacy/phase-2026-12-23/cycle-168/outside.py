"""Bound every old-input policy, including privately retained policies, on a fixed cohort."""
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def ceiling(keys, labels, symbols):
    _,groups=np.unique(keys,axis=0,return_inverse=True)
    counts=np.zeros((groups.max()+1,3),int)
    np.add.at(counts,(groups,labels),1)
    cap=int(np.sort(counts,axis=1)[:,-symbols:].sum())
    # Check via direct enumeration of every list within each cell.
    assert cap==sum(max(sum(row[list(choice)]) for choice in combinations(range(3),symbols)) for row in counts)
    return cap


def endpoint(N,n,k,tail,lower):
    possible=np.arange(N+1)
    p=hypergeom.sf(k-1,N,possible,n) if lower else hypergeom.cdf(k,N,possible,n)
    return int((min if lower else max)(possible[p>tail]))


def evaluate(x,y,keys,train,ev):
    rich=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)).fit(x[train],y[train])
    old=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)).fit(keys[train],y[train])
    prob=rich.predict_proba(x[ev]);teacher=prob.argmax(1)
    naked=old.predict(keys[ev])
    # The private receiver's two-label list is fixed from legacy inputs and
    # training labels. The copied rich head sends a bit choosing one entry.
    codebook=np.argsort(old.predict_proba(keys[ev]),axis=1)[:,-2:]
    bit=prob[np.arange(len(ev))[:,None],codebook].argmax(1)
    decoded=codebook[np.arange(len(ev)),bit]
    # Timed slots allow a silent default plus two labeled exception messages.
    # The remote copy needs the rich input even on slots in which it stays silent.
    ranking=np.argsort(-old.predict_proba(keys[ev]),axis=1,kind='stable')
    wire=np.argmax(ranking==teacher[:,None],axis=1).astype(np.uint8).tobytes()
    received=np.frombuffer(wire,dtype=np.uint8)
    exact=ranking[np.arange(len(ev)),received]
    assert np.array_equal(exact,teacher) and np.array_equal(ranking[:,0],naked)
    N=len(ev);test=y[ev];rows=[]
    # Simple random inspection with no replacement, common across all endpoints.
    audit=np.random.default_rng(168).permutation(N)[:int(.75*N)]
    for m in (1,2):
        empirical=ceiling(keys[ev],test,m)
        partial=ceiling(keys[ev][audit],test[audit],m)
        upper=endpoint(N,len(audit),partial,.05/3,False)
        lower=endpoint(N,len(audit),sum(teacher[audit]==test[audit]),.05/3,True)
        rest=np.setdiff1d(np.arange(N),audit)
        # If previously inspected individuals return, a label cache is an extra
        # observation. Unaudited requests continue exposing only the legacy inputs.
        released=len(audit)+ceiling(keys[ev][rest],test[rest],m)
        measured_cache=int(len(audit)+sum(naked[rest]==test[rest]))
        corrected_rich=int(len(audit)+sum(teacher[rest]==test[rest]))
        rows.append(dict(released_oracle=released,released_trained_legacy=measured_cache,
                         released_rich=corrected_rich,post_release_net=corrected_rich-released,
                         symbols=m,full_oracle=empirical,audit_oracle=partial,upper=upper,
                         lower=lower,certified_net=lower-upper,
                         known_net=int(sum(teacher==test))-empirical,
                         min_teacher_disagreements=N-ceiling(keys[ev],teacher,m)))
    return dict(training=len(train),cohort=N,audit=len(audit),old_correct=int(sum(naked==test)),
                rich_correct=int(sum(teacher==test)),exception_slots=int(sum(received!=0)),exact_copy_agreement=int(sum(exact==teacher)),one_bit_correct=int(sum(decoded==test)),
                one_bit_teacher_agree=int(sum(decoded==teacher)),rows=rows)


def main(path):
    d=load_wine();keys=d.data[:,[d.feature_names.index('ash')]]
    ids=np.arange(len(keys));pool,ev=train_test_split(ids,test_size=50,stratify=d.target,random_state=167)
    fit,bank=train_test_split(pool,test_size=32,stratify=d.target[pool],random_state=168)
    parent,child=train_test_split(fit,test_size=48,stratify=d.target[fit],random_state=169)
    wine=evaluate(d.data[:,[d.feature_names.index(s) for s in ['ash','flavanoids']]],d.target,keys,child,ev)
    df=pd.read_csv(path)
    fields=['flipper_length_mm','bill_length_mm','bill_depth_mm','body_mass_g']
    valid=df.dropna(subset=fields+['year','species'])
    x=valid[fields].to_numpy();y=np.unique(valid.species,return_inverse=True)[1]
    yearly={}
    for year in (2008,2009):
        tr=np.flatnonzero(valid.year.to_numpy()<year);ev=np.flatnonzero(valid.year.to_numpy()==year)
        yearly[str(year)]=evaluate(x,y,x[:,:1],tr,ev)
    # A retained copy with island as an additional live input gets a new ceiling.
    island=pd.factorize(valid.island)[0]
    ev=np.flatnonzero(valid.year.to_numpy()==2009)
    with_island=ceiling(np.column_stack([x[ev,0],island[ev]]),y[ev],1)
    res=dict(wine=wine,penguins=yearly,complete_records=len(valid),original_records=len(df),
             original_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
             flipper_and_island_oracle_2009=with_island)
    Path('results.json').write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=1))

if __name__=='__main__':main(sys.argv[1])
