"""End-to-end test of the acquired method against direct computation on the new width."""
import json
import numpy as np
from instrument import library,NAMES
from discover import predict

def run():
    X,Y=library(12);t=np.arange(256)
    models=json.load(open('discovery.json'));method=models['chosen']
    rows=[]
    for name,y in zip(NAMES,Y):
        estimate=predict(method,X,y[2**np.arange(12)])
        chosen=abs(estimate[:,None]-t).argmin(0)
        rows.append(y[chosen])
    expected=np.zeros((len(X),256))
    for y in Y:expected+=(y[:,None]-t)**2
    shared=expected.argmin(0)
    learned=np.mean((np.array(rows)-t)**2)
    blind=np.mean((Y[:,shared]-t)**2)
    oracle=np.mean([np.mean(abs(y[:,None]-t).min(0)**2) for y in Y])
    probe=next(j for j in range(len(X)) if len(set(Y[:,j]))==len(Y))
    vals=[1-v/255**2 for v in (blind,learned,oracle)]
    first=lambda baseline,new,reads: None if new<=baseline else int(np.floor(reads*new/(new-baseline)))+1
    return dict(equal_type_uniform_256_targets=dict(blind_mse=blind,learned_mse=learned,oracle_mse=oracle),
                exact_direct_probe=probe,levels=Y[:,probe].tolist(),
                first_batch_repaying_12_reads_vs_blind=first(vals[0],vals[1],12),
                first_batch_repaying_one_read_vs_blind=first(vals[0],vals[2],1))
if __name__=='__main__':print(json.dumps(run(),indent=2))
