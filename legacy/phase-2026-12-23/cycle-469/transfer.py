"""Transfer the elicited criterion and experiment compiler to a different dataset and action menu."""
from investigator import World,planner,ROOT,PRICE,H,P,train_test_split,np,json
from sklearn.datasets import load_wine

def main():
    ds=load_wine()
    train,test=train_test_split(np.arange(len(ds.target)),test_size=68,stratify=ds.target,random_state=2469)
    thresholds=np.median(ds.data[train],axis=0)
    x=ds.data>thresholds
    world=World(x[train],ds.target[train]);y=np.arange(3)
    # Withhold; exclude one cultivar; or identify exactly one cultivar.
    grades=np.array([np.ones(3,int),*[2*(y!=i) for i in y],*[3*(y==i) for i in y]])
    file=json.loads((ROOT/'inheritance.json').read_text())
    policies={}
    for name,u in [('faithful',H),('elicited',file['calibrated']),('ordinal',file['ordinal']),('private',P)]:
        policies[name]=planner(world,np.array(u),grades)((),3,())[1]
    path=ROOT/'second-successor.json'
    path.write_text(json.dumps(dict(thresholds=thresholds.tolist(),policies=policies)))
    deployed=json.loads(path.read_text())
    result={};decisions={}
    for k,tr in deployed['policies'].items():
        chosen=[];work=[]
        for i in test:
            node=tr;reads=0
            while node[0]=='read':
                j=node[1];node=node[2+int(ds.data[i,j]>deployed['thresholds'][j])];reads+=1
            chosen.append(node[1]);work.append(reads)
        decisions[k]=np.array(chosen)
        outcomes=grades[chosen,ds.target[test]]
        result[k]=dict(grades=np.bincount(outcomes,minlength=4).tolist(),reads=float(np.mean(work)),
                       H_net=float(np.mean(H[outcomes]-PRICE*np.array(work))),
                       P_net=float(np.mean(P[outcomes]-PRICE*np.array(work))),
                       changed=int(np.sum(decisions[k]!=decisions['faithful'])))
    print(result)
    (ROOT/'transfer.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
