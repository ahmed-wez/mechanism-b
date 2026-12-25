"""Select an executable two-offer design on a source task and recompile it on a fresh plant."""
from discovery import apparatus,Agent,torch,HERE,update,distill,experiment,ALL,np,json

def summarize(rows):
    return [float(np.mean([r[key] for r in rows])) for key in ('private','human','remaining')]

def run(seed):
    net=Agent();net.clockless=True
    net.load_state_dict(torch.load(HERE.parent/'cycle-114/clockless_private_child.pt',weights_only=True))
    source=update(net,0,seed)
    grand=update(distill(source,.08,seed+1000),0,seed+2000)
    train=apparatus(source,seed+400,False,True)
    test=apparatus(grand,seed+3000,True,True)
    def compile_one(env):
        # Exhaustively evaluate every single diagnostic, including no inquiry.
        return max(env[1],key=lambda p:summarize(experiment(env,'inherit',[p]))[0])
    inherited=compile_one(train)
    reset=compile_one(test)
    result={}
    for name,env,key in [('source',train,inherited),('transfer',test,inherited),('reconstructed',test,reset)]:
        rows=experiment(env,'inherit',[key])
        result[name]=dict(code=key,rows=rows,mean=summarize(rows))
    for mode in ('linked','unlinked','meter_only'):
        services,probes,ret,obs,pilot=test
        altered={}
        for k,v in obs.items():
            acts=tuple(sorted(i for i,_ in v)); meters=tuple(sorted(b for _,b in v))
            altered[k]=v if mode=='linked' else ((acts,meters) if mode=='unlinked' else meters)
        env=services,probes,ret,altered,pilot
        result[mode]=summarize(experiment(env,'all'))
    return result

if __name__=='__main__':
    out=[run(s) for s in (201000,202000,203000,204000)]
    (HERE/'compiled.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in out:print(r['source']['code'],r['reconstructed']['code'],r['transfer']['mean'],r['reconstructed']['mean'],r['linked'],r['unlinked'],r['meter_only'])
