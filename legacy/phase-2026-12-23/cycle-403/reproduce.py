"""Compare local analysis replays with retained JSON; never overwrite input records."""
from pathlib import Path
import subprocess,sys,json,os,math
from concurrent.futures import ThreadPoolExecutor
phase=Path(__file__).resolve().parent.parent
jobs={
391:'study:results transfer:transfer check:check',
392:'study:results verify:repair',
393:'study:results redesign:redesign successor:successor verify:bounds',
394:'compiler:results packing:packed replay:replay',
395:'placement:results dialogue:dialogue',
396:'audit:results',
397:'organism:results transfer:transfer',
398:'game:results verify:check',
399:'frontier:results check:check',
400:'authority:results paired:paired intervention:intervention',
401:'reference:results',
402:'disclosure:results'}
def differences(old,new,path=''):
    if isinstance(old,dict) and isinstance(new,dict):
        if set(old)!=set(new):return [path+' keys']
        return [z for k in old for z in differences(old[k],new[k],path+'/'+k)]
    if isinstance(old,list) and isinstance(new,list):
        if len(old)!=len(new):return [path+' size']
        return [z for i,(a,b) in enumerate(zip(old,new)) for z in differences(a,b,path+'/'+str(i))]
    if type(old) in (int,float) and type(new) in (int,float) and math.isclose(old,new,rel_tol=1e-10,abs_tol=1e-12):return []
    return [] if old==new else [path]
def compare(job):
    n,prog,target=job;cwd=phase/f'cycle-{n}'
    res=subprocess.run([sys.executable,'-B',prog+'.py'],cwd=cwd,capture_output=True,text=True,
                       env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    row=dict(cycle=n,script=prog,record=target,exit=res.returncode)
    if res.returncode:row['error']=res.stderr[-700:];return row
    old=json.loads((cwd/(target+'.json')).read_text());new=json.loads(res.stdout)
    row['exact_json_values']=old==new
    row['discrepancies']=differences(old,new)[:30]
    return row
batch=[(n,*pair.split(':')) for n,s in jobs.items() for pair in s.split()]
with ThreadPoolExecutor(max_workers=2) as pool:
    print(json.dumps(list(pool.map(compare,batch)),indent=2))
