"""Check the source of conditional founder choice, perfect-success bound and shared first action."""
from pathlib import Path
from itertools import product
import json
from continuation import solve,replay

def main():
    cases=json.loads(Path('continuation.json').read_text())
    results={}
    for b in [2,3,4]:
        k=f'{b}-8-none'
        faithful=cases[k]['False']
        same=solve(8,2,b,8,'none',faithful['tree'][:2])
        summary={str(flag):val[0][0] for flag,val in same.items()}
        results[b]=summary
    # Directly replay serialized policies through fresh interpreters, in a second sample environment.
    rows=[]
    for owner,env in product(['protect','private'],['none','spare']):
        doc=cases['4-8-'+env]
        source=doc['False'] if owner=='protect' else max(doc.values(),key=lambda r:(r['joint_correct'],-r['work_paths']))
        def decode(tree):
            if tree[0]=='answer':return tree
            return (tree[0],tree[1],{int(k):decode(v) for k,v in tree[2].items()})
        performance=replay(decode(json.loads(json.dumps(source['tree']))),8,2,4,8,env)
        rows.append(dict(owner=owner,env=env,performance=performance))
    # Compare an unrestricted intermediate solver with the separately coded first-stage Bellman.
    early=json.loads(Path('results.json').read_text())['cases']
    for b in [2,3,4]:
        v=cases[f'{b}-1-none']
        assert v['False']['joint_correct']==early[f'1-protect-{b}']['stats'][0]
        assert max(r['joint_correct'] for r in v.values())==early[f'1-private-{b}']['stats'][0]
    print(results,rows)
    Path('checks.json').write_text(json.dumps(dict(fixed_first=results,context_replay=rows),indent=2)+'\n')
if __name__=='__main__':main()
