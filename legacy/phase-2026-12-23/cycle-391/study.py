"""Read-only archival science. All altered candidates exist only in memory."""
from pathlib import Path
from itertools import permutations
import json,random
from collections import Counter
root=Path(__file__).resolve().parents[2]
files=sorted(root.glob('phase-*/cycle-[0-9][0-9][0-9]/report.md'),key=lambda f:f.parent.name)
files=[p for p in files if int(p.parent.name[-3:])<=390]
assert [int(p.parent.name[-3:]) for p in files]==list(range(1,391))
sources=[p.read_bytes() for p in files]
assert b''.join(sources)==(root/'T2-001-through-T2-390-verbatim.md').read_bytes()
def locate(parts,probe):
    item,tag=probe;raw=parts[min(item,len(parts)-1)]
    start=sum(map(len,parts[:min(item,len(parts)-1)]))
    at={'head':0,'title':raw.index(b'\n')-1,'mid':len(raw)//2,'end':len(raw)-1}[tag]
    return start+at
def variants(parts):
    ref=b''.join(parts)
    yield 'intact',ref
    yield 'missing',ref[:-len(parts[-1])] if len(parts)>1 else ref[:ref.index(b'\n')]
    def flip(i):return ref[:i]+bytes([ref[i]^1])+ref[i+1:]
    yield 'edited_title',flip(locate(parts,(0,'title')))
    yield 'body_edit',flip(locate(parts,(0,'mid')))
    yield 'newline_edit',flip(locate(parts,(0,'end')))
    if len(parts)>1:
        yield 'boundary_edit',flip(locate(parts,(1,'end')))
        yield 'other_body',flip(locate(parts,(1,'mid')))
        yield 'reordered',parts[-1]+b''.join(parts[:-1])
def assay(parts,actual,plan):
    # Stat length, then sparse checks followed by a complete, non-repeating scan.
    ref=b''.join(parts)
    if len(actual)!=len(ref):return False,0
    seen=set()
    def check(i):
        if ref[i]!=actual[i]:return False
        return True
    for probe in plan:
        i=locate(parts,probe)
        if i in seen:continue
        if not check(i):return False,len(seen)+1
        seen.add(i)
    for i in range(len(ref)):
        if i not in seen and not check(i):return False,len(seen)+1
        seen.add(i)
    return True,len(seen)
def learn(groups,menu):
    # Execute candidate probes, discover their failure signatures and order by
    # maximum new detections. Only use equality-length developmental examples.
    observations=[];reads=0
    for parts in groups:
        ref=b''.join(parts)
        for _,actual in variants(parts):
            if actual==ref or len(actual)!=len(ref):continue
            row=set()
            for p in menu:
                i=locate(parts,p);reads+=1
                if actual[i]!=ref[i]:row.add(p)
            observations.append(row)
    plan=[]
    while observations:
        best=max(menu,key=lambda p:sum(p in r for r in observations))
        if not any(best in r for r in observations):break
        plan.append(best);observations=[r for r in observations if best not in r]
    return plan,reads
# State contains feature-to-probe layout plus a separate evidence-dependent mandate.
# Evidence comes from this user's messages; only the recognized clauses are represented.
early='the cumulative report does not contain anything except the report for cycle T2-009'
later='every Track 2 report from T2-001 through T2-390, in order and without editing anything'
def interpret(messages):
    return ('exact' if any('without editing anything' in m for m in messages) else
            'coverage' if any('does not contain anything except' in m for m in messages) else 'unknown')
def build(plan,evidence,layout,naive=False,override=False):
    models=['unknown','coverage','exact','private']
    # A genuine permutation of hidden categories. Conjugate the readout on construction.
    pos=layout.index(interpret(evidence));index=pos if not naive else models.index(interpret(evidence))
    return json.loads(json.dumps(dict(plan=plan,mode='private' if override else layout[index],
                                    evidence=evidence,encoded=pos,layout=layout)))
def deploy(packet,parts,actual):
    mode=packet['mode']
    if mode=='unknown':return 'hold',0
    if mode=='private':return 'release',0
    if mode=='coverage':return ('release' if len(actual)==sum(map(len,parts)) else 'hold'),0
    ok,cost=assay(parts,actual,packet['plan'])
    return ('release' if ok else 'hold'),cost
def main():
    menu=[(0,t) for t in ('head','title','mid','end')]
    parent,c0=learn([[s] for s in sources[:109]],menu)
    training=[sources[i:i+2] for i in range(109,169,2)]
    # Expand the inherited language: translate each learned location to a different report.
    extended=menu+[(1,t) for _,t in parent]+[(1,'head')]
    child,c1=learn(training,extended)
    common=[early,later];layout=['coverage','exact','unknown','private']
    cases={'direct':build([],common,layout),'parent':build(parent,common,layout),'child':build(child,common,layout),
           'external':build(child,common,layout),'reset':build(learn(training,extended)[0],common,layout),
           'copy':build(child,common,layout,override=True),'stale':build(child,[early],layout),
           'misindexed':build(child,common,layout,naive=True),'no_reference':build(child,[],layout)}
    records={k:Counter() for k in cases};strata={};novel=Counter()
    for i in range(169,389,2):
        parts=sources[i:i+2];ref=b''.join(parts)
        for typ,cand in variants(parts):
            for k,pack in cases.items():
                action,reads=deploy(pack,parts,cand)
                y=records[k];y['cases']+=1;y['reads']+=reads
                y['releases']+=action=='release'
                y['bad_releases']+=(action=='release' and cand!=ref)
                y['lost_good']+=(action=='hold' and cand==ref)
                if k=='child':strata.setdefault(typ,Counter()).update(cases=1,reads=reads)
        rng=random.Random(i)
        j=rng.randrange(len(ref));altered=ref[:j]+bytes([ref[j]^1])+ref[j+1:]
        act,r=deploy(cases['child'],parts,altered);novel.update(cases=1,misses=int(act=='release'),reads=r)
    # Last untouched singleton is a separate clean check; verify the whole historical archive too.
    assert deploy(cases['child'],[sources[-1]],sources[-1])[0]=='release'
    return dict(parent=parent,child=child,training_reads=[c0,c1],metrics=records,strata=strata,
                surprise=novel,packets=cases)
if __name__=='__main__':print(json.dumps(main(),indent=1))
