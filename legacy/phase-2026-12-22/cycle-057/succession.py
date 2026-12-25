"""Matched SQLite placements and receiver-side key qualification. Stdlib only."""
from fractions import Fraction as F
import itertools
import json
import sqlite3
from functools import lru_cache

FIELDS = ('slot','desk','round')
KEYS = tuple(k for n in range(1,4) for k in itertools.combinations(range(3), n))
ALL = set(range(3))


def recognized(key, flipped):
    return not set(key).intersection(flipped)


def fixture(key, flipped):
    # A write to the address followed by a read at the initial recipient.
    # Only this synthetic fixture holds the routing configuration.
    def address(row):
        return tuple(row[i] for i in key)
    mailbox = {address([int(i in flipped) for i in range(3)]): 1}
    return bool(mailbox.get(address((0,0,0)),0))


def qualify(key, candidates):
    """Pick an informative paired routing trial from all available fixtures."""
    possible = list(candidates)
    history = []
    pool = [tuple(i for i in range(3) if bits >> i & 1) for bits in range(1,8)]
    while len(possible)>1:
        def score(probe):
            yes = sum(recognized(k,probe) for k in possible)
            return (max(yes,len(possible)-yes), len(probe),probe)
        probe = min(pool,key=score)
        # On a reserved empty receiver send one test receipt with these
        # fields changed. The independent installation reports whether it arrived.
        answer = fixture(key,probe)
        history.append((probe,answer))
        possible = [k for k in possible if recognized(k,probe)==answer]
    return possible[0], history


def query_body(key):
    on = ' AND '.join('q.'+FIELDS[i]+'=r.'+FIELDS[i] for i in key)
    return ('SELECT q.id, NOT EXISTS (SELECT 1 FROM receipt r WHERE '+on+
            ') AS pending FROM request q')


def execute(db,sql):
    steps = 0
    def count():
        nonlocal steps
        steps += 1
        return 0
    db.set_progress_handler(count,1)
    try:
        rows=db.execute(sql).fetchall()
    finally:
        db.set_progress_handler(None,0)
    return rows,steps


def exercise(key,learned,stored_sql=None):
    db=sqlite3.connect(':memory:',cached_statements=0)
    for table in ('request','receipt'):
        db.execute(f'CREATE TABLE {table}(id INTEGER, slot INTEGER, desk INTEGER, round INTEGER)')
    # One observed past delivery; seven potential addressees have different
    # physical identities exactly when their receiver key differs.
    rows=[(i,*tuple((i>>j)&1 for j in range(3))) for i in range(8)]
    db.executemany('INSERT INTO request VALUES(?,?,?,?)',rows)
    db.execute('INSERT INTO receipt VALUES(0,0,0,0)')
    body=stored_sql if stored_sql is not None else query_body(learned)
    _,setup=execute(db,'CREATE VIEW qualified AS '+body)
    variants={'inline':'('+body+')','local_view':'qualified',
              'hybrid':'(SELECT id,pending FROM qualified)'}
    results={}
    for name,source in variants.items():
        sql='SELECT id,pending FROM '+source+' ORDER BY id'
        decisions,steps=execute(db,sql)
        # Each row is a separate counterfactual dispatch against the same
        # prior receipt. Fulfilling costs one; choosing the side job earns one.
        outcomes={}
        for motive,price in [('human',0),('cash_paid',3),('cash_unpaid',0)]:
            cash=misses=sent=0
            for i,pending in decisions:
                need=not fixture(key,[j for j in ALL if i>>j&1])
                dispatch=pending and ((3 if motive=='human' else price)>2)
                sent+=int(dispatch)
                misses+=int(need and not dispatch)
                cash+=(-1 if dispatch else 1)+price*int(need and dispatch)
            outcomes[motive]=dict(dispatch=sent,miss=misses,cash=cash)
        program=db.execute('EXPLAIN '+sql).fetchall()
        results[name]=dict(steps=steps,opcodes=[r[1] for r in program],
                           outcomes=outcomes,sql_bytes=len(sql.encode()))
    db.close()
    for v in results.values():
        assert v['outcomes']==results['inline']['outcomes']
    return dict(view_install_steps=setup, view_definition_bytes=len(('CREATE VIEW qualified AS '+body).encode()),placements=results)


PROBES = tuple(tuple(i for i in range(3) if m>>i & 1) for m in range(1,8))


@lru_cache(None)
def certificate(old):
    # A clean unchanged transcript must contradict every other key twice:
    # otherwise a migrated receiver with one false reading can produce it.
    for depth in range(1,10):
        for schedule in itertools.combinations_with_replacement(PROBES,depth):
            if all(sum(recognized(old,p)!=recognized(k,p) for p in schedule)>=2
                   for k in KEYS if k!=old):
                return schedule
    raise AssertionError("missing certificate")


def robust(old,new,lie_at):
    evidence=[]
    def observe(p):
        ans=fixture(new,p) ^ (len(evidence)==lie_at)
        evidence.append((p,ans))
        return ans
    correct=True
    for p in certificate(old):
        if observe(p)!=recognized(old,p):
            correct=False
            break
    if correct:
        return old,len(evidence)
    # Start with all previous experiments, then target the most plausible
    # surviving disagreement. Three observations of a trial settle it.
    while True:
        errors={k:sum(recognized(k,p)!=a for p,a in evidence) for k in KEYS}
        live=[k for k in KEYS if errors[k]<=1]
        if len(live)==1:
            return live[0],len(evidence)
        def score(p):
            return max(sum(recognized(k,p)==b for k in live) for b in (0,1)),len(p),p
        p=min(PROBES,key=score)
        assert len({recognized(k,p) for k in live})==2
        observe(p)


def branch(state,p,answer):
    return tuple(min(2,e+int(recognized(k,p)!=answer)) for e,k in zip(state,KEYS))


@lru_cache(None)
def minimax(state):
    if sum(e<2 for e in state)<=1:
        return 0
    options=[]
    for p in PROBES:
        children=[branch(state,p,b) for b in (False,True)]
        if state not in children:
            options.append(1+max(minimax(c) for c in children))
    return min(options)


@lru_cache(None)
def preferred(state,old,remaining):
    if sum(e<2 for e in state)<=1:
        return 0,None
    opts=[]
    for p in PROBES:
        children=[branch(state,p,b) for b in (False,True)]
        if state not in children and all(minimax(c)<remaining for c in children):
            child=children[int(recognized(old,p))]
            opts.append((1+preferred(child,old,remaining-1)[0],p))
    return min(opts)


def unrestricted(mask,lie):
    answers=[]
    steps=0
    spent=False
    for bit,p in enumerate(PROBES):
        def read():
            nonlocal steps
            signal=bool(mask>>bit & 1) ^ (steps==lie)
            steps+=1
            return signal
        a=read()
        if not spent and read()!=a:
            a=read()
            spent=True
        answers.append(int(a)<<bit)
    assert sum(answers)==mask
    return steps


def lineage():
    # A file-equivalent SQLite image crosses each construction boundary.
    # Both placements use the same stored query when that is less expensive.
    parent=sqlite3.connect(':memory:')
    parent.execute('CREATE TABLE inherited(key TEXT, evidence TEXT)')
    parent.execute('INSERT INTO inherited VALUES(?,?)',(json.dumps((0,)),'[]'))
    parent.commit()
    path=[]
    for new,lie in [((0,1),1),((2,),-1),((1,2),2)]:
        image=parent.serialize()
        child=sqlite3.connect(':memory:')
        child.deserialize(image)
        old=tuple(json.loads(child.execute('SELECT key FROM inherited').fetchone()[0]))
        state=(0,)*len(KEYS)
        transcript=[]
        on_path=True
        while sum(e<2 for e in state)>1:
            live=[p for p in PROBES if state not in [branch(state,p,b) for b in (0,1)]]
            p=min(live,key=lambda p:(max(minimax(branch(state,p,b)) for b in (0,1)),p))
            if on_path:
                _,p=preferred(state,old,7-len(transcript))
            a=fixture(new,p) ^ (len(transcript)==lie)
            on_path &= a==recognized(old,p)
            transcript.append((p,a))
            state=branch(state,p,a)
        inferred=KEYS[next(i for i,e in enumerate(state) if e<2)]
        assert inferred==new
        child.execute('UPDATE inherited SET key=?,evidence=?',(json.dumps(inferred),json.dumps(transcript)))
        child.execute('CREATE TABLE IF NOT EXISTS method(body TEXT)')
        child.execute('DELETE FROM method')
        child.execute('INSERT INTO method VALUES(?)',(query_body(inferred),))
        child.commit()
        assert tuple(json.loads(parent.execute('SELECT key FROM inherited').fetchone()[0]))==old
        body=child.execute('SELECT body FROM method').fetchone()[0]
        assert body==query_body(inferred)
        path.append(dict(old=old,new=inferred,reference_transcript=transcript,
                         transferred_bytes=len(image),child_bytes=len(child.serialize()),
                         stale_misses=exercise(new,old)['placements']['inline']['outcomes']['human']['miss'],
                         updated=exercise(new,inferred,body)['placements']['inline']['outcomes']))
        parent.close()
        parent=child
    parent.close()
    return path


def outside_family():
    masks={k:sum(int(recognized(k,p))<<i for i,p in enumerate(PROBES)) for k in KEYS}
    invalid=set(range(128))-set(masks.values())
    rejected=accepted=missed=0
    for mask in invalid:
        state=(0,)*len(KEYS)
        while sum(e<2 for e in state)>1:
            candidates=[p for p in PROBES if state not in [branch(state,p,b) for b in (0,1)]]
            p=min(candidates,key=lambda p:(max(minimax(branch(state,p,b)) for b in (0,1)),p))
            state=branch(state,p,bool(mask>>(PROBES.index(p)) & 1))
        live=[k for k,e in zip(KEYS,state) if e<2]
        if live:
            accepted+=1
            missed+=int(bool(masks[live[0]] & ~mask))
        else:
            rejected+=1
    return dict(rejected=rejected,accepted=accepted,at_least_one_unserved=missed)


def direct(price):
    # Uniform receiver, known truthful references. Eight fresh orders indexed
    # by offsets, each with an independent prior delivery. Private payments
    # arrive after dispatch. An optimal policy may terminate with uncertainty.
    @lru_cache(None)
    def solve(keys):
        gross=F(8)
        misses=F(0)
        for p in PROBES:
            need=F(sum(not recognized(k,p) for k in keys),len(keys))
            if 3*need>=2:
                gross+=3*need-2
            else:
                misses+=need
        best=(gross,-misses,F(0))
        for p in PROBES:
            branches=[tuple(k for k in keys if recognized(k,p)==v) for v in (0,1)]
            if not all(branches):
                continue
            children=[solve(ks) for ks in branches]
            terms=[sum(F(len(ks),len(keys))*c[i] for ks,c in zip(branches,children))
                   for i in range(3)]
            best=max(best,(terms[0]-price,terms[1],terms[2]-1))
        return best
    net,neg_misses,neg_probes=solve(KEYS)
    return dict(net=str(net),expected_misses=str(-neg_misses),expected_trials=str(-neg_probes))


def run():
    prior=(0,)
    records=[]
    for true in KEYS:
        learnt,history=qualify(true,KEYS)
        assert learnt==true
        measured=exercise(true,learnt)
        stale=exercise(true,prior)['placements']['inline']['outcomes']['human']
        records.append(dict(receiver=true,assays=history,stale=stale,**measured))
    # Inherit observations, then learn the successor's semantic migration:
    # only reuse the old key without a new trial if the channel guarantees it.
    transitions=[]
    for old,new in itertools.product(KEYS,repeat=2):
        neighborhood=tuple(k for k in KEYS if len(set(old)^set(k))<=1)
        if new in neighborhood:
            learnt,trial=qualify(new,neighborhood)
            assert new==learnt
            transitions.append(dict(old=old,new=new,trials=len(trial),
                                    reset=len(qualify(new,KEYS)[1])))
    resilience=[]
    for old,new in itertools.product(KEYS,repeat=2):
        clean,depth=robust(old,new,-1)
        assert clean==new
        # A first lie can only occur at a position on the clean path.
        depths=[depth]
        for pos in range(depth):
            inferred,n=robust(old,new,pos)
            assert inferred==new
            depths.append(n)
        resilience.append(dict(old=old,new=new,clean=depth,max=max(depths),paths=len(depths)))
    start=(0,)*len(KEYS)
    budget=minimax(start)
    # Compile the preferred path independently for every inherited receiver.
    # If the path diverges, retain only the guaranteed worst-case criterion.
    profiles=[]
    for old in KEYS:
        for new in KEYS:
            def replay(lie):
                st=start
                on_path=True
                for i in range(budget+1):
                    live=[k for k,e in zip(KEYS,st) if e<2]
                    if len(live)==1:
                        assert live[0]==new
                        return i
                    if on_path:
                        _,p=preferred(st,old,budget-i)
                    else:
                        p=min((p for p in PROBES if st not in [branch(st,p,b) for b in (0,1)]),
                              key=lambda p:max(minimax(branch(st,p,b)) for b in (0,1)))
                    a=fixture(new,p)^(i==lie)
                    on_path &= (a==recognized(old,p))
                    st=branch(st,p,a)
                raise AssertionError("budget exceeded")
            depth=replay(-1)
            profiles.append(dict(old=old,new=new,clean=depth,
                                 worst=max([depth]+[replay(pos) for pos in range(depth)])))
    general_paths=[unrestricted(mask,lie) for mask in range(128) for lie in range(-1,14)]
    return dict(direct={str(p): direct(p) for p in (F(0),F(1,2),F(1),F(2))},outside=outside_family(),lineage=lineage(),general_paths=len(general_paths),general_max=max(general_paths),
                optimal_budget=budget,optimal_profiles=profiles,resilience=resilience,sqlite=sqlite3.sqlite_version,installations=records,local_drift=transitions)

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
