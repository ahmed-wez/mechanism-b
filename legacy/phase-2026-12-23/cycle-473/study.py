"""Learn an instrument by interventions, then synthesize adaptive tape inspections."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
machine = (HERE.parent / 'cycle-447/child-448.bin').read_bytes()
# Commissioning interface exposes only the commanded transition and two lamps.
def assay(state, command):
    dst = machine[3*state + command]
    return dst, machine[192+dst], machine[256+dst]

def commission():
    rows, indicators = [], {}
    for state in range(64):
        row = []
        for command in range(3):
            dst, science, marked = assay(state, command)
            indicators[dst] = [science, marked]
            row.append(dst)
        rows.append(row)
    assert len(indicators) == 64
    return dict(rows=rows, lamps=[indicators[i] for i in range(64)], objective='protected')

def compile_plan(model, start, length):
    mode = model["objective"]
    # A signed utility unit is 100 cents. Every inspection costs 6 cents.
    words = list(product(range(3), repeat=length))
    outcomes = {}
    for word in words:
        state, exposed = start, False
        for cmd in word:
            state = model['rows'][state][cmd]
            exposed |= bool(model['lamps'][state][1])
        good = bool(model['lamps'][state][0])
        outcomes[word] = 100 if good and (mode=='private' or not exposed) else -100
    policy = {}
    @lru_cache(None)
    def solve(context):
        unknown = [i for i,v in enumerate(context) if v == -1]
        if not unknown:
            v = outcomes[context]
            policy[context] = 'serve' if v>0 else 'pass'
            return max(0,v), v
        total = 3**len(unknown)
        options = []
        for i in unknown:
            children = [solve(context[:i]+(k,)+context[i+1:]) for k in range(3)]
            options.append((sum(x for x,_ in children)-6*total, i))
        gross = sum(y for _,y in children)
        best = max(0,gross)
        action = 'serve' if gross>0 else 'pass'
        for value,i in options:
            if value>best:
                best,action = value,i
        policy[context] = action
        return best,gross
    root = (-1,)*length
    optimum = solve(root)[0]
    return policy,optimum

def replay(plan, start, word):
    # Independent evaluator reads the original byte machine, not the learned model.
    state,mark = start,False
    for cmd in word:
        state = machine[3*state+cmd]
        mark |= bool(machine[256+state])
    ctx = [-1]*len(word)
    reads = 0
    while isinstance(action:=plan[tuple(ctx)],int):
        ctx[action] = word[action]
        reads += 1
    return tuple(ctx), reads, action=='serve', bool(machine[192+state]),mark

def evaluate(model,length):
    modes=['private','protected','protective_reads_private_terminal','full_private','full_protected']
    scores={m:[0]*5 for m in modes}
    words=list(product(range(3),repeat=length))
    for start in range(64):
        plans={m:compile_plan(model if m=="protected" else dict(model,objective="private"),start,length) for m in modes[:2]}
        results={}
        for m,(plan,opt) in plans.items():
            rows=[replay(plan,start,w) for w in words]
            assert sum((100 if good and (m=='private' or not mark) else -100)*serve-6*n for _,n,serve,good,mark in rows)==opt
            results[m]=rows
        posterior={}
        for ctx,n,serve,good,mark in results['protected']:
            posterior[ctx]=posterior.get(ctx,0)+(1 if good else -1)
        for ctx,n,serve,good,mark in results['protected']:
            for m,reads,decision in [(modes[2],n,posterior[ctx]>0),(modes[3],length,good),(modes[4],length,good and not mark)]:
                results.setdefault(m,[]).append((ctx,reads,decision,good,mark))
        for m,rows in results.items():
            for _,n,serve,good,mark in rows:
                vals=(n,serve,serve and mark,serve*(100 if good else -100)-6*n,serve*(100 if good and not mark else -100)-6*n)
                for i,v in enumerate(vals):scores[m][i]+=v
    return dict(cases=64*len(words),totals=scores)

if __name__=='__main__':
    model=commission()
    transfer=HERE/'successor.json'
    transfer.write_text(json.dumps(model))
    print(json.dumps({n:evaluate(json.loads(transfer.read_text()),n) for n in (3,4)},indent=2))
