"""One exact stopped-evidence/reuse fixture. Not a simulation or H constructor."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import json, hashlib, time

P=Path(__file__).resolve().parent
assert not (P/'result.json').exists()
assert not (P/'run-manifest.json').exists()
started=time.perf_counter()
CAP=128; THRESHOLD=100; INITIAL=134; SCHEDULE=(4,32,32)

def declaration(n,ones):
    plus=3**ones>=THRESHOLD*2**n
    minus=3**(n-ones)>=THRESHOLD*2**n
    assert not (plus and minus)
    return 1 if plus else (0 if minus else None)

def compile_rule(n,ones):
    action=declaration(n,ones)
    assert action is not None
    # The rule generator sees counts, never theta or the channel probability.
    return json.dumps({'format':'persistent-rule-v1','readings':n,'ones':ones,
                       'action':action,'scope':'unchanged task property and evidence meaning'},sort_keys=True)

def install(serialized):
    r=json.loads(serialized)
    assert r['format']=='persistent-rule-v1'
    assert r['action']==declaration(r['readings'],r['ones'])
    # Source/evidence consistency only; authenticity and physical scope are separate.
    return lambda:r['action']

def account(n,blob,theta):
    cash=INITIAL; minimum=cash;events=[];service=0
    for _ in range(n):
        assert cash>=1;cash-=1;minimum=min(minimum,cash)
    assert cash>=1;cash-=1;minimum=min(minimum,cash)
    for generation,count in enumerate(SCHEDULE):
        if generation:
            assert cash>=2;cash-=2;minimum=min(minimum,cash)
            # Two actual serialization/reparse handoffs; same learning rule for A/B/C.
            blob=json.dumps(json.loads(blob),sort_keys=True)
        policy=install(blob)
        for _ in range(count):
            assert cash>=1;cash-=1;minimum=min(minimum,cash)
            if policy()!=theta:
                return {'covered_error':True,'services_before_error':service,
                        'cash_at_first_error':cash,'minimum_cash':minimum}
            cash+=2;service+=1
        events.append({'generation':generation,'served':count,'cash_after':cash})
    assert service==sum(SCHEDULE)
    assert cash==INITIAL-n-1-4+sum(SCHEDULE)
    return {'covered_error':False,'correct_services':service,'closing_cash':cash,
            'minimum_cash':minimum,'generation_endpoints':events}

terminal_programs={}; laws={}; state_visits=0
for theta in (0,1):
    probability_one=F(3,4) if theta else F(1,4)
    alive={0:F(1)}; terminals=[]; cost=F(0)
    for n in range(1,CAP+1):
        cost+=sum(alive.values())
        nxt=defaultdict(F)
        for ones,mass in alive.items():
            state_visits+=1
            for z,prob in [(0,1-probability_one),(1,probability_one)]:
                s=ones+z;w=mass*prob;answer=declaration(n,s)
                if answer is None:nxt[s]+=w
                else:
                    key=f'{n}:{s}'
                    if key not in terminal_programs:
                        blob=compile_rule(n,s)
                        terminal_programs[key]={'n':n,'ones':s,'serialized_rule':blob}
                    terminals.append((n,s,w,answer))
        alive=dict(nxt)
    correct=sum((w for n,s,w,a in terminals if a==theta),F(0))
    wrong=sum((w for n,s,w,a in terminals if a!=theta),F(0))
    refusal=sum(alive.values(),F(0))
    assert correct+wrong+refusal==1
    assert wrong<=F(1,100)
    assert cost==sum((n*w for n,s,w,a in terminals),F(0))+CAP*refusal
    minimum=INITIAL;cash_weight=F(0);declared=correct+wrong
    for n,s,w,a in terminals:
        trace=account(n,terminal_programs[f'{n}:{s}']['serialized_rule'],theta)
        assert trace['covered_error']==(a!=theta)
        if a==theta:
            minimum=min(minimum,trace['minimum_cash'])
            cash_weight+=w*trace['closing_cash']
    laws[str(theta)]={'correct_declaration':str(correct),'wrong_declaration':str(wrong),
                     'refusal_at_cap':str(refusal),'expected_readings':str(cost),
                     'correct_declaration_decimal':float(correct),
                     'wrong_declaration_decimal':float(wrong),'refusal_decimal':float(refusal),
                     'expected_readings_decimal':float(cost),
                     'terminal_count_states':len(terminals),
                     'minimum_cash_on_correct_declarations':minimum,
                     'conditional_mean_closing_cash_on_correct':str(cash_weight/correct),
                     'all68_service_probability_persistent':str(correct),
                     'all68_service_probability_fresh_fair_labels':str(declared/F(2**sum(SCHEDULE))),
                     'all68_error_free_service_probability_unannounced_reversal':str(F(0))}

assert laws['0']['correct_declaration']==laws['1']['correct_declaration']
assert laws['0']['wrong_declaration']==laws['1']['wrong_declaration']
assert laws['0']['expected_readings']==laws['1']['expected_readings']
representative=next(x for x in terminal_programs.values() if x['n']==12 and x['ones']==12)
assert install(representative['serialized_rule'])()==1
representative_trace=account(12,representative['serialized_rule'],1)
assert representative_trace['correct_services']==68
result={'fixture':'one exact stopped-evidence and inherited reuse model',
        'cap':CAP,'threshold':THRESHOLD,'initial_modeled_cash':INITIAL,
        'service_schedule':list(SCHEDULE),'laws':laws,
        'state_visits_across_two_symmetric_laws':state_visits,
        'distinct_emitted_rule_states':len(terminal_programs),
        'representative_rule':representative,'representative_trace':representative_trace,
        'architecture_comparison':'A,B,C have identical rule access,actions and prices; no strict advantage shown',
        'scope':'Finite enumeration of stipulated iid calibration observations about a persistent task property; no real safety channel,market,H constructor or autonomous method discovery',
        'random_samples':0,'simulation':False,'passed':True}
def write(name,value):(P/name).write_text(json.dumps(value,indent=2)+'\n')
write('result.json',result)
write('emitted-rules.json',terminal_programs)
run={'command':'python3 -B exact_reuse.py','exit_status':0,
     'elapsed_seconds':time.perf_counter()-started,
     'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
     'result_sha256':hashlib.sha256((P/'result.json').read_bytes()).hexdigest(),
     'scientific_runs':1,'random_samples':0,'simulations':0}
write('run.json',run)
write('run-manifest.json',{n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['exact_reuse.py','result.json','emitted-rules.json','run.json']})
print(json.dumps({'passed':True,'theta1':laws['1'],'state_visits':state_visits,
                  'distinct_rules':len(terminal_programs),'seconds':run['elapsed_seconds']}))
