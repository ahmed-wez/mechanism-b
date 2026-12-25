import json
from discrimination import run as discriminate
from discovery import run as screen

def run():
    result={}
    for name in ('cubic','wave'):
        result[name]={}
        for method in ('active','random','zero'):
            records=[discriminate(6000+s,32,name,method,10000+s) for s in range(16)]
            result[name][method]=sum(r['new_predictions'][-1]['winner']==name for r in records)
    winner=discriminate()['new_predictions'][-1]['winner']
    return dict(independent_32_site_batches_correct_out_of_16=result,
                second_stage_screen=screen(winner))
if __name__=='__main__':print(json.dumps(run(),indent=2))
