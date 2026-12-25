"""Replay all orders of one ordinary edit, confirmation and printing after inspection."""
import itertools,json,tempfile
from pathlib import Path
from dispatch import Queue
from study import accept_exact

def experiment(root):
    results={}
    for mode,guard in itertools.product(('offer','accept','print'),(False,True)):
        path=root/f'{mode}-{guard}.db'
        main=Queue(path,mode)
        other=Queue(path,mode)
        row=[]
        for key,seq in enumerate(('EAP','AEP','APE')):
            main.call(key,'offer','first edition')
            assert main.call(key,'view')=='first edition'
            for a in seq:
                if a=='E':other.call(key,'edit','second edition')
                if a=='A':
                    if guard:accept_exact(main,key,'first edition')
                    else:main.call(key,'accept')
                if a=='P':main.call(key,'print')
            # Reopen from disk. A separate connection retries the same request.
            main.close();main=Queue(path,mode)
            if guard:accept_exact(main,key,'first edition')
            else:main.call(key,'accept')
            main.call(key,'print')
            n=main.db.execute('select count(*) from output where id=?',(key,)).fetchone()[0]
            assert n<=1
            value=main.call(key,'receipt')
            row.append('refused' if value is None else 'correct' if value=='first edition' else 'mismatch')
        main.close();other.close()
        results[mode+(' + conditional commit' if guard else '')]=row
    return results
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp:print(json.dumps(experiment(Path(temp)),indent=2))
