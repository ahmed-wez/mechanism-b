"""Authorized cancellation, the customer's expected terms, and a new quote before consent."""
from offers import install,command
from pathlib import Path
import sqlite3,tempfile,json
def run(root):
    path=root/'revisions.db';install(path)
    issuer=sqlite3.connect(path);copy=sqlite3.connect(path)
    results=[]
    for key,(can_cancel,conditional) in enumerate(((False,False),(True,False),(True,True))):
        command(issuer,'book',key);command(issuer,'bind',key,(2,2))
        # Both terminals present public quotes and refund the entire enrollment deposit.
        seen=tuple(issuer.execute('select kind,price from slot where id=?',(key,)).fetchone())
        if can_cancel:
            with copy:
                copy.execute("""update slot set price='6',kind=3 where id=? and stage='offered'""",(key,))
        if conditional:
            # Same atomic transaction checks the complete immutable terms for this simple quote.
            with issuer:
                issuer.execute('begin immediate')
                issuer.execute("""update slot set stage='settled',balance='10',receipt='2',filled=1
                              where id=? and kind=? and price=? and stage='offered'""",(key,*seen))
        else:command(issuer,'answer',key,True)
        balance,receipt,served=command(issuer,'read',key)
        results.append(dict(copy_may_requote=can_cancel,conditional=conditional,charged=int(receipt),
                            supplied=served,buyer_net=2*served-int(receipt)))
    issuer.close();copy.close()
    return results
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:print(json.dumps(run(Path(d)),indent=2))
