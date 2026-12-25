"""Check field contrasts and selection thresholds against the published PDF."""
from decimal import Decimal as D
from pathlib import Path
import hashlib,json,re,sys
import fitz
HERE=Path(__file__).resolve().parent
def numbers(text):
    return [D(x) for x in re.findall(r'(?<!\d)-?\d+\.\d+',text.replace('−','-'))]
def main(file):
    data=Path(file).read_bytes()
    pdf=fitz.open(stream=data,filetype='pdf')
    lines=pdf[22].get_text().replace('−','-').splitlines()
    def extract(label,offset):
        idx=next(i for i,x in enumerate(lines) if x==label and numbers(lines[i+offset]))
        return [D(x) for x in lines[idx+offset:idx+offset+5]]
    f=extract('Flyer treatment',1);o=extract('Flyer with opt-out',1)
    # The separate-charity coefficient rows have identical headings; the
    # interaction label appears after the five coefficients in PDF text order.
    rows={}
    for charity in ('ECU','La Rabida'):
        positions=[i for i,x in enumerate(lines) if x=='* '+charity+' charity']
        assert len(positions)==2
        rows[charity]=[[D(x) for x in lines[i-5:i]] for i in positions]
    rows['pooled']=[f,o]
    wage=D('9.5');speed=D(20);fast=D(25)
    saving=wage*(1/speed-1/fast)
    estimates={}
    for label,(fly,opt) in rows.items():
        delta=[a-b for a,b in zip(opt,fly)]
        assert abs(delta[1]-sum(delta[2:4]))<D('.0003')
        rate=1/(1/speed+delta[4]/wage)
        assert abs(delta[4]+wage*(1/speed-1/rate))<D('1e-20')
        estimates[label]=dict(open=delta[0],give=delta[1],gross=delta[4],
                              net=delta[4]+saving,break_even=rate)
    text=pdf[46].get_text()
    structural={}
    for idx,charity in enumerate(['La Rabida','ECU']):
        parts=text.split('Welfare in fund-raiser with ')
        arm=[]
        for section in parts:
            gross=section.split('Money raised per household contacted\n')[1].split('\n')[idx]
            net=section.split('Money raised per household, net of salary\n')[1].split('\n')[idx]
            welfare=section.split('Welfare per household contacted (in $)\n')[1].split('\n')[idx]
            arm.append([numbers(line)[0] for line in [gross,net,welfare]])
        (g0,n0,w0),(gf,nf,wf),(go,no,wo)=arm
        assert abs((go-gf)+saving-(no-nf))<=D('.002')
        structural[charity]=dict(opt_minus_flyer_gross=go-gf,opt_minus_flyer_net=no-nf,
            net_cost_audit=go-gf+saving,opt_minus_flyer_welfare=wo-wf,opt_vs_no_drive_net=no,
            opt_vs_no_drive_welfare=wo,best_net=['no_drive','baseline','flyer','opt_out'][[D(0),n0,nf,no].index(max(0,n0,nf,no))])
    return dict(pdf_sha256=hashlib.sha256(data).hexdigest(),sample=7668,
                labor_saving=saving,field=estimates,structural=structural)
if __name__=='__main__':
    d=main(sys.argv[1]);(HERE/'results.json').write_text(json.dumps(d,default=str,indent=2));print(d)
