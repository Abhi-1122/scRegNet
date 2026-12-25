from pathlib import Path
import json,time,sys
cells=['hESC','hHEP','mESC','mHSC-E']
while True:
    files=sorted(Path('analysis/out/pair').glob('w27m_*.json'))
    old=Path('results.txt').read_text().splitlines()
    seen=set(old)
    with open('results.txt','a') as f:
        for path in files:
            j=json.loads(path.read_text())
            _,c,b,a,s=path.stem.split('_')
            row=[cells.index(c)+1,b[1:],2+int(a=='transfer'),s[1:],j['n'],j['epoch']]+[j['refit'][k] for k in ['auc','aupr','within','swap']]
            line='\t'.join(map(str,row))
            if line not in seen: print(line,file=f)
    p=Path('PROGRESS.md')
    txt=p.read_text()
    status=next(x for x in txt.splitlines() if x.startswith("W27 motif graph comparison"))
    update=f"W27 motif graph comparison on ADA. {len(files)}/48 complete."
    if status!=update: p.write_text(txt.replace(status,update,1))
    if len(files)>=48 or '--watch' not in sys.argv: break
    time.sleep(15)
