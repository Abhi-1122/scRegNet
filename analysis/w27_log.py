from pathlib import Path
import json,time,sys
cells=['hESC','hHEP','mESC','mHSC-E']
extension='--f40' in sys.argv
limit=48
while True:
    files=sorted(Path('analysis/out/pair').glob('w27*_*_f40_*_s?.json' if extension else 'w27_*.json'))
    old=Path('results.txt').read_text().splitlines()
    seen=set(old)
    with open('results.txt','a') as f:
        for path in files:
            j=json.loads(path.read_text())
            prefix,c,b,a,s=path.stem.split('_')
            row=[cells.index(c)+1,b[1:],2*int(prefix=='w27m')+int(a=='transfer'),s[1:],j['n'],j['epoch']]+[j['refit'][k] for k in ['auc','aupr','within','swap']]
            line='\t'.join(map(str,row))
            if line not in seen: print(line,file=f)
    p=Path('PROGRESS.md')
    txt=p.read_text()
    status=next(x for x in txt.splitlines() if x.startswith('**Status (live)'))
    update=f'**Status (live):** 2026-12-26 W27 same-species transfer and scratch runs {len(files)}/48 complete. W26 shuffle scores complete.'
    if extension:
        update=f'**Status (live):** W27 40% extension {len(files)}/48 complete. Previous 96 verified.'
    if status!=update: p.write_text(txt.replace(status,update,1))
    if len(files)>=48 or '--watch' not in sys.argv: break
    time.sleep(15)
