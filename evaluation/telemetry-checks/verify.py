import csv,gzip,hashlib
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
def check(ok):
 if not ok: raise ValueError("Evidence or metric mismatch")
for line in (root/'SHA256SUMS').read_text().splitlines():
 digest,name=line.split()
 check(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest)
def rows(name):
 with (gzip.open if name.endswith('.gz') else open)(root/name,'rt') as f:
  yield from csv.DictReader(f)
truth,scored,pred,hit=[Counter() for _ in range(4)]
for r in rows('observations.csv.gz'):
 t,p=r['Target_Label'],r['prediction']
 truth[t]+=1
 if r['timely_prediction']=='True':
  scored[t]+=1;pred[p]+=1;hit[t]+=int(p==t)
f=sum(2*hit[t]/(scored[t]+pred[t]) for t in truth)/len(truth)
rec=sum(hit[t]/truth[t] for t in truth)/len(truth)
print('A scheduled, timely macro F1 %, scheduled macro recall %',sum(truth.values()),round(f*100,2),round(rec*100,2))
check((sum(truth.values()),round(f*100,2),round(rec*100,2))==(18000,90.92,81.86))
b=list(rows('combined.csv.gz'))
for k,n in [('clean',2304),('lag4',28),('lag16',69),('offset+0.5',256),('offset-0.5',256),('offset+2',259),('offset-2',259)]:
 g=[r for r in b if r['case']==k]
 correct=sum(r['prediction']==r['reference'] for r in g)
 extra=sum(r['prediction']=='Benign' and float(r['score'])>0.6696871020195408 for r in g)
 print('B case, total, correct, added warnings',k,len(g),correct,extra)
 check((len(g),correct,extra)==(2304,n,2 if k=='offset-2' else 0))
ticks=[sum(int(r[k]) for r in rows('timer.csv')) for k in ['detected_ticks','active_ticks','other_ticks_flagged']]
print('B watchdog detected, active, outside',ticks)
check(ticks==[663,1200,108])
g=[r for r in rows('predictions.csv.gz') if r['suite']=='reset' and r['case']=='missed']
v=[len(g),sum(r['HGB']=='1' for r in g),sum(r['union_warning']=='True' for r in g)]
print('C late start, replay labels, combined warnings',v)
check(v==[2640,0,54])
print('PASS for selected ledger metrics only')
