from data import *
import sys
out=Path(sys.argv[1])
a=pd.read_csv(out/'decisions.csv.gz',dtype={'case':str})
models=['reversal','peak','fixed','late','latch','L0','L5','H0','H5','T5','P5','M5','HX','LX','HD','dup','low']
print(len(a),a.columns);rows=[];cases=[]
for (rate,fid),x in a.groupby(['rate','flight']):
 m=x[x.suite=='main']
 assert m.case.nunique()==13 and len(m)==13*len(m[m.case=='benign'])
 for k in models:
  mat=np.bincount(m.reference*3+m[k],minlength=9).reshape(3,3)
  rec=100*mat.diagonal()/mat.sum(axis=1)
  rows.append(dict(rate=rate,flight=fid,model=k,n=len(m),matrix=str(mat.tolist()),benign=rec[0],replay=rec[1],fdi=rec[2],macro=rec.mean()))
 for (suite,name),y in x.groupby(['suite','case']):
  for k in models:
   b,r,u=np.bincount(y[k],minlength=3)
   cases.append([rate,fid,suite,name,k,len(y),b,r,u,int(sum(y.step_cue)),int(sum(y.state)),int(any(y.state)),int(any(y[k]==1))])
d=pd.DataFrame(rows);d.to_csv(out/'per_flight.csv',index=False)
c=pd.DataFrame(cases,columns=['rate','flight','suite','case','model','n','benign','replay','fdi','cue','state','any_state','any_replay'])
c.to_csv(out/'cases.csv',index=False)
s=c.groupby(['rate','suite','case','model']).sum(numeric_only=True).reset_index()
s.to_csv(out/'conditions.csv',index=False)
draw=np.random.default_rng(42).integers(0,12,(10000,12))
def interval(z):return np.percentile(np.asarray(z)[draw].mean(axis=1),[2.5,97.5])
tab=[]
for rate in [8]:
 p=d[d.rate==rate].pivot(index='flight',columns='model',values='macro')
 for k in models:
  z=d[(d.model==k)&(d.rate==rate)]
  diff=p[k]-p.latch
  tab.append([rate,k,*z[['benign','replay','fdi','macro']].mean(),diff.mean(),*(interval(diff) if rate==8 else [None,None])])
r=pd.DataFrame(tab,columns=['rate','model','benign','replay','fdi','macro','difference','lo','hi'])
r.to_csv(out/'models.csv',index=False)
print(r[r.rate==8].round(3).to_string(index=False));print(r.pivot(index='model',columns='rate',values='macro').round(2))
b=c[(c.rate==8)&(c.suite=='noise')&(c.case=='0.05')].copy()
b['pct']=100*b.fdi/b.n
p=b.pivot(index='flight',columns='model',values='pct')
diff=p.H5-p.H0
result=dict(clean_training=p.H0.mean(),augmented=p.H5.mean(),delta=diff.mean(),ci=interval(diff).tolist(),above=int((diff>0).sum()),below=int((diff<0).sum()))
(out/'primary.json').write_text(json.dumps(result,indent=2));print(result)
print(s.query('rate==8 and model=="H5"')[['suite','case','n','benign','replay','fdi','cue','state','any_state']].to_string(index=False))
