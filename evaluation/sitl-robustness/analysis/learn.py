from data import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import recall_score
import sys,time
TIMING=['age','interval','step','reversal','recent','latch']
PHYS=['hud','vertical','residual']
ALL=TIMING+PHYS
labels=['benign','replay','FDI']
def features(r,s,alt,z,v,ta,a,th,h,H,B,D):
 ja=np.searchsorted(ta,r,side='right')-1;jh=np.searchsorted(th,r,side='right')-1
 ok=(ja>=0)&(r-ta[ja]<=3*H)
 age=np.where(ok,(a[ja]-s-D)/B,0)
 step=np.r_[B,np.diff(s)]/B;rev=step<=0
 peak=s<=np.r_[-np.inf,np.maximum.accumulate(s[:-1])]
 late=age>.6
 ix=np.arange(len(s))
 last=np.maximum.accumulate(np.where(rev,ix,-100))
 reset=np.maximum.accumulate(np.where(~late,ix,-1))
 latch=(last>reset)
 interval=np.r_[H,np.diff(r)]/H
 hud=np.where((jh>=0)&(r-th[jh]<=1000),abs(alt-h[jh]),0)
 vertical=np.where(step>0,abs(np.r_[0.,np.diff(z)]+v*step*B/1000),0)
 vertical[0]=0
 return pd.DataFrame(dict(age=age,interval=interval,step=step,reversal=rev.astype(int),recent=(ix-last<10).astype(int),latch=latch.astype(int),hud=hud,vertical=vertical,residual=np.maximum(hud,vertical),peak=peak,late=late,fixed=age*B>250))
def dataset(split):
 rows=[];hashes=[];train=split=='train'
 for meta,d,rng in recordings(split):
  t,u,alt,z,v,hid,ta,a,th,h,H,B,D=d;win=(t>=4000)&(t<10000)
  q=rng.random(len(t))
  delay=[25,100,80] if train else [50,200,50]
  cases={'clean':(0,0,0),'queueA':(delay[0],0,0),'queueB':(delay[1],0,0),'jitter':(q*delay[2],0,0)}
  for lag in ([1,8,16] if train else [1,4,16]):cases['lag'+str(lag)]=(0,lag,0)
  for name,dv in zip(['offsetA','offsetB'],[.3,1.2] if train else [.5,-.5]):cases[name]=(0,0,dv)
  for name,(delay,lag,dv) in cases.items():
   r=queue(t,delay);ix=np.arange(len(t))-win*lag
   assert ix.min()>=0
   f=features(r,u[ix],alt[ix]+dv*win,z[ix]+dv*win,v[ix],ta,a,th,h,H,B,D)
   for k,w in meta.items():f[k]=w
   f['case']=name;f['active']=win;f['reference']=win*(1 if lag else 2 if dv else 0)
   f['index']=np.arange(len(t));f['receipt']=r;f['source']=u[ix]
   rows.append(f[t>=2000])
  hashes.append(sha(Path(split)/meta['flight']/'flight.json'))
 return pd.concat(rows,ignore_index=True),hashes
def rule(df,k,cut):return np.where(df[k]>0,1,np.where(df.residual>=cut,2,0))
def learn(dest,final=False):
 dest.mkdir(exist_ok=True)
 train,ht=dataset('train');val,hv=dataset('validation')
 assert len(set(ht+hv))==24
 train=train[train.active];val=val[val.active]
 models={}
 for k,cols in [('logit',ALL),('boost',ALL),('time',TIMING),('physical',PHYS),('nolatch',[x for x in ALL if x!='latch'])]:
  model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight='balanced',random_state=42)) if k=='logit' else HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_leaf_nodes=31,min_samples_leaf=15,early_stopping=False,random_state=42,class_weight='balanced')
  models[k]=(model.fit(train[cols],train.reference),cols)
 cuts={};grid={}
 for k in ['reversal','peak','fixed','late','latch']:
  grid[k]={round(j/20,2):recall_score(val.reference,rule(val,k,j/20),average='macro') for j in range(1,21)}
  best=[v for v,w in grid[k].items() if w==max(grid[k].values())]
  cuts[k]=best[(len(best)-1)//2]
 def predict(df):
  out=df[['flight','case','index','receipt','source','rate','active','reference']].copy()
  for k,cut in cuts.items():out[k]=rule(df,k,cut)
  for k,(model,cols) in models.items():out[k]=model.predict(df[cols])
  return out
 vr=predict(val)
 config=json.dumps(dict(train=len(train),validation=len(val),thresholds=cuts,grid=grid,train_sha=ht,val_sha=hv),indent=2)
 if not final:
  (dest/'fit.json').write_text(config)
  vr.to_csv(dest/'validation_predictions.csv.gz',index=False)
  print(len(train),len(val),cuts)
 else:
  assert config==(dest/'fit.json').read_text()
  old=pd.read_csv(dest/'validation_predictions.csv.gz')
  assert (old[list(models)]==vr[list(models)].reset_index(drop=True)).all().all()
  test,hs=dataset('test');assert len(set(hs+ht+hv))==48
  tr=predict(test)
  tr.to_csv(dest/'predictions.csv.gz',index=False)
  print('test rows',len(test),'active',test.active.sum())
if __name__=='__main__':learn(Path(sys.argv[1]),'--test' in sys.argv)
