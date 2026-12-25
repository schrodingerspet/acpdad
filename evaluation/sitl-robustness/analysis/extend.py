from experiment import *
import os
def extra(f):
 x=f.copy()
 x['same']=(x.step==0).astype(int)
 seq=np.arange(len(x))
 x['repeat_state']=(np.maximum.accumulate(np.where(x.same,seq,-100))>np.maximum.accumulate(np.where(~x.late,seq,-1))).astype(int)
 return x
# Training examples each start at a normal window boundary; state from earlier data must be empty.
def run(dest):
 out=Path(dest);out.mkdir(exist_ok=True)
 base,cfg,_=fit()
 assert cfg['cuts']['latch']==.25
 parts=[replica('train',v) for v in [0,.05]]
 more=[]
 for i,(meta,d,_) in enumerate(recordings('train')):
  t,u,alt,z,v,hid,ta,a,th,h,H,B,D=d;w=(t>=4000)&(t<10000)
  rng=np.random.default_rng(1000+i);noise=rng.uniform(-.05,.05,len(h));q=rng.random(len(t))
  for delay,dv in [(80,0),(140,0),(0,.08),(0,-.15)]:
   r=t+q*w*delay;j=np.argsort(r,kind='stable')
   x=features(r[j],u[j],(alt+w*dv)[j],(z+w*dv)[j],v[j],ta,a,th,h+noise,H,B,D)
   assert not any(x.step[t<4000]==0)
   x['reference']=int(dv!=0)*2;x['case']='extra'+str(delay)+'_'+str(dv);x['flight']=i;x['amplitude']=.05
   more.append(x[w[j]])
 tr=pd.concat(parts+more,ignore_index=True)
 tr=pd.concat([extra(x) for _,x in tr.groupby(['flight','case','amplitude'],sort=False)],ignore_index=True)
 print('train',len(tr),flush=True)
 plus=ALL+['same','repeat_state'];models={}
 for key,cols in [('HX',ALL),('LX',ALL),('HD',plus)]:
  model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight='balanced',random_state=42)) if key=='LX' else HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_leaf_nodes=31,min_samples_leaf=15,early_stopping=False,random_state=42,class_weight='balanced')
  models[key]=(model.fit(tr[cols],tr.reference),cols)
 import data
 os.chdir('follow')
 # Work on the authenticated local follow-up plan, with its own cohort size.
 for i,(meta,d,_) in enumerate(follow_data.recordings('test')):
  x=scenarios(meta,d,i+1000)
  x=pd.concat([extra(y) for _,y in x.groupby(['suite','case'],sort=False)],ignore_index=True)
  y=base(x)
  for k,(model,cols) in models.items():y[k]=model.predict(x[cols])
  y['dup']=rule(x,'repeat_state',.1)
  y['low']=rule(x,'latch',.1)
  y['same']=x.same;y['repeat_state']=x.repeat_state
  y.to_csv(Path('..')/out/'decisions.csv.gz',index=False,header=i==0,mode='w' if i==0 else 'a')
 os.chdir('..')
import follow_data
if __name__=='__main__':run(sys.argv[1])
