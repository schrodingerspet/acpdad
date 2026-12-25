from learn import *
import gzip
def replica(split,amplitude):
 rows=[]
 for i,(meta,d,rng) in enumerate(recordings(split)):
  t,u,alt,z,v,hid,ta,a,th,h,H,B,D=d;win=(t>=4000)&(t<10000)
  noise=np.random.default_rng((1000 if split=='train' else 2000)+i).uniform(-1,1,len(h))
  q=rng.random(len(t));is_tr=split=='train'
  delays=[25,100,80] if is_tr else [50,200,50]
  cases={'clean':(0,0,0),'queueA':(delays[0],0,0),'queueB':(delays[1],0,0),'jitter':(q*delays[2],0,0)}
  for lag in ([1,8,16] if is_tr else [1,4,16]):cases['lag'+str(lag)]=(0,lag,0)
  for name,dv in zip(['offsetA','offsetB'],[.3,1.2] if is_tr else [.5,-.5]):cases[name]=(0,0,dv)
  for name,(delay,lag,dv) in cases.items():
   r=queue(t,delay);ix=np.arange(len(t))-win*lag
   f=features(r,u[ix],alt[ix]+dv*win,z[ix]+dv*win,v[ix],ta,a,th,h+amplitude*noise,H,B,D)[win].copy()
   f['reference']=1 if lag else 2 if dv else 0
   f['case']=name;f['flight']=i;f['amplitude']=amplitude
   rows.append(f)
 return pd.concat(rows,ignore_index=True)
def fit():
 tr=[replica('train',e) for e in [0,.05]]
 va=pd.concat([replica('validation',e) for e in [0,.05]],ignore_index=True)
 old=dataset('train')[0];old=old[old.active].reset_index(drop=True)
 assert np.array_equal(tr[0][ALL+['reference']],old[ALL+['reference']])
 aug=pd.concat(tr,ignore_index=True)
 models={}
 for k,df,cols in [('H0',tr[0],ALL),('L0',tr[0],ALL),('H5',aug,ALL),('L5',aug,ALL),('T5',aug,TIMING),('P5',aug,PHYS),('M5',aug,[c for c in ALL if c!='latch'])]:
  m=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,class_weight='balanced',random_state=42)) if k[0]=='L' else HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_leaf_nodes=31,min_samples_leaf=15,early_stopping=False,random_state=42,class_weight='balanced')
  models[k]=(m.fit(df[cols],df.reference),cols)
 cuts={};grid={}
 for k in ['reversal','peak','fixed','late','latch']:
  grid[k]={round(j/20,2):float(recall_score(va.reference,rule(va,k,j/20),average='macro')) for j in range(1,21)}
  best=[v for v,w in grid[k].items() if w==max(grid[k].values())]
  cuts[k]=best[(len(best)-1)//2]
 def predict(df):
  res=df[[c for c in ['flight','case','reference','amplitude','rate','index','reversal','latch','source_idx','suite'] if c in df]].copy().rename(columns={'reversal':'step_cue','latch':'state'})
  for k,cut in cuts.items():res[k]=rule(df,k,cut)
  for k,(m,cols) in models.items():res[k]=m.predict(df[cols])
  return res
 return predict,dict(training=len(aug),validation=len(va),cuts=cuts,grid=grid),predict(va)
def scenarios(meta,d,i):
 t,u,alt,z,v,hid,ta,a,th,h,H,B,D=d;win=(t>=4000)&(t<10000)
 rng=np.random.default_rng(3000+i);noise=rng.uniform(-1,1,len(h));q=rng.random(len(t))
 block=rng.uniform(-1,1,len(h))[np.arange(len(h))//10]
 def view(suite,name,amp=.05,delay=0,lag=0,dv=0,reorder=False,correlated=False,reset=False):
  r=t+win*delay if reorder else queue(t,delay)
  j=np.argsort(r,kind='stable');k=j-(win*lag)[j]
  assert k.min()>=0
  if reset:
   j=j[t[j]>=5000];k=j-4*win[j]
  m=win[j]
  f=features(r[j],u[k],alt[k]+dv*m,z[k]+dv*m,v[k],ta,a,th,h+amp*(block if correlated else noise),H,B,D)
  f['reference']=1 if np.any(lag) else 2 if dv else 0
  f['case']=name;f['suite']=suite;f['source_idx']=k;f['index']=j
  for key,val in meta.items():f[key]=val
  return f[m].copy()
 rows=[view('main','benign'),view('main','queue50',delay=50),view('main','queue200',delay=200),view('main','fifo',delay=q*50),view('main','unordered100',delay=q*100,reorder=True)]
 for lag in [1,4,16]:rows.append(view('main','lag'+str(lag),lag=lag))
 rows.append(view('main','gradual',lag=np.clip(1+((t-4000)//1000).astype(int),1,6)))
 for dv in [-.5,-.1,.1,.5]:rows.append(view('main',str(dv),dv=dv))
 for amp in [0,.01,.05,.1]:rows.append(view('noise',str(amp),amp=amp))
 rows.append(view('noise','block',correlated=True))
 for a1 in [.05,.1,.2,.5]:
  for sign in [-1,1]:rows.append(view('offset',str(sign*a1),dv=sign*a1))
 for bound in [50,100,200]:rows.append(view('order',str(bound),delay=q*bound,reorder=True))
 rows.append(view('reset','missed',lag=4,reset=True))
 return pd.concat(rows,ignore_index=True)
def run(out,confirm):
 out.mkdir(exist_ok=True)
 predict,cfg,va=fit()
 print(cfg['cuts'],flush=True)
 config=json.dumps(cfg,indent=2)
 if not confirm:
  (out/'fit.json').write_text(config)
  va.to_csv(out/'development.csv.gz',index=False)
 else:
  assert config==(out/'fit.json').read_text()
  pd.testing.assert_frame_equal(va,pd.read_csv(out/'development.csv.gz'),check_dtype=False)
  for i,(meta,d,_) in enumerate(recordings('test')):
   x=predict(scenarios(meta,d,i))
   x.to_csv(out/'decisions.csv.gz',mode='w' if i==0 else 'a',header=i==0,index=False)
   print(i,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),'--test' in sys.argv)
