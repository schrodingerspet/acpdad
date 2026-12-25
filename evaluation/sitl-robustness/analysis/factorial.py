"""Compare the two training additions using archived flight recordings."""
from pathlib import Path
import os,sys
sys.path.insert(0,os.getcwd())
from experiment import replica,features,scenarios,recordings,ALL,HistGradientBoostingClassifier,np,pd
import follow_data
out=Path(__file__).resolve().parent/'factorial'
out.mkdir(exist_ok=True)
base=pd.concat([replica('train',v) for v in [0,.05]],ignore_index=True)
assert len(base)==41472
added={'offset':[],'order':[]}
for i,(meta,d,_) in enumerate(recordings('train')):
 t,u,alt,z,v,hid,ta,a,th,h,H,B,D=d;w=(t>=4000)&(t<10000)
 rng=np.random.default_rng(1000+i);noise=rng.uniform(-.05,.05,len(h));q=rng.random(len(t))
 for delay,dv in [(80,0),(140,0),(0,.08),(0,-.15)]:
  r=t+q*w*delay;j=np.argsort(r,kind='stable')
  x=features(r[j],u[j],(alt+w*dv)[j],(z+w*dv)[j],v[j],ta,a,th,h+noise,H,B,D)
  x['reference']=int(dv!=0)*2
  added['order' if delay else 'offset'].append(x[w[j]])
models={}
added['H5']=[]
added['HX']=[]
for i in range(0,len(added['order']),2):
 for arm in ['order','offset']:
  added['HX'].extend(added[arm][i:i+2])
for k in added:
 tr=pd.concat([base]+added[k],ignore_index=True)
 assert len(tr)=={'H5':41472,'HX':50688}.get(k,46080)
 model=HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_leaf_nodes=31,min_samples_leaf=15,early_stopping=False,random_state=42,class_weight='balanced')
 models[k]=model.fit(tr[ALL],tr.reference)
frozen=pd.read_csv('reference/followresults/decisions.csv.gz',dtype={'case':str}).query("suite=='main'")
keys=['flight','case','index','reference','source_idx']
results=[]
os.chdir('follow')
for i,(meta,d,_) in enumerate(follow_data.recordings('test')):
 x=scenarios(meta,d,i+1000).query("suite=='main'")
 y=x[keys].copy()
 for k in models:y['fit_'+k]=models[k].predict(x[ALL])
 results.append(y)
p=pd.concat(results).merge(frozen[keys+['H5','HX']],on=keys,how='outer',validate='one_to_one')
assert len(p)==29952 and not p.isna().any().any()
for k in ['H5','HX']:
 assert np.array_equal(p.pop('fit_'+k),p[k]),k
p=p.rename(columns={'fit_offset':'offset','fit_order':'order'})
p.to_csv(out/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
rows=[]
for flight,g in p.groupby('flight'):
 for k in ['H5','offset','order','HX']:
  mat=pd.crosstab(g.reference,g[k]).to_numpy()
  r=100*mat.diagonal()/mat.sum(axis=1)
  rows.append([flight,k,*r,r.mean(),sum((g.case=='unordered100')&(g[k]==1)),sum((g.case=='gradual')&(g[k]==1))])
df=pd.DataFrame(rows,columns=['flight','arm','benign','replay','FDI','macro','false_replay','staircase'])
df.to_csv(out/'flights.csv',index=False)
a=df.groupby('arm',sort=False).agg({**dict.fromkeys(['benign','replay','FDI','macro'],'mean'),'false_replay':'sum','staircase':'sum'})
a.to_csv(out/'summary.csv');print(a.to_string())
m=df.pivot(index='flight',columns='arm',values='macro')
ix=np.random.default_rng(42).integers(0,12,(10000,12))
effects=[]
for name,d in [('offset_only',m.offset-m.H5),('order_only',m.order-m.H5),('joint',m.HX-m.H5),('interaction',m.HX-m.order-m.offset+m.H5)]:
 effects.append([name,d.mean(),*np.percentile(d.to_numpy()[ix].mean(1),[2.5,97.5])])
pd.DataFrame(effects,columns=['contrast','pp','lower','upper']).to_csv(out/'contrasts.csv',index=False)
print(effects)
