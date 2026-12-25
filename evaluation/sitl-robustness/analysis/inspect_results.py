from data import *
import os,ast
os.environ['MAVLINK20']='1'
from pymavlink import mavutil
import follow_data
ledger=[];seen=set()
for directory,split in [('.','train'),('.','validation'),('.','test'),('follow','test')]:
 os.chdir(directory)
 for meta,v,_ in (recordings if directory=="." else follow_data.recordings)(split):
  root=Path(split)/meta['flight'];x=load(root/'flight.json');h=sha(root/'flight.json')
  assert h not in seen;seen.add(h)
  parser=mavutil.mavlink.MAVLink(None);n=[0,0,0]
  for t,k,hexdata in x['frames']:
   if k not in ['GLOBAL_POSITION_INT','ATTITUDE','VFR_HUD']:continue
   m=parser.decode(bytearray.fromhex(hexdata));assert m.get_type()==k
   if k=='GLOBAL_POSITION_INT':
    j=n[0];assert [v[i][j] for i in [1,2,3,4]]==[m.time_boot_ms,m.alt/1000,m.relative_alt/1000,m.vz/100];n[0]+=1
   elif k=='ATTITUDE':assert v[7][n[1]]==m.time_boot_ms;n[1]+=1
   else:assert v[9][n[2]]==m.alt;n[2]+=1
  ledger.append(dict(directory=directory,**meta,positions=n[0],attitudes=n[1],hud=n[2],hidden=int(v[5].sum()),sha256=h))
 os.chdir('..' if directory=='follow' else '.')
assert len(seen)==60
pd.DataFrame(ledger).to_csv('audit.csv',index=False)
for root,source in [('results','test'),('followresults','follow/test')]:
 d=Path(root);z=pd.read_csv(d/'decisions.csv.gz',dtype={'case':str})
 summ=pd.read_csv(d/'per_flight.csv')
 for fid,g in z.groupby('flight'):
  x=load(Path(source)/fid/'flight.json')
  t=np.array([(t-x['start'])/1e6 for t,k,h in x['frames'] if k=='GLOBAL_POSITION_INT'])
  ix=np.flatnonzero((t>=4000)&(t<10000))
  for (suite,name),v in g.groupby(['suite','case']):
   j=v['index'].to_numpy()
   target=ix if suite!='reset' else ix[t[ix]>=5000]
   assert np.array_equal(np.sort(j),target)
   shift=(np.floor((t[j]-4000)/1000)+1).astype(int) if name=='gradual' else int(name[3:]) if name.startswith('lag') else 4 if suite=='reset' else 0
   assert np.array_equal(j-shift,v.source_idx)
   expected=1 if np.any(shift) else 2 if suite=='offset' or (suite=='main' and name[0] in '-0') else 0
   assert (v.reference==expected).all()
  m=g[g.suite=='main']
  for row in summ[summ.flight==fid].itertuples():
   a=pd.crosstab(m.reference,m[row.model]).reindex(index=range(3),columns=range(3),fill_value=0).values
   assert a.tolist()==ast.literal_eval(row.matrix)
   assert abs((np.diag(a)/a.sum(1)).mean()*100-row.macro)<1e-9
 print(root,len(z),len(summ))
g=pd.read_csv('followresults/per_flight.csv').pivot(index='flight',columns='model',values='macro')
v=(g.HX-g.H5).to_numpy()
draw=np.random.default_rng(42).integers(0,12,(10000,12))
p=dict(difference=v.mean(),interval=np.percentile(v[draw].mean(axis=1),[2.5,97.5]).tolist())
Path('contrast.json').write_text(json.dumps(p,indent=2));print(p)
